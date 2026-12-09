"""Exercise real Linux Qt WebEngine termination/recovery under Xvfb.

A minimal same-origin page and a simulated independent trainer counter; no
CUDA or physical compositor. Only terminate owned renderer subprocesses.
"""
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import psutil
import webview

from fizgig.web.desktop_recovery import DesktopRecovery, install_linux_hooks, renderer_process_kind

PAGE = b"""<!doctype html><meta charset="utf-8"><body><h1>Native recovery probe</h1>
<script>
function ready() {
  const token=new URLSearchParams(location.search).get('_fizgig_recovery');
  window.pywebview.api.runtime_ready(token, true);
  setInterval(()=>window.pywebview.api.runtime_heartbeat(), 1000);
}
window.addEventListener('pywebviewready',ready,{once:true});
</script>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path != "/":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)

    def log_message(self, *_):
        pass


def wait_until(pred, label, seconds=35):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = pred()
        if value:
            return value
        time.sleep(.1)
    raise AssertionError("timed out: " + label)


def renderers():
    found = []
    for p in psutil.Process().children(recursive=True):
        try:
            if renderer_process_kind(p.name(), p.cmdline()) == "content":
                found.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    counter = [0]
    stop = threading.Event()
    def simulated_trainer():
        while not stop.wait(.05):
            counter[0] += 1
    threading.Thread(target=simulated_trainer, daemon=True).start()
    fallback, messages, ready_tokens, errors = [], [], [], []
    page_pid = [0]
    def log(message):
        messages.append(message)
        print(message, flush=True)
    def open_existing(target):
        assert target == url
        fallback.append(target)
        return True
    recovery = DesktopRecovery(lambda target: window.load_url(target), open_existing,
                               lambda target: target == url and not stop.is_set(), log, timeout=20)
    recovery.set_target(url)
    class Bridge:
        def runtime_ready(self, token, usable):
            recovery.ready(token, usable)
            ready_tokens.append(token)
        def runtime_heartbeat(self):
            recovery.heartbeat(True, "training", {})
    window = webview.create_window("Linux Qt native recovery probe", url, js_api=Bridge(),
                                   width=800, height=600)
    def loaded():
        try:
            current = window.get_current_url()
            recovery.navigation_loaded(current, url)
        except Exception as e:
            log("loaded observation unavailable: " + type(e).__name__)
    window.events.loaded += loaded
    def page_renderer(exclude=0):
        pid = page_pid[0]
        if pid <= 0 or pid == exclude:
            return None
        for child in psutil.Process().children(recursive=True):
            if child.pid != pid:
                continue
            try:
                # Qt may start spare renderers, and Linux comm can truncate
                # executable names. Require the exact page PID, an owned
                # child, and an explicit Chromium renderer command-line role.
                if child.is_running() and "--type=renderer" in child.cmdline():
                    return child
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return None

    def kill_owned_renderer(exclude=0):
        try:
            proc = wait_until(lambda: page_renderer(exclude), "owned Qt page renderer")
        except AssertionError:
            log(f"Qt page PID={page_pid[0]}; classified renderer PIDs={[p.pid for p in renderers()]}")
            raise
        pid = proc.pid
        assert proc.is_running() and page_pid[0] == pid
        assert pid in {p.pid for p in psutil.Process().children(recursive=True)}
        proc.kill()
        log(f"terminated owned Qt page renderer pid={pid}")
        return pid
    def driver():
        try:
            wait_until(lambda: ready_tokens and recovery.enabled, "initial ready")
            prior_pid = 0
            for i in range(2):
                before = len(ready_tokens)
                train_before = counter[0]
                pid = kill_owned_renderer(prior_pid)
                prior_pid = pid
                wait_until(lambda: len(ready_tokens) > before and ready_tokens[-1] and
                           not recovery.active and recovery.navigation is None, "token-specific native recovery")
                wait_until(lambda: page_renderer(pid), "new page renderer")
                assert counter[0] > train_before and not fallback
                assert len(recovery.attempts) == i+1
            before = len(ready_tokens)
            prior_pid = kill_owned_renderer(prior_pid)
            wait_until(lambda: fallback and not recovery.active, "automatic limit browser fallback")
            assert recovery.request("manual", manual=True)
            wait_until(lambda: len(ready_tokens) > before and ready_tokens[-1] and
                       not recovery.active and recovery.navigation is None, "manual recovery after automatic limit")
            wait_until(lambda: page_renderer(prior_pid), "new page renderer after manual recovery")
            assert len(set(t for t in ready_tokens if t)) >= 3
            assert any("Qt renderer terminated:" in m for m in messages), "native termination hook absent"
            log("NATIVE QT PROBE PASSED: two automatic recoveries, limit fallback and manual recovery; simulated trainer continued")
        except BaseException as exc:
            errors.append(exc)
            log("NATIVE QT PROBE FAILED: " + repr(exc))
        finally:
            recovery.close()
            window.destroy()
    restore = install_linux_hooks(webview, recovery, "--disable-gpu" in os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").split(), log)
    # Observe the real QWebEnginePage PID on its owning GUI thread. Keep
    # the production termination hook intact; this wrapper is test-only.
    recovery_initialize = webview.initialize

    def initialize(*args, **kwargs):
        backend = recovery_initialize(*args, **kwargs)
        cls = backend.BrowserView
        original_init = cls.__init__

        def init(instance, *a, **kw):
            original_init(instance, *a, **kw)
            from qtpy.QtCore import QTimer
            page = instance.webview.page()
            timer = QTimer(page)
            def record_pid():
                pid = int(page.renderProcessPid())
                if pid != page_pid[0]:
                    page_pid[0] = pid
                    log(f"Qt page renderer PID={pid}")
            timer.timeout.connect(record_pid)
            timer.start(100)
            instance._probe_page_pid_timer = timer
            record_pid()
        cls.__init__ = init
        return backend

    webview.initialize = initialize
    try:
        webview.start(driver, gui="qt", debug=False)
    finally:
        restore()
        recovery.close()
        stop.set()
        server.shutdown()
    if errors:
        raise errors[0]
    assert len(ready_tokens) >= 4, "native probe ended prematurely"


if __name__ == "__main__":
    main()
