"""Runtime interface recovery; deliberately has no trainer or shutdown API."""
import collections
import os
import platform
import threading
import time
import uuid
from urllib.parse import urlsplit, urlunsplit

_RECOVERY_PARAM = "_fizgig_recovery"


def recovery_url(target, token=None):
    """Remove any previous generation; preserve the original query and fragment."""
    parts = urlsplit(target)
    query = [p for p in parts.query.split("&") if p and p.split("=", 1)[0] != _RECOVERY_PARAM]
    if token is not None:
        query.append(f"{_RECOVERY_PARAM}={token}")
    return urlunsplit(parts._replace(query="&".join(query)))


def recovery_token(target):
    for field in urlsplit(target).query.split("&"):
        key, _, value = field.partition("=")
        if key == _RECOVERY_PARAM:
            return value
    return None


def renderer_action(kind):
    kind = str(kind).split(".")[-1]
    if kind in ("RenderProcessExited", "QtRenderProcessTerminated", "GtkWebProcessTerminated"):
        return "reload"
    if kind == "BrowserProcessExited":
        return "browser"
    return None  # GPU exit, subframe exit and slow renderer are diagnostic only


class DesktopRecovery:
    def __init__(self, reload_page, open_browser, can_reconnect, log, *,
                 clock=time.monotonic, timeout=20):
        self.reload_page, self.open_browser = reload_page, open_browser
        self.can_reconnect, self.log = can_reconnect, log
        self.clock, self.timeout = clock, timeout
        self.lock = threading.Lock()
        self.ack = threading.Event()
        self.closed = threading.Event()
        self.target = ""
        self.enabled = self.active = self.browser_opened = False
        self.attempts = collections.deque(maxlen=2)
        self.navigation = None  # retained until native call returns AND document load is observed
        self.last_heartbeat = None
        self.visible = False
        self.tab = ""
        self.metrics = {}
        self.last_error = float("-inf")

    def set_target(self, target):
        try:
            parsed = urlsplit(target)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                return False
            target = recovery_url(target)
        except (ValueError, TypeError):
            return False
        with self.lock:
            if target != self.target:
                self.target = target
                self.browser_opened = False
        return True

    def _release_navigation_locked(self):
        nav = self.navigation
        if nav and not self.active and nav["returned"] and nav["loaded"]:
            self.navigation = None

    def navigation_loaded(self, url, target=None):
        """Native document-load observation is not proof of a usable or painted UI."""
        try:
            token = recovery_token(url)
        except (ValueError, TypeError):
            return
        with self.lock:
            nav = self.navigation
            if nav and (token == nav["token"] or (
                    token is None and target and target != nav["target"] and nav["returned"])):
                # A completed, untagged top-level switch to another target
                # supersedes an already dispatched navigation. Do not infer
                # this from a target setting alone or release a blocked call.
                nav["loaded"] = True
                if token is None:
                    nav["superseded"] = True
                    self.ack.set()
                self._release_navigation_locked()

    def ready(self, token=None, usable=False):
        with self.lock:
            if self.closed.is_set():
                return
            first = not self.enabled
            self.enabled = True
            self.last_heartbeat = self.clock()
            nav = self.navigation
            if nav and token == nav["token"] and nav["target"] == self.target:
                nav["loaded"] = True
                if usable is True and self.active:
                    self.ack.set()
                self._release_navigation_locked()
        if first:
            threading.Thread(target=self._monitor, daemon=True).start()

    def heartbeat(self, visible, tab="", metrics=None):
        with self.lock:
            self.last_heartbeat = self.clock()
            self.visible = visible is True
            self.tab = tab if tab in ("start", "training", "samples", "captions", "prep",
                                      "studio", "outputs", "prefs", "pods", "helpers",
                                      "extract", "profiler", "royale", "refmod", "metadata") else ""
            # Reuse the existing page telemetry; never pass paths, model names,
            # prompts, dataset names or authentication data to the log.
            if isinstance(metrics, dict):
                import math
                self.metrics = {key: round(value, 2) for key in
                                ("vram_used_mib", "vram_total_mib", "graph_count", "graph_mean_ms", "graph_max_ms")
                                if isinstance((value := metrics.get(key)), (int, float))
                                and not isinstance(value, bool) and 0 <= value <= 1e12
                                and math.isfinite(value)}
                stage = metrics.get("stage")
                if stage in ("Training", "Caching", "Validation", "Sampling", "Saving",
                             "starting", "running", "paused", "stopped", "idle"):
                    self.metrics["stage"] = stage

    def frontend_error(self, kind, line=0):
        # No message, stack, URL, caption or authentication data enters the log.
        if kind not in ("error", "unhandledrejection"):
            return
        with self.lock:
            now = self.clock()
            if now - self.last_error < 5:
                return
            self.last_error = now
        self.log(f"[app] frontend {kind}; line={line if isinstance(line, int) and 0 <= line <= 10000000 else 0}")

    def _monitor(self):
        # Heartbeat is advisory: never reload based on timers/visibility alone.
        suspect = False
        cycle = 0
        while not self.closed.wait(15):
            cycle += 1
            with self.lock:
                age = self.clock() - self.last_heartbeat if self.last_heartbeat is not None else 0
                missing = self.visible and age >= 60
                tab = self.tab
                metrics = dict(self.metrics)
                visible = self.visible
                attempts = len(self.attempts)
            if cycle % 8 == 0:
                self.log(f"[app] runtime health: visible={visible} tab={tab or 'unknown'} "
                         f"heartbeat_age_s={age:.1f} recovery_attempts={attempts} "
                         f"telemetry={metrics} {memory_diagnostics()}")
            if missing and not suspect:
                self.log(f"[app] frontend heartbeat delayed; tab={tab or 'unknown'}; no forced reload")
            elif suspect and not missing:
                self.log("[app] frontend heartbeat recovered or page hidden")
            suspect = missing

    def request(self, kind, manual=False):
        action = "reload" if manual else renderer_action(kind)
        if action is None:
            return False
        with self.lock:
            if not self.enabled or self.closed.is_set() or self.active or not self.target:
                return False
            now = self.clock()
            while self.attempts and now - self.attempts[0] >= 600:
                self.attempts.popleft()
            # A native call may have returned before its asynchronous navigation
            # completes, or may still be blocked after the fallback deadline.
            if self.navigation is not None or (not manual and len(self.attempts) >= 2):
                action = "browser"
            if action == "browser" and self.browser_opened and not manual:
                return False
            self.active = True
            target = self.target
            self.ack.clear()
        threading.Thread(target=self._recover, args=(target, action, manual), daemon=True).start()
        return True

    def _recover(self, target, action, manual):
        try:
            if self.closed.is_set() or not self.can_reconnect(target):
                self.log("[app] recovery deferred: existing server unavailable; no shutdown requested")
                return
            if action == "reload":
                with self.lock:
                    if self.closed.is_set() or target != self.target:
                        return
                    nav = {"token": uuid.uuid4().hex, "target": target, "returned": False,
                           "loaded": False, "failed": False, "superseded": False}
                    self.navigation = nav
                self.log("[app] recovering existing interface in place")
                def navigate():
                    try:
                        with self.lock:
                            proceed = not self.closed.is_set() and target == self.target
                            if proceed:
                                self.attempts.append(self.clock())
                            else:
                                nav["loaded"] = nav["failed"] = True  # never dispatched
                                self.ack.set()
                        if proceed:
                            self.reload_page(recovery_url(target, nav["token"]))
                    except Exception as exc:
                        with self.lock:
                            nav["loaded"] = nav["failed"] = True
                            self.ack.set()  # wake the fallback; this is not a successful load
                        self.log(f"[app] reload unavailable: {type(exc).__name__}")
                    finally:
                        with self.lock:
                            nav["returned"] = True
                            self._release_navigation_locked()
                # Native calls may block if the GUI loop is wedged. The
                # fallback monitor must remain independent of that loop.
                threading.Thread(target=navigate, daemon=True).start()
                if self.ack.wait(self.timeout):
                    with self.lock:
                        superseded = nav["superseded"]
                        success = not nav["failed"] and target == self.target and not self.closed.is_set()
                    if superseded:
                        return  # another document already replaced this attempt
                    if success:
                        self.log("[app] interface document ready; presentation not verified")
                        return
            if self.closed.is_set():
                return
            with self.lock:
                if target != self.target or (self.browser_opened and not manual):
                    return
                self.browser_opened = True
            self.log("[app] opening existing session in browser; desktop and trainer remain alive")
            try:
                opened = self.open_browser(target)
                if opened is False:
                    with self.lock:
                        if target == self.target:
                            self.browser_opened = False
                    self.log("[app] browser could not open; use the existing server URL manually")
            except Exception:
                with self.lock:
                    if target == self.target:
                        self.browser_opened = False
                self.log("[app] browser could not open; use the existing server URL manually")
        except Exception as exc:
            self.log(f"[app] recovery unavailable: {type(exc).__name__}")
        finally:
            with self.lock:
                self.active = False
                self._release_navigation_locked()

    def close(self):
        self.closed.set()
        self.ack.set()


def renderer_process_kind(name, arguments=()):
    """Classify engine children without logging their command lines or URLs."""
    name = name.lower()
    if "webkitwebprocess" in name:
        return "content"
    if "webkitgpu" in name:
        return "gpu"
    if "webkitnetworkprocess" in name:
        return "other"
    if any(key in name for key in ("qtwebengine", "msedgewebview2")):
        kind = next((arg.partition("=")[2] for arg in arguments if arg.startswith("--type=")), "")
        return {"renderer": "content", "gpu-process": "gpu"}.get(kind, "other")
    return None


def memory_diagnostics():
    """Low-frequency process RSS and Linux PSS; no Torch, GPU subprocess or extra polling."""
    try:
        import psutil
        parent = psutil.Process()
        own = parent.memory_info().rss
        groups = {key: [0, 0, 0, 0] for key in ("content", "gpu", "other")}  # RSS, count, PSS, PSS count
        linux = platform.system() == "Linux"
        for child in parent.children(recursive=True):
            try:
                name = child.name()
                kind = renderer_process_kind(name)
                if kind is None:
                    continue
                if "qtwebengine" in name.lower() or "msedgewebview2" in name.lower():
                    try:
                        kind = renderer_process_kind(name, child.cmdline())
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                group = groups[kind]
                group[0] += child.memory_info().rss
                group[1] += 1
                if linux:
                    try:
                        pss = getattr(child.memory_full_info(), "pss", None)
                        if isinstance(pss, (int, float)) and pss >= 0:
                            group[2] += pss
                            group[3] += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError, AttributeError):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        renderer = sum(v[0] for v in groups.values())
        count = sum(v[1] for v in groups.values())
        details = []
        for key, (rss, n, pss, known) in groups.items():
            pss_text = f"{pss / 2**20:.0f}" if n == known else "unavailable"
            details.append(f"engine_{key}_rss_mib={rss / 2**20:.0f} engine_{key}_count={n} "
                           f"engine_{key}_pss_mib={pss_text}")
        return (f"desktop_rss_mib={own / 2**20:.0f} renderer_rss_mib={renderer / 2**20:.0f} "
                f"renderer_processes={count} system_available_mib={psutil.virtual_memory().available / 2**20:.0f} "
                + " ".join(details))
    except Exception:
        return "process_memory=unavailable"


def session_diagnostics(log):
    log(f"[app] OS={platform.system()} {platform.release()}; Python={platform.python_version()}; "
        f"session={os.environ.get('XDG_SESSION_TYPE', 'unknown')[:32]}; "
        f"desktop={os.environ.get('XDG_CURRENT_DESKTOP', 'unknown')[:80]}; pid={os.getpid()}")


def install_linux_hooks(webview, recovery, disable_gpu, log):
    """Hook only the actually selected pywebview backend (5.x/6.x).
    
    Native controls are created on the GUI thread. Optional capabilities
    fail independently without preventing the ordinary window from opening.
    """
    original = getattr(webview, "initialize", None)
    if original is None:
        return lambda: None

    def initialize(*args, **kwargs):
        backend = original(*args, **kwargs)
        engine = str(getattr(backend, "renderer", "unknown"))
        log(f"[app] selected renderer={engine}; GPU disable requested={bool(disable_gpu)}")
        cls = getattr(backend, "BrowserView", None)
        if cls is None or getattr(cls, "_fizgig_recovery", False):
            return backend
        init = cls.__init__
        name = getattr(backend, "__name__", "").rsplit(".", 1)[-1]
        if name not in ("qt", "gtk"):
            return backend

        def wrapped(instance, *a, **kw):
            init(instance, *a, **kw)
            if name == "qt":
                try:
                    signal = instance.webview.page().renderProcessTerminated
                    def terminated(status, code):
                        log(f"[app] Qt renderer terminated: status={status} exit={code}")
                        # Normal teardown is not an incident.
                        if str(status).split(".")[-1] != "NormalTerminationStatus" and status != 0:
                            recovery.request("QtRenderProcessTerminated")
                    signal.connect(terminated)
                    instance._fizgig_terminated = terminated
                except Exception as exc:
                    log(f"[app] Qt renderer event unavailable: {type(exc).__name__}")
                try:
                    from qtpy.QtGui import QKeySequence
                    try:
                        from qtpy.QtGui import QShortcut
                    except ImportError:
                        from qtpy.QtWidgets import QShortcut
                    shortcut = QShortcut(QKeySequence("Ctrl+Shift+R"), instance)
                    shortcut.activated.connect(lambda: recovery.request("manual", manual=True))
                    instance._fizgig_recovery_shortcut = shortcut
                except Exception as exc:
                    log(f"[app] Qt native shortcut unavailable: {type(exc).__name__}")
                try:
                    from qtpy.QtCore import qVersion
                    log(f"[app] Qt={qVersion()}; GPU disable requested={bool(disable_gpu)}; effective acceleration engine-dependent")
                    try:
                        from qtpy import QtWebEngineCore
                        version = getattr(QtWebEngineCore, "qWebEngineVersion", lambda: "unavailable")()
                        chromium = getattr(QtWebEngineCore, "qWebEngineChromiumVersion", lambda: "unavailable")()
                        flag = "--disable-gpu" in os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").split()
                        log(f"[app] QtWebEngine={version}; Chromium={chromium}; disable-gpu flag present={flag}; "
                            "presentation acceleration not measured")
                    except Exception as exc:
                        log(f"[app] QtWebEngine version unavailable: {type(exc).__name__}")
                except Exception:
                    log("[app] Qt effective acceleration is engine-dependent")
            else:
                try:
                    from gi.repository import Gtk, Gdk, WebKit2
                    settings = instance.webview.get_settings()
                    if disable_gpu:
                        settings.set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.NEVER)
                    log(f"[app] GTK acceleration policy={settings.get_hardware_acceleration_policy()}")
                    if hasattr(WebKit2, "get_major_version"):
                        log(f"[app] WebKitGTK={WebKit2.get_major_version()}.{WebKit2.get_minor_version()}.{WebKit2.get_micro_version()}")
                except Exception as exc:
                    log(f"[app] GTK acceleration policy unavailable: {type(exc).__name__}")
                try:
                    def terminated(_view, reason):
                        log(f"[app] GTK web process terminated: {reason}")
                        recovery.request("GtkWebProcessTerminated")
                    instance.webview.connect("web-process-terminated", terminated)
                    instance._fizgig_terminated = terminated
                except Exception as exc:
                    log(f"[app] GTK renderer event unavailable: {type(exc).__name__}")
                try:
                    from gi.repository import Gtk, Gdk
                    group = Gtk.AccelGroup()
                    instance.window.add_accel_group(group)
                    def recover(*_):
                        recovery.request("manual", manual=True)
                        return True
                    group.connect(Gdk.KEY_r, Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.SHIFT_MASK,
                                  0, recover)
                    instance._fizgig_recovery_shortcut = group
                except Exception as exc:
                    log(f"[app] GTK native shortcut unavailable: {type(exc).__name__}")
        cls.__init__ = wrapped
        cls._fizgig_recovery = True
        return backend

    webview.initialize = initialize
    return lambda: setattr(webview, "initialize", original)
