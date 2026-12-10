"""The app window's remembered size and place: closing it while minimized on Windows must not save the off-screen
position Windows reports then (-32000, scaled by the display), or the next start opens off screen (#205)."""


def test_app_window_ignores_minimized_coordinates(tmp_path, monkeypatch):
    from fizgig.web import app_window as aw
    monkeypatch.setattr(aw, "PREFS_FILE", str(tmp_path / "prefs.json"))
    aw._remember({"width": 1440, "height": 920, "x": 100, "y": 80})
    assert aw._sane_geom(aw._prefs().get("app_window")) == {"width": 1440, "height": 920, "x": 100, "y": 80}
    aw._remember({"width": 380, "height": 600, "x": -21332, "y": -21332})   # closed while minimized on Windows
    assert aw._prefs().get("app_window") == {"width": 1440, "height": 920, "x": 100, "y": 80}
    assert aw._sane_geom({"width": 380, "height": 600, "x": -21332, "y": -21332}) == {}


def test_a_bad_position_already_saved_is_ignored_at_start():
    from fizgig.web import app_window as aw
    assert aw._sane_geom(None) == {}
    assert aw._sane_geom({"width": 1440, "height": 920, "x": -32000, "y": -32000}) == {}
    assert aw._sane_geom({"width": 1440, "height": 920, "x": -1800, "y": 40}) == {"width": 1440, "height": 920,
                                                                                  "x": -1800, "y": 40}   # a left monitor


def test_webview2_failing_to_start_is_noticed_at_once():
    """#406: pywebview only logs WebView2 failing to start and leaves a blank window; the window listens on its log
    and gives way to the browser at once, saying why (it waited ~50 s, then blamed drawing or security software)."""
    import logging
    from fizgig.web import app_window as aw
    e = aw.EngineFailed()
    log = logging.getLogger("pywebview")
    log.addHandler(e.handler)
    try:
        log.warning("something else")
        log.error("an unrelated error")
        assert not e.event.is_set()
        log.error("WebView2 initialization failed with exception:\n\n Couldn't find a compatible Webview2 Runtime "
                  "installation to host WebViews. ---> System.IO.FileNotFoundException: The system cannot find the "
                  "file specified.\n   at Microsoft.Web.WebView2.Core.CoreWebView2Environment.MoveNext()")
        assert e.event.is_set()
        assert e.why == "Couldn't find a compatible Webview2 Runtime installation to host WebViews."
    finally:
        log.removeHandler(e.handler)


def test_downloads_open_in_the_folder_the_last_one_went_to(tmp_path, monkeypatch):
    from fizgig.web import app_window as aw
    monkeypatch.setattr(aw, "PREFS_FILE", str(tmp_path / "prefs.json"))
    aw._remember({"width": 1440, "height": 920, "x": 100, "y": 80})
    dl = tmp_path / "Downloads"
    dl.mkdir()
    assert aw.download_start_dir(str(dl)) == str(dl)                 # nothing saved yet: Windows' Downloads
    keep = tmp_path / "loras" / "epochs"
    keep.mkdir(parents=True)
    aw._remember_download_dir(str(keep / "run-000004.safetensors"))
    assert aw.download_start_dir(str(dl)) == str(keep)               # the next Save window opens there
    assert aw._prefs()["app_window"]["width"] == 1440                # the rest of prefs.json is kept
    keep.rmdir()
    assert aw.download_start_dir(str(dl)) == str(dl)                 # that folder gone: Downloads again


def test_desktop_splash_embeds_ascii_before_server_without_miniature_fallback(tmp_path, monkeypatch):
    import json
    import re
    from fizgig.web import startup_ready as sr
    html = sr.desktop_splash_html()
    embedded = re.search(r'<script id="startupPigeonData" type="application/json">(.*?)</script>', html, re.S)
    assert embedded
    data = json.loads(embedded.group(1))
    assert (data["cols"], data["rows"], data["duration_ms"], len(data["frames"])) == (51, 39, 250, 8)
    assert 'ctx.fillText(ch,x*12+6,y*18+9)' in html
    assert 'boot-pigeon-fallback' not in html
    assert 'data:image/gif' not in html and '<img' not in html
    assert 'Starting Fizgig' in html
    failure = sr.desktop_splash_html(error=True)
    assert 'Fizgig could not start' in failure and 'id="startupPigeon"' not in failure
    monkeypatch.setattr(sr, "__file__", str(tmp_path / "startup_ready.py"))
    fallback = sr.desktop_splash_html()
    assert 'id="startupPigeon"' in fallback and 'boot-pigeon-fallback' not in fallback
    assert 'Starting Fizgig' in fallback
    assert 'startupPigeonData' not in fallback


def test_early_startup_waits_for_backend_and_fails_closed():
    import threading
    from types import SimpleNamespace
    from fizgig.web.server import Handler

    handler = object.__new__(Handler)
    replies = []
    handler.json = lambda body, code: replies.append((body, code))
    # Normal servers have no startup barrier.
    handler.server = SimpleNamespace()
    assert handler._await_startup()
    handler.server = SimpleNamespace(startup_done=threading.Event(), startup_ok=False)
    entered = threading.Event()
    result = []

    def request():
        entered.set()
        result.append(handler._await_startup())

    worker = threading.Thread(target=request, daemon=True)
    worker.start()
    try:
        assert entered.wait(1)
        assert worker.is_alive() and not result
    finally:
        handler.server.startup_ok = True
        handler.server.startup_done.set()
        worker.join(1)
    assert result == [True] and not replies
    # Failed restoration must not authorize backend requests.
    handler.server.startup_ok = False
    assert not handler._await_startup()
    assert replies[-1][1] == 503


def test_early_startup_get_post_route_barrier():
    from fizgig.web.server import Handler

    handler = object.__new__(Handler)
    handler._host_ok = lambda: True
    handler._await_startup = lambda: False
    handler.path = "/api/schema"
    assert handler._get() is None
    handler.path = "/api/app/stop_run"
    assert handler._post() is None
    handler.path = "/api/run"
    assert handler._post() is None
    # Static startup assets remain available while the backend is restoring.
    files = []
    handler._file = lambda path, ctype=None: files.append(path)
    handler.path = "/startup-pigeon.js"
    handler._get()
    assert files and files[0].endswith("startup-pigeon.js")


def test_independent_desktop_splash_is_windows_only_and_optional():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "launch_native_test", Path(__file__).resolve().parents[1] / "launch_native.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    assert launcher.desktop_splash_enabled("desktop", False, "nt")
    assert not launcher.desktop_splash_enabled("desktop", True, "nt")
    assert not launcher.desktop_splash_enabled("desktop", False, "posix")
    assert not launcher.desktop_splash_enabled("browser", False, "nt")
    assert not launcher.desktop_splash_enabled("headless", False, "nt")



def test_desktop_pigeon_does_not_pin_or_raise_itself(tmp_path, monkeypatch):
    """A borderless loading screen must not trap other applications beneath it."""
    import importlib.util
    import json
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace
    from unittest.mock import MagicMock, call

    spec = importlib.util.spec_from_file_location(
        "launch_native_test", Path(__file__).resolve().parents[1] / "launch_native.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setattr(launcher, "STATIC", tmp_path)
    monkeypatch.delenv("FIZGIG_PARALLEL_WEBVIEW", raising=False)
    (tmp_path / "pigeon-frames.json").write_text(json.dumps({
        "cols": 1, "rows": 1, "duration_ms": 250,
        "frames": [{"text": ["x"], "colors": [[0]]}], "palette": ["#ffffff"],
    }), encoding="utf-8")
    window = MagicMock()
    window.winfo_screenwidth.return_value = 1920
    window.winfo_screenheight.return_value = 1080
    tk = ModuleType("tkinter")
    tk.Tk = MagicMock(return_value=window)
    tk.Canvas = MagicMock()
    tk.font = ModuleType("tkinter.font")
    tk.font.Font = MagicMock()
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    monkeypatch.setitem(sys.modules, "tkinter.font", tk.font)
    ready = tmp_path / "ready"

    def finish_startup():
        # The regular animation poll must dismiss the splash as soon as ready.
        ready.touch()
        delay, callback = window.after.call_args.args
        assert delay == 20
        callback()

    window.mainloop.side_effect = finish_startup
    launcher.splash(SimpleNamespace(poll=lambda: None), ready, desktop=True, prefs={})
    window.overrideredirect.assert_called_once_with(True)
    window.attributes.assert_called_once_with("-topmost", False)
    assert window.mock_calls.index(call.attributes("-topmost", False)) < window.mock_calls.index(call.deiconify())
    window.deiconify.assert_called_once()
    window.mainloop.assert_called_once()
    window.destroy.assert_called_once()
    window.lift.assert_not_called()
    window.focus_force.assert_not_called()
    window.grab_set.assert_not_called()
    window.grab_set_global.assert_not_called()


def test_native_splash_ready_is_one_shot(tmp_path, monkeypatch):
    import os
    from fizgig.web.startup_ready import ready
    marker = tmp_path / "ready"
    monkeypatch.setenv("FIZGIG_SPLASH_READY", str(marker))
    ready()
    assert marker.is_file()
    assert "FIZGIG_SPLASH_READY" not in os.environ
    marker.unlink()
    ready()
    assert not marker.exists()


def test_parent_probe_unknown_is_not_death():
    from types import SimpleNamespace
    from fizgig.web.server import _parent_status
    class Gone(Exception):
        pass
    def denied(_pid):
        raise PermissionError()
    def gone(_pid):
        raise Gone()
    ps = SimpleNamespace(Process=denied, NoSuchProcess=Gone, STATUS_ZOMBIE="zombie")
    assert _parent_status(ps, 12, 1) == (None, 1)
    ps.Process = gone
    assert _parent_status(ps, 12, 1) == (False, 1)
    ps.Process = lambda _pid: SimpleNamespace(status=lambda: "running", create_time=lambda: 2)
    assert _parent_status(ps, 12, None) == (True, 2)
    assert _parent_status(ps, 12, 1)[0] is False
    ps.Process = lambda _pid: SimpleNamespace(status=lambda: "zombie")
    assert _parent_status(ps, 12, 1) == (False, 1)


def test_orphan_waits_for_work_and_reconnection():
    from fizgig.web.server import _orphan_idle
    assert _orphan_idle(1000, 0, 0, True) == (None, False)
    assert _orphan_idle(1000, 0, 999, False) == (None, False)
    assert _orphan_idle(1000, None, 0, False) == (1000, False)
    assert _orphan_idle(1179, 1000, 0, False) == (1000, False)
    assert _orphan_idle(1180, 1000, 0, False) == (1000, True)
    assert _orphan_idle(1180, 1000, 1179, False) == (None, False)


def test_preparation_and_stage_gaps_count_as_active(monkeypatch):
    from fizgig.web import server
    for state in ("starting", "running"):
        monkeypatch.setattr(server, "_run", {"proc": None, "state": state})
        assert server._app_run_busy()
    monkeypatch.setattr(server, "_run", {"proc": None, "state": "paused"})
    assert not server._app_run_busy()


def test_native_recovery_classifies_failures():
    from fizgig.web.desktop_recovery import renderer_action
    assert renderer_action("RenderProcessExited") == "reload"
    assert renderer_action("CoreWebView2ProcessFailedKind.BrowserProcessExited") == "browser"
    assert renderer_action("QtRenderProcessTerminated") == "reload"
    assert renderer_action("GtkWebProcessTerminated") == "reload"
    for kind in ("GpuProcessExited", "RenderProcessUnresponsive", "FrameRenderProcessExited", "unknown"):
        assert renderer_action(kind) is None


def test_native_recovery_preserves_session_and_limits_attempts(monkeypatch):
    from fizgig.web import desktop_recovery as dr
    import threading
    # Deterministic execution of the actual request/reload/fallback logic,
    # without a native browser, GPU or real training process.
    class Immediate:
        def __init__(self, target, args=(), daemon=False):
            self.target, self.args = target, args
        def start(self):
            self.target(*self.args)
    monkeypatch.setattr(dr.threading, "Thread", Immediate)
    calls, logs, clock = [], [], [1000.0]
    target = "http://127.0.0.1:8081/?app_key=test-secret"
    def reload_page(url):
        calls.append(("reload", url))
        recovery.ready(dr.recovery_token(url), True)
    recovery = dr.DesktopRecovery(reload_page, lambda url: calls.append(("browser", url)),
                                  lambda url: True, logs.append, clock=lambda: clock[0], timeout=0)
    assert not recovery.set_target("file:///tmp/unsafe")
    assert recovery.set_target(target)
    assert not recovery.request("RenderProcessExited")  # no startup recovery before ready
    recovery.enabled = True
    assert not recovery.request("GpuProcessExited")
    assert recovery.request("RenderProcessExited")
    assert recovery.request("manual", manual=True)
    assert recovery.request("RenderProcessExited")  # rate limit falls back to same server
    assert not recovery.request("RenderProcessExited")
    assert [(kind, dr.recovery_url(url)) for kind, url in calls] == [("reload", target), ("reload", target), ("browser", target)]
    assert dr.recovery_token(calls[0][1]) and dr.recovery_token(calls[0][1]) != dr.recovery_token(calls[1][1])
    assert not any("test-secret" in line for line in logs)
    recovery.close()
    assert not recovery.request("RenderProcessExited")


def test_native_recovery_unknown_server_and_failed_reload(monkeypatch):
    from fizgig.web import desktop_recovery as dr
    class Immediate:
        def __init__(self, target, args=(), daemon=False):
            self.target, self.args = target, args
        def start(self):
            self.target(*self.args)
    monkeypatch.setattr(dr.threading, "Thread", Immediate)
    calls = []
    target = "https://example.invalid/pod/"
    connected = [False]
    recovery = dr.DesktopRecovery(lambda url: calls.append(("reload", url)),
                                  lambda url: calls.append(("browser", url)),
                                  lambda url: connected[0], lambda _: None, timeout=0)
    recovery.set_target(target)
    recovery.enabled = True
    assert recovery.request("RenderProcessExited")
    assert not calls
    connected[0] = True
    assert recovery.request("RenderProcessExited")
    assert [(kind, dr.recovery_url(url)) for kind, url in calls] == [("reload", target), ("browser", target)]
    assert dr.recovery_token(calls[0][1]) and dr.recovery_token(calls[1][1]) is None
    assert not recovery.request("BrowserProcessExited")
    recovery.close()


def test_recovery_never_uses_training_shutdown_or_process_tree_kill():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    recovery = (root / "src/fizgig/web/desktop_recovery.py").read_text(encoding="utf-8")
    window = (root / "src/fizgig/web/app_window.py").read_text(encoding="utf-8")
    assert "/api/app/stop_run" not in recovery
    assert "window.destroy()" not in recovery
    one_window = window[window.index("def _one_window("):window.index("WEBVIEW2_URL =")]
    assert "taskkill" not in one_window
    assert "if shutdown_authorized[0]:" in window


def test_stop_timeout_does_not_authorize_exit(monkeypatch):
    from fizgig.web import server
    monkeypatch.setattr(server, "_stop", lambda: True)
    monkeypatch.setattr(server, "_run", {"proc": object()})
    assert server._stop_and_wait(timeout=0) is False
    monkeypatch.setattr(server, "_run", {"proc": None})
    assert server._stop_and_wait(timeout=0) is True
    monkeypatch.setattr(server, "_run", {"proc": None, "state": "stopped", "stop_before_spawn": True})
    assert server._stop_and_wait(timeout=0) is False


def test_runtime_diagnostics_accept_only_bounded_metrics():
    from fizgig.web.desktop_recovery import DesktopRecovery
    logs = []
    r = DesktopRecovery(lambda _: None, lambda _: None, lambda _: True, logs.append)
    r.heartbeat(True, "training", {"stage": "Training", "vram_used_mib": 11900,
                                   "graph_mean_ms": 17.123, "graph_max_ms": float("inf"),
                                   "graph_count": 10**500, "secret": "test-secret"})
    assert r.visible and r.tab == "training"
    assert r.metrics == {"stage": "Training", "vram_used_mib": 11900, "graph_mean_ms": 17.12}
    r.frontend_error("error", 10)
    r.frontend_error("unhandledrejection", 12)
    assert len(logs) == 1 and "line=10" in logs[0]
    assert "test-secret" not in logs[0]
    r.close()


def test_desktop_import_does_not_import_server_or_torch(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    env.pop("FIZGIG_GPU_BACKEND", None)  # ROCm has intentional GPU setup
    result = subprocess.run([sys.executable, "-c",
        "import sys, pathlib, fizgig; "
        "assert pathlib.Path(fizgig.__file__).resolve().parent == pathlib.Path(__import__('os').environ['PYTHONPATH']) / 'fizgig'; "
        "from fizgig.web.app_window import main; "
        "assert 'fizgig.web.server' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "from fizgig.web import main as web; assert callable(web)"],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_startup_schema_reuses_only_matching_isolated_results(monkeypatch):
    from fizgig.web import schema
    calls = []
    monkeypatch.setattr(schema, "get_schema", lambda ref_dit_set=False:
        calls.append(ref_dit_set) or {"families": [{"ref": ref_dit_set}]})
    schema.arm_startup_schema()
    try:
        schema.warm_startup_schema(False)
        a = schema.initial_schema(False)
        a["families"][0]["ref"] = "changed"
        assert schema.initial_schema(False) == {"families": [{"ref": False}]}
        assert calls == [False]
        assert schema.initial_schema(True) == {"families": [{"ref": True}]}
        assert calls == [False, True]
        schema._startup_until = schema._startup_armed_until = 0
        assert schema.initial_schema(True) == {"families": [{"ref": True}]}
        assert calls == [False, True, True]
    finally:
        schema._startup_result = None
        schema._startup_until = schema._startup_armed_until = 0


def test_startup_schema_request_can_win_race_and_warm_failure_retries(monkeypatch):
    from fizgig.web import schema
    import pytest
    calls = []
    def build(ref_dit_set=False):
        calls.append(ref_dit_set)
        if len(calls) == 1:
            raise RuntimeError("warm failure")
        return {"families": []}
    monkeypatch.setattr(schema, "get_schema", build)
    schema.arm_startup_schema()
    try:
        with pytest.raises(RuntimeError):
            schema.warm_startup_schema(True)
        assert schema.initial_schema(True) == {"families": []}
        schema.warm_startup_schema(True)
        assert calls == [True, True]
    finally:
        schema._startup_result = None
        schema._startup_until = schema._startup_armed_until = 0


def test_nvidia_tip_reuses_inventory(monkeypatch):
    from fizgig.web import server
    def unexpected():
        raise AssertionError("must reuse rows")
    monkeypatch.setattr(server, "list_gpus", unexpected)
    assert server._has_nvidia([{"name": "NVIDIA card", "uuid": "GPU-a"}])
    assert server._has_nvidia([{"name": "Other", "uuid": "GPU-b"}])
    assert not server._has_nvidia([{"name": "AMD GPU", "uuid": ""}])
    assert not server._has_nvidia([])


def test_splash_marker_transient_failure_can_retry(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    from fizgig.web.startup_ready import ready
    marker = tmp_path / "ready"
    monkeypatch.setenv("FIZGIG_SPLASH_READY", str(marker))
    touch = Path.touch
    def denied(*args, **kwargs):
        raise OSError("transient")
    monkeypatch.setattr(Path, "touch", denied)
    assert ready() is False
    assert os.environ["FIZGIG_SPLASH_READY"] == str(marker)
    monkeypatch.setattr(Path, "touch", touch)
    assert ready() is True and marker.exists()
    assert "FIZGIG_SPLASH_READY" not in os.environ


def test_opt_in_startup_profile_is_local_and_bounded(tmp_path, monkeypatch):
    import importlib.util
    import json
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("FIZGIG_USER_DATA", str(tmp_path))
    monkeypatch.setenv("FIZGIG_STARTUP_PROFILE", "1")
    monkeypatch.delenv("FIZGIG_STARTUP_ID", raising=False)
    spec = importlib.util.spec_from_file_location("startup_profile_test", root / "src/fizgig/startup_profile.py")
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    profile.mark("desktop.import-complete", duration_ms=2.5)
    profile.mark("https://secret.invalid/?token=private")
    profile.flush()
    files = list((tmp_path / "logs/startup").glob("*.jsonl"))
    assert len(files) == 1 and os.environ["FIZGIG_STARTUP_ID"] in files[0].name
    rows = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["phase"] == "desktop.import-complete"
    assert rows[0]["duration_ms"] == 2.5
    assert "private" not in files[0].read_text()


def test_splash_and_runtime_independent_under_bridge_failures():
    import json
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    source = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    start = source.index("let startupVisible =")
    end = source.index("// the app window and a pod", start)
    harness = r"""
const mode=process.argv[1];let calls=0,heartbeats=0,ready=0,intervals=0,keys=0,reported=[];
let clock=0,seq=0;const timers=new Map();
const setTimeout=(fn,ms=0)=>{const id=++seq;timers.set(id,{fn,at:clock+ms});return id};
const clearTimeout=id=>timers.delete(id);
const requestAnimationFrame=fn=>setTimeout(fn,16);
const setInterval=()=>{intervals++},startupClock=()=>clock;
const S={},activeTab=()=>"start";
const document={hidden:false,addEventListener(){}};
const window={addEventListener(name){if(name==="keydown")keys++},pywebview:{api:{
 runtime_heartbeat(){heartbeats++},runtime_ready(){ready++},startup_profile_enabled(){return true},
 startup_timings(t,phase){reported.push(phase)},
 startup_visible(){calls++;if(mode==="reject")return Promise.reject(Error("no"));
 if(mode==="pending")return new Promise(()=>{});
 if(mode==="false")return false;
 if(mode==="late"&&calls===1)return new Promise(r=>setTimeout(()=>r(true),1250));
 if(mode==="late")return new Promise(()=>{});
 return true;
}}}};
"""
    checks = r"""
(async()=>{
reportStartup("login-visible");notifyStartupVisible();
for(let i=0;i<200&&timers.size;i++){
 await Promise.resolve();await Promise.resolve();
 const [id,t]=[...timers.entries()].sort((a,b)=>a[1].at-b[1].at)[0]||[];
 if(!t)break;timers.delete(id);clock=t.at;t.fn();
}
await Promise.resolve();await Promise.resolve();
reportStartup("menu-ready",{boot:50});notifyStartupVisible();
await Promise.resolve();await Promise.resolve();
console.log(JSON.stringify({calls,ready,heartbeats,intervals,keys,reported,ack:startupHandoffSent}));
})();
"""
    for mode, count, ack in [("success", 1, True), ("reject", 5, False), ("pending", 5, False),
                              ("false", 5, False), ("late", 2, True)]:
        out = subprocess.run(["node", "-e", harness + source[start:end] + checks, mode],
                             capture_output=True, text=True, check=True, timeout=10)
        result = json.loads(out.stdout)
        assert result["calls"] == count and result["ack"] == ack
        assert result["ready"] == result["heartbeats"] == result["intervals"] == result["keys"] == 1
        assert "menu-ready" in result["reported"] and "login-visible" in result["reported"]


def test_hidden_preferences_and_firewall_requests():
    import json
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    js = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    prefs = js[js.index("function renderPrefs() {"):js.index('  host.innerHTML = "";', js.index("function renderPrefs() {"))]
    firewall = js[js.index("let firewallPending ="):js.index("function firewallRow() {")]
    harness = r"""
let tab="start", builds=0, gets=0, posts=0, getResolve, postResolve;
const S={},activeTab=()=>tab,$=()=>{builds++;return {}};
const api=(path,body)=>body===undefined?
 (++gets,new Promise(r=>{getResolve=r})):
 (++posts,new Promise(r=>{postResolve=r}));
"""
    checks = r"""
(async()=>{
renderPrefs();if(builds!==0||!S.prefsDirty)throw Error("hidden view constructed");
tab="prefs";renderPrefs();if(builds!==1||S.prefsDirty)throw Error("visible view missing");
const a=firewallStatus(),b=firewallStatus();if(a!==b||gets!==1)throw Error("duplicate GET");
const c=allowFirewall();getResolve({allowed:false});postResolve({allowed:true});
const rows=await Promise.all([a,b,c]);if(rows.some(x=>!x.allowed)||posts!==1)throw Error("stale GET");
console.log(JSON.stringify({gets,posts,builds}));
})();
"""
    out = subprocess.run(["node", "-e", harness + prefs + "}\n" + firewall + checks],
                         capture_output=True, text=True, check=True, timeout=10)
    assert json.loads(out.stdout) == {"gets": 1, "posts": 1, "builds": 1}

def test_optimizer_metadata_and_family_discovery_do_not_import_torch(tmp_path):
    """Real fresh interpreter: UI metadata must not load optimizer kernels."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(src))
    env.pop("FIZGIG_GPU_BACKEND", None)  # ROCm intentionally initializes its runtime
    env["FIZGIG_USER_DATA"] = str(tmp_path)
    code = """
import sys, traceback
torch_import = []
class TraceTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" and not torch_import:
            torch_import.extend(traceback.format_stack())
        return None
sys.meta_path.insert(0, TraceTorch())
from fizgig.training import optimizer_metadata as m
from fizgig.families import registry, form
from fizgig.web import prep_jobs, server
from fizgig.web.schema import get_schema
assert get_schema()["families"]
assert registry.get('klein') is not None
assert 'muon' in form._optimizers()
assert 'muon_me' in m.available_optimizers(probe=False)
assert m.parse_optimizer_args(m.MUON_DEFAULT_ARGS)['ns_steps'] == 5
assert m.puresoap_kwargs()['max_precond_dim'] == 512
assert 'torch' not in sys.modules, ''.join(torch_import)
assert 'fizgig.training.optimizers' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _wait_recovery(predicate, timeout=2):
    import time
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.001)
    assert predicate()


def test_recovery_rejects_stale_ready_and_manual_bypasses_auto_limit():
    from fizgig.web.desktop_recovery import DesktopRecovery, recovery_token, recovery_url
    target = 'http://127.0.0.1:8081/?app_key=test-secret#section'
    urls, browsers, logs = [], [], []
    r = DesktopRecovery(urls.append, browsers.append, lambda _: True, logs.append, timeout=.5)
    r.set_target(target)
    r.enabled = True
    try:
        assert r.request('RenderProcessExited')
        _wait_recovery(lambda: len(urls) == 1)
        token = recovery_token(urls[0])
        assert token and recovery_url(urls[0]) == target
        r.ready()
        r.ready('incorrect', True)
        r.ready(token, False)
        assert not r.ack.is_set()
        r.navigation_loaded(urls[0])
        assert not r.ack.is_set()
        r.ready(token, True)
        _wait_recovery(lambda: not r.active and r.navigation is None)
        assert not browsers
        assert r.request('RenderProcessExited')
        _wait_recovery(lambda: len(urls) == 2)
        r.ready(token, True)
        assert not r.ack.is_set()
        r.ready(recovery_token(urls[1]), True)
        _wait_recovery(lambda: not r.active and r.navigation is None)
        assert r.request('RenderProcessExited')
        _wait_recovery(lambda: not r.active)
        assert browsers == [target] and len(urls) == 2
        assert not r.request('RenderProcessExited')
        assert r.request('manual', manual=True)
        _wait_recovery(lambda: len(urls) == 3)
        r.ready(recovery_token(urls[2]), True)
        _wait_recovery(lambda: not r.active and r.navigation is None)
        assert browsers == [target]
        assert all('test-secret' not in line for line in logs)
    finally:
        r.close()


def test_recovery_blocked_native_call_remains_outstanding():
    import threading
    from fizgig.web.desktop_recovery import DesktopRecovery, recovery_token
    target = 'http://127.0.0.1:8081/'
    urls, browsers = [], []
    release = threading.Event()
    def reload(url):
        urls.append(url)
        release.wait(5)
    r = DesktopRecovery(reload, browsers.append, lambda _: True, lambda _: None, timeout=.05)
    r.set_target(target)
    r.enabled = True
    try:
        assert r.request('RenderProcessExited')
        _wait_recovery(lambda: not r.active)
        assert len(urls) == 1 and browsers == [target]
        assert r.request('manual', manual=True)
        _wait_recovery(lambda: not r.active)
        assert len(urls) == 1 and browsers == [target, target]
        r.ready(recovery_token(urls[0]), True)
        assert r.navigation is not None
        release.set()
        _wait_recovery(lambda: r.navigation is None)
        assert r.request('manual', manual=True)
        _wait_recovery(lambda: len(urls) == 2)
        r.ready(recovery_token(urls[1]), True)
        _wait_recovery(lambda: not r.active)
    finally:
        release.set()
        r.close()


def test_recovery_async_dispatch_requires_document_completion():
    from fizgig.web.desktop_recovery import DesktopRecovery, recovery_token
    target = 'http://127.0.0.1:8081/'
    urls, browsers = [], []
    r = DesktopRecovery(urls.append, browsers.append, lambda _: True, lambda _: None, timeout=.05)
    r.set_target(target)
    r.enabled = True
    try:
        assert r.request('RenderProcessExited')
        _wait_recovery(lambda: not r.active)
        assert len(urls) == 1 and r.navigation['returned'] and not r.navigation['loaded']
        assert r.request('manual', manual=True)
        _wait_recovery(lambda: not r.active)
        assert len(urls) == 1 and browsers == [target, target]
        r.navigation_loaded(target)
        assert r.navigation is not None
        r.navigation_loaded(urls[0])
        assert r.navigation is None
        assert r.request('manual', manual=True)
        _wait_recovery(lambda: len(urls) == 2)
        r.ready(recovery_token(urls[1]), True)
        _wait_recovery(lambda: not r.active)
    finally:
        r.close()


def test_runtime_recovery_ack_only_after_completed_menu():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    source = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    watch = source[source.index("let startupVisible ="):source.index("// the app window and a pod", source.index("let startupVisible ="))]
    harness = r"""
const assert=require('node:assert/strict');
const calls=[],S={},activeTab=()=>'start',startupClock=()=>0;
const document={hidden:false,addEventListener(){}};
const window={location:{search:'?app_key=secret&_fizgig_recovery=generation'},addEventListener(){},
pywebview:{api:{runtime_ready(...args){calls.push(args)},runtime_heartbeat(){}}}};
const setInterval=()=>{},requestAnimationFrame=()=>{},setTimeout=()=>{},clearTimeout=()=>{};
"""
    checks = r"""
notifyStartupVisible(false);
assert.deepEqual(calls,[[]]);
notifyStartupVisible(true);notifyStartupVisible(true);
assert.deepEqual(calls,[[],['generation',true]]);
"""
    subprocess.run(["node", "-e", harness + watch + checks], check=True, timeout=10)


def test_torch_free_picker_matches_real_driver():
    from fizgig.families import form
    from fizgig.families.registry import get
    desc = get("klein")
    expected = [{"label": g.label.split()[0], "blocks": [
        {"id": b.id, "label": b.label.split()[-1]} for b in g.blocks]}
        for g in desc.load_driver().block_map()]
    assert [len(group["blocks"]) for group in expected] == [8, 24]
    assert form._block_groups(desc) == expected


def test_recovery_memory_separates_engine_processes(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from fizgig.web import desktop_recovery as dr
    class Denied(Exception):
        pass
    def fail():
        raise Denied()
    def child(name, kind, rss, pss):
        return NS(name=lambda: name, cmdline=lambda: [f"--type={kind}", "secret-url"],
                  memory_info=lambda: NS(rss=rss * 2**20),
                  memory_full_info=(lambda: NS(pss=pss * 2**20)) if pss is not None else fail)
    children = [child("QtWebEngineProcess", "renderer", 100, 50),
                child("QtWebEngineProcess", "gpu-process", 40, 20),
                child("WebKitNetworkProcess", "", 10, None),
                child("python", "renderer", 900, 900)]
    monkeypatch.setattr(dr.platform, "system", lambda: "Linux")
    monkeypatch.setitem(sys.modules, "psutil", NS(
        Process=lambda: NS(memory_info=lambda: NS(rss=30 * 2**20), children=lambda recursive: children),
        virtual_memory=lambda: NS(available=2000 * 2**20), NoSuchProcess=Denied, AccessDenied=Denied))
    result = dr.memory_diagnostics()
    for field in ("renderer_rss_mib=150", "renderer_processes=3", "engine_content_rss_mib=100",
                  "engine_content_pss_mib=50", "engine_gpu_rss_mib=40", "engine_gpu_pss_mib=20",
                  "engine_other_pss_mib=unavailable"):
        assert field in result
    assert "secret-url" not in result


def test_recovery_draft_and_view_snapshot_isolated_from_queue_and_ordinary_startup():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    source = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    start = source.index("const RECOVERY_DRAFT_KEY")
    end = source.index("function saveState()", start)
    harness = r"""
const assert=require('node:assert/strict');
const storage=new Map(), window={pywebview:{api:{}},location:{search:'?_fizgig_recovery=t'},
  sessionStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)}};
const S={family:'krea2',imageFolder:'data',values:{LORA_NAME:'draft',API_KEY:'secret'},schema:{},run:{}};
let kind='draft',tab='training',calls=[];
const ctxKind=()=>kind,activeTab=()=>tab,trainingGraphKey=()=>'[run]';
const host={dataset:{openDetail:'trainingLogDetail',leaf:'training'}};
const $=()=>host,document={querySelector:()=>({scrollTop:123})};
const showTab=t=>calls.push(t),trainingLeaf=l=>calls.push(l),trainingMonitorSelect=(h,d)=>d;
const trainingOpenLog=()=>{},loadTrainingLatestPreviews=()=>{},restoreTabScroll=(t,p,y)=>calls.push(y);
"""
    checks = r"""
const raw=captureDesktopRecoveryDraft();assert.ok(raw);assert.ok(!raw.includes('secret'));
S.values.LORA_NAME='new';const newer=captureDesktopRecoveryDraft();recoveryStorageClear(RECOVERY_DRAFT_KEY,raw);
assert.equal(readDesktopRecoveryState(['krea2']).draft.values.LORA_NAME,'new');
kind='queue';S.values.LORA_NAME='queue';assert.equal(captureDesktopRecoveryDraft(),null);
captureDesktopRecoveryView();const state=readDesktopRecoveryState(['krea2']);
assert.equal(state.view.tab,'training');assert.equal(state.view.pane,123);
restoreDesktopRecoveryView(state.view);assert.ok(calls.includes('training'));assert.ok(calls.includes(123));
assert.equal(readDesktopRecoveryState(['other']).draft,null);
window.location.search='';assert.equal(readDesktopRecoveryState(['krea2']).draft,undefined);
recoveryStorageClear(RECOVERY_DRAFT_KEY,newer);assert.ok(!storage.has(RECOVERY_DRAFT_KEY));
"""
    subprocess.run(["node", "-e", harness + source[start:end] + checks], check=True, timeout=10)


def test_recovery_retries_native_after_dispatch_exception_and_ignores_offline_quota(monkeypatch):
    from fizgig.web import desktop_recovery as dr
    class Immediate:
        def __init__(self, target, args=(), daemon=False):
            self.target, self.args = target, args
        def start(self):
            self.target(*self.args)
    monkeypatch.setattr(dr.threading, "Thread", Immediate)
    connected, calls = [False], []
    target = "http://127.0.0.1:8081/"
    def reload_page(url):
        calls.append("native")
        if calls == ["native"]:
            raise RuntimeError("transient")
        r.ready(dr.recovery_token(url), True)
    logs = []
    r = dr.DesktopRecovery(reload_page, lambda url: calls.append("browser"), lambda url: connected[0],
                           logs.append, timeout=0)
    r.set_target(target)
    r.enabled = True
    for _ in range(2):
        assert r.request("RenderProcessExited")
    assert not calls and not r.attempts
    connected[0] = True
    assert r.request("RenderProcessExited")
    assert calls == ["native", "browser"] and r.navigation is None
    assert not any("document ready" in x for x in logs)
    assert r.request("manual", manual=True)
    assert calls == ["native", "browser", "native"] and r.navigation is None
    r.close()


def test_recovery_untagged_target_switch_clears_only_superseded_returned_navigation(monkeypatch):
    from fizgig.web import desktop_recovery as dr
    class Immediate:
        def __init__(self, target, args=(), daemon=False):
            self.target, self.args = target, args
        def start(self):
            self.target(*self.args)
    monkeypatch.setattr(dr.threading, "Thread", Immediate)
    calls, browsers = [], []
    local = "http://127.0.0.1:8081/"
    pod = "https://example.invalid/pod/"
    r = dr.DesktopRecovery(calls.append, browsers.append, lambda _: True, lambda _: None, timeout=0)
    r.set_target(local)
    r.enabled = True
    assert r.request("RenderProcessExited")
    assert r.navigation and r.navigation["returned"]
    r.navigation_loaded(local, local)  # stale event on the same target is not enough
    assert r.navigation is not None
    r.set_target(pod)  # target assignment alone doesn't prove a switch
    assert r.navigation is not None
    r.navigation_loaded(pod, pod)  # completed switch supersedes the old dispatch
    assert r.navigation is None
    assert r.request("manual", manual=True)
    assert list(map(dr.recovery_url, calls)) == [local, pod]
    r.close()


def test_pending_trigger_survives_desktop_recovery_without_overwriting_other_folders_or_newer_values():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    source = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    trigger = source[source.index("let triggerReadRevision=0;"):source.index("function defaults()")]
    storage = source[source.index("const RECOVERY_DRAFT_KEY"):source.index("function captureDesktopRecoveryDraft()")]
    harness = r"""
const assert=require('node:assert/strict');
const storage=new Map(), window={pywebview:{api:{}},location:{search:''},
  sessionStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)}};
const remote=new Map([['A','old'],['B','other']]), posts=[];
function create(folder){
  const S={imageFolder:folder,values:{}}, node={}, timers=new Map(); let id=0;
  const api=async(path,body)=>{
    if(body){posts.push(body);remote.set(body.folder,body.word);return {ok:true};}
    return {word:remote.get(decodeURIComponent(path.split('=').at(-1)))};
  };
  const page=hydrate(S,window,api,()=>node,()=>{},fn=>{timers.set(++id,fn);return id;},k=>timers.delete(k));
  return {S,timers,...page};
}
(async()=>{
  const orig=create('A');await orig.loadTrigger();orig.saveTriggerSoon('new');
  assert.deepEqual(posts,[]);
  const ordinary=create('A');ordinary.prepareTriggerRecovery();await ordinary.loadTrigger();
  assert.equal(ordinary.S.trigger,'old');assert.equal(ordinary.timers.size,0);
  window.location.search='?_fizgig_recovery=generation';
  const old=create('A');await old.loadTrigger();assert.equal(old.S.trigger,'old');assert.equal(old.timers.size,0);
  orig.saveTriggerSoon('new');  // an edit in the document that next crashes
  const other=create('B');await other.loadTrigger();assert.equal(other.S.trigger,'other');assert.equal(other.timers.size,0);
  const recovery=create('A');await recovery.loadTrigger();assert.equal(recovery.S.trigger,'new');assert.equal(recovery.timers.size,1);
  [...recovery.timers.values()][0]();await Promise.resolve();await Promise.resolve();
  assert.deepEqual(posts,[{folder:'A',word:'new'}]);assert.equal(remote.get('B'),'other');
  const recoveredAgain=create('A');await recoveredAgain.loadTrigger();assert.equal(recoveredAgain.timers.size,0);
  recoveredAgain.saveTriggerSoon('local draft');remote.set('A','newer remote edit');
  const conflict=create('A');await conflict.loadTrigger();
  assert.equal(conflict.S.trigger,'newer remote edit');assert.equal(conflict.timers.size,0);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    factory = (
        "function hydrate(S,window,api,$,syncInputs,setTimeout,clearTimeout){\n" +
        trigger + storage + "return {loadTrigger,saveTriggerSoon,prepareTriggerRecovery};}\n"
    )
    subprocess.run(["node", "-e", factory + harness], check=True, timeout=10)
