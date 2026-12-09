"""Advanced Studio: a web tab must not silently act on another tab's load (#395).

The worker is intentionally shared; the session is a UI ownership guard and
is not a security/authentication credential.
"""
import pytest

from fizgig.web import studio


def test_current_session_can_act_but_stale_session_cannot():
    with studio._lock:
        prior = studio._S.copy()
        studio._S.update(load_session="tab-new", load_id=42, state="ready")
    try:
        studio.require_studio_session("tab-new")
        # Backward-compatible calls from internal tools don't require a web tab.
        studio.require_studio_session(None)
        with pytest.raises(ValueError, match="Another Studio tab"):
            studio.require_studio_session("tab-old")
        status = studio.status()
        assert status["load_id"] == 42
        assert status["load_session"] == "tab-new"
    finally:
        with studio._lock:
            studio._S.clear()
            studio._S.update(prior)


def test_fresh_idle_studio_does_not_reject_unload():
    with studio._lock:
        prior = studio._S.copy()
        studio._S.update(load_session="", load_id=0, state="idle")
    try:
        studio.require_studio_session("first-tab")  # no model is owned yet
        with studio._lock:
            studio._S.update(state="ready")
        with pytest.raises(ValueError, match="Another Studio tab"):
            studio.require_studio_session("first-tab")
    finally:
        with studio._lock:
            studio._S.clear()
            studio._S.update(prior)


def test_unload_does_not_mark_its_own_tab_as_foreign():
    with studio._lock:
        prior = studio._S.copy()
        studio._S.update(load_session="my-tab", load_id=7, state="ready")
    try:
        studio.reset(studio_session="my-tab")
        st = studio.status()
        assert st["load_session"] == "my-tab"
        assert st["load_id"] == 8
        assert st["state"] == "idle"
        studio.require_studio_session("my-tab")
        with pytest.raises(ValueError, match="Another Studio tab"):
            studio.require_studio_session("other-tab")
    finally:
        with studio._lock:
            studio._S.clear()
            studio._S.update(prior)


def test_server_scopes_studio_mutations():
    from pathlib import Path
    server = (Path(__file__).resolve().parents[1] / "src/fizgig/web/server.py").read_text()
    assert 'studio.require_studio_session(b.get("studio_session"))' in server
    for action in ('"render"', '"cancel"', '"donor"', '"settings"', '"save"', '"reset"', '"frank_export"'):
        assert action in server[server.index('if what in ("keep", "map"'):server.index('if what == "download_setup"')]
    assert 'studio_session=b.get("studio_session") or ""' in server


def test_studio_load_rejects_overlapping_work(tmp_path, monkeypatch):
    from types import SimpleNamespace

    primary = tmp_path / "primary.safetensors"
    primary.touch()
    desc = SimpleNamespace(key="krea2")
    started = []
    monkeypatch.setattr(studio.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: started.append(kw)))
    with studio._lock:
        prior = studio._S.copy()
        studio._S.update(state="idle", rendering=False, primary_busy=False,
                         nolora_busy=False, frank_saving=None, load_id=10)
    try:
        assert studio.load(desc, str(primary), "", {}, None, "Loading", True,
                           studio_session="first") == 11
        with pytest.raises(ValueError, match="Studio is busy"):
            studio.load(desc, str(primary), "", {}, None, "Loading", True,
                        studio_session="second")
        assert studio._S["load_id"] == 11
        assert studio._S["load_session"] == "first"
        assert len(started) == 1
        with studio._lock:
            studio._S.update(state="ready", rendering=True)
        with pytest.raises(ValueError, match="Studio is busy"):
            studio.load(desc, str(primary), "", {}, None, "Loading", True)
        assert studio._S["load_id"] == 11
    finally:
        with studio._lock:
            studio._S.clear()
            studio._S.update(prior)


def test_retired_worker_cannot_change_current_studio_state():
    old, current = object(), object()
    with studio._lock:
        prior = studio._S.copy()
        studio._S.update(proc=current, state="loading", status="Current load", port=0)
    try:
        studio._event({"ev": "ready", "port": 1234}, proc=old)
        studio._event({"ev": "error", "where": "load", "msg": "stale"}, proc=old)
        assert studio._S["state"] == "loading"
        assert studio._S["status"] == "Current load"
        assert studio._S["port"] == 0
        studio._event({"ev": "ready", "port": 4567}, proc=current)
        assert studio._S["port"] == 4567
    finally:
        with studio._lock:
            studio._S.clear()
            studio._S.update(prior)


@pytest.fixture
def worker_lifecycle(monkeypatch, tmp_path):
    import copy
    import json
    import socket
    from types import SimpleNamespace

    pending, processes, sockets = [], [], []
    real_thread = studio.threading.Thread
    monkeypatch.setattr(studio, "_S", dict(studio._S, proc=None, sock=None, port=0, state="idle", family="",
                                         rendering=False, primary_busy=False, nolora_busy=False,
                                         frank_saving=None))
    for name in ("_M", "_R", "_T"):
        monkeypatch.setattr(studio, name, copy.deepcopy(getattr(studio, name)))
    monkeypatch.setattr(studio, "_worker_flights", set())
    monkeypatch.setattr(studio, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(studio, "RM_DIR", str(tmp_path))

    class Proc:
        def __init__(self, **_kw):
            self.port = 1234 + len(processes)
            self.dead = False
            self.waited = False
            self.stdout = []
            processes.append(self)

        def poll(self):
            return 0 if self.dead else None

        def kill(self):
            self.dead = True

        def wait(self, timeout=None):
            assert self.dead, "the GPU worker must quit before the claim is released"
            self.waited = True

    class Socket:
        def __init__(self, proc):
            self.proc, self.closed, self.commands = proc, False, []
            sockets.append(self)

        def sendall(self, data):
            assert not self.closed
            cmd = json.loads(data)
            self.commands.append(cmd)
            if cmd["cmd"] == "quit":
                self.proc.kill()

        def settimeout(self, timeout):
            pass

        def close(self):
            self.closed = True

    def connect(addr, timeout):
        return Socket(next(p for p in processes if p.port == addr[1]))

    def start(target, args=()):
        if target is studio._reader:
            proc, = args
            studio._event({"ev": "ready", "port": proc.port}, proc=proc)
        else:
            pending.append(target)

    monkeypatch.setattr(studio.subprocess, "Popen", lambda *_a, **kw: Proc(**kw))
    monkeypatch.setattr(studio.threading, "Thread",
                        lambda target, args=(), **kw: SimpleNamespace(start=lambda: start(target, args)))
    monkeypatch.setattr(socket, "create_connection", connect)
    primary = tmp_path / "primary.safetensors"
    primary.touch()

    def load(family, session):
        return studio.load(SimpleNamespace(key=family), str(primary), "", {}, None, "Loading", True,
                           studio_session=session)

    return SimpleNamespace(load=load, pending=pending, processes=processes, sockets=sockets, connect=connect,
                           real_thread=real_thread)


def test_training_stop_cancels_deferred_load_without_a_process(worker_lifecycle):
    w = worker_lifecycle
    first = w.load("krea2", "old-tab")
    assert studio._S["proc"] is None and studio.holding_gpu()
    studio.stop_worker()  # same GPU release entrypoint training uses
    assert not studio.holding_gpu() and studio.status()["state"] == "idle"

    second = w.load("anima", "new-tab")
    assert second > first
    w.pending[0]()       # retired thread starts late; it must not launch or retire anyone
    assert not w.processes
    w.pending[1]()
    assert w.sockets[0].commands[0]["family"] == "anima"
    studio._event({"ev": "loaded", "family": "anima"}, proc=w.processes[0])
    assert studio.status()["state"] == "ready"


def test_training_stop_clears_loading_and_other_busy_state_after_dispatch(worker_lifecycle):
    w = worker_lifecycle
    w.load("krea2", "first")
    w.pending[0]()
    old = w.processes[0]
    assert studio.status()["state"] == "loading" and studio.holding_gpu()
    assert w.sockets[0].commands[0]["cmd"] == "load"
    with studio._lock:
        studio._S.update(primary_busy=True, nolora_busy=True, frank_saving={"done": 0}, pending=({}, {}))
    studio.stop_worker()
    assert old.waited and w.sockets[0].closed
    studio._event({"ev": "loaded", "family": "krea2"}, proc=old)
    studio._reader(old)
    status = studio.status()
    assert status["state"] == "idle"
    assert not status["primary_busy"] and not status["nolora_busy"] and not status["pending"]
    assert status["frank_saving"] is None
    w.load("krea2", "second")
    w.pending[1]()
    assert w.sockets[1].commands[0]["cmd"] == "load"


def test_a_retired_connect_cannot_install_its_socket_on_replacement(worker_lifecycle, monkeypatch):
    import socket

    w = worker_lifecycle
    w.load("krea2", "first")

    def replace_during_connect(addr, timeout):
        old_socket = w.connect(addr, timeout)
        monkeypatch.setattr(socket, "create_connection", w.connect)
        studio.stop_worker()
        assert w.processes[0].waited
        w.load("anima", "second")
        w.pending[1]()
        return old_socket

    monkeypatch.setattr(socket, "create_connection", replace_during_connect)
    w.pending[0]()
    assert w.sockets[0].closed and not w.sockets[0].commands
    assert studio._S["proc"] is w.processes[1] and studio._S["sock"] is w.sockets[1]
    assert w.sockets[1].commands[0]["family"] == "anima"


def test_owned_dead_worker_clears_busy_and_closes_socket(worker_lifecycle):
    w = worker_lifecycle
    w.load("krea2", "first")
    w.pending[0]()
    w.processes[0].kill()
    studio._reader(w.processes[0])
    assert studio.status()["state"] == "idle" and w.sockets[0].closed
    assert studio._S["sock"] is None and studio._S["port"] == 0
    w.load("anima", "second")
    w.pending[1]()
    assert w.sockets[1].commands[0]["family"] == "anima"


@pytest.mark.parametrize("owner", ["studio", "royale", "travel", "refmod"])
def test_intentional_family_switch_preserves_the_new_request(worker_lifecycle, owner):
    from types import SimpleNamespace

    w = worker_lifecycle
    w.load("krea2", "first")
    w.pending[0]()
    studio._event({"ev": "loaded", "family": "krea2"}, proc=w.processes[0])
    anima = SimpleNamespace(key="anima")
    if owner == "studio":
        w.load("anima", "second")
        state, expected, command = studio._S, "loading", "load"
    elif owner == "royale":
        studio.royale_render(anima, {}, {}, [], "", 1, 8, 8)
        state, expected, command = studio._R, "rendering", "royale"
    elif owner == "travel":
        studio.travel_render("seed", anima, {}, {}, {})
        state, expected, command = studio._T["seed"], "rendering", "royale_travel"
    else:
        studio.refmod_render(anima, {}, {}, "render", [], "", False, "")
        state, expected, command = studio._M, "rendering", "refmod"
    w.pending[1]()
    assert state["state"] == expected
    assert w.processes[0].waited and w.sockets[0].closed
    assert w.sockets[1].commands[0]["cmd"] == command
    assert w.sockets[1].commands[0]["family"] == "anima"


def test_training_can_reclaim_idle_but_loaded_royale_worker(worker_lifecycle):
    from types import SimpleNamespace

    w = worker_lifecycle
    gen = studio.royale_render(SimpleNamespace(key="krea2"), {}, {}, [], "", 1, 8, 8)
    w.pending[0]()
    studio._event({"ev": "royale_done", "gen": gen}, proc=w.processes[0])
    assert studio.status()["state"] == "idle" and studio._R["state"] != "rendering"
    assert studio.holding_gpu()
    studio.stop_worker()
    assert not studio.holding_gpu() and w.processes[0].waited


def test_training_stop_waits_for_unpublished_spawn_to_release_gpu(worker_lifecycle, monkeypatch):
    from threading import Event

    w = worker_lifecycle
    entered, retired, proceed = Event(), Event(), Event()
    real_spawn = studio.subprocess.Popen
    real_detach = studio._detach_worker_locked

    def blocking_spawn(*args, **kwargs):
        entered.set()
        assert proceed.wait(5)
        return real_spawn(*args, **kwargs)

    def observe_detach(message, preserve=None):
        result = real_detach(message, preserve=preserve)
        if preserve is None:
            retired.set()
        return result

    monkeypatch.setattr(studio.subprocess, "Popen", blocking_spawn)
    monkeypatch.setattr(studio, "_detach_worker_locked", observe_detach)
    w.load("krea2", "old")
    starter = w.real_thread(target=w.pending[0], daemon=True)
    trainer = w.real_thread(target=studio.stop_worker, daemon=True)
    starter.start()
    try:
        assert entered.wait(5) and studio.holding_gpu()
        trainer.start()
        assert retired.wait(5)
        assert trainer.is_alive() and studio.status()["state"] == "idle"
    finally:
        proceed.set()
        starter.join(5)
        if trainer.ident is not None:
            trainer.join(5)
    assert not starter.is_alive() and not trainer.is_alive()
    assert len(w.processes) == 1 and w.processes[0].waited and not w.sockets
    assert not studio.holding_gpu()
