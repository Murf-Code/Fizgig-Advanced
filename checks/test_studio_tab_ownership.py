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


def test_unload_does_not_mark_its_own_tab_as_foreign(monkeypatch):
    monkeypatch.setattr(studio, "stop_worker", lambda: None)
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
