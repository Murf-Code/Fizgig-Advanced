"""Stop racing a stage transition must be recorded, not ignored."""
from fizgig.web import server


class Exited:
    def poll(self):
        return 0


def test_stop_claims_a_run_after_subprocess_exit(monkeypatch):
    # The watcher has not advanced the stage yet; the old Popen is still stored.
    run = dict(server._run, state="running", proc=Exited(), ended_at=None)
    monkeypatch.setattr(server, "_run", run)
    assert server._stop() is True
    assert run["state"] == "stopped" and run["ended_at"] is not None
    assert server._stop() is False  # repeated Stop does not signal an exited PID


def test_stop_does_not_claim_a_completed_or_paused_run(monkeypatch):
    for state in ("completed", "paused", "stopped"):
        run = dict(server._run, state=state, proc=Exited(), ended_at=None)
        monkeypatch.setattr(server, "_run", run)
        assert server._stop() is False
        assert run["state"] == state


def test_stop_without_a_process_does_not_change_state(monkeypatch):
    run = dict(server._run, state="running", proc=None, ended_at=None)
    monkeypatch.setattr(server, "_run", run)
    assert server._stop() is False
    assert run["state"] == "running"


def test_stop_between_stage_check_and_spawn_does_not_launch(monkeypatch, tmp_path):
    from types import SimpleNamespace

    run = dict(server._run, state="idle", proc=Exited(), stage="",
               values={"MAX_TRAIN_EPOCHS": "1"}, lora="test", history_id="test")
    monkeypatch.setattr(server, "_run", run)
    started, ended = [], []
    monkeypatch.setattr(server, "_popen", lambda cmd: started.append(cmd))
    monkeypatch.setattr(server.history, "end",
                        lambda _id, result, progress: ended.append(result))
    monkeypatch.setattr(server.webqueue, "on_run_ended",
                        lambda result, lora, starter: ended.append("queue:" + result))

    def log(message):
        if message.startswith("\n▶"):
            assert server._stop() is True

    monkeypatch.setattr(server, "append_log", log)
    server._run_stages([SimpleNamespace(name="Training", cmd=["unused"])], str(tmp_path))
    assert started == []
    assert ended == ["stopped", "queue:stopped"]
    assert run["proc"] is None


def test_stop_at_final_pause_transition_does_not_leave_restart_marker(monkeypatch, tmp_path):
    run = dict(server._run, state="idle", proc=None, stage="", pause=True,
               values={"MAX_TRAIN_EPOCHS": "1"}, family="krea2", lora="test",
               history_id="test", resume="", resume_mode="")
    monkeypatch.setattr(server, "_run", run)
    ended = []
    monkeypatch.setattr(server, "append_log", lambda message: None)
    monkeypatch.setattr(server.history, "end",
                        lambda _id, result, progress: ended.append(result))
    monkeypatch.setattr(server.webqueue, "on_run_ended",
                        lambda result, lora, starter: ended.append("queue:" + result))

    def record_pause(out):
        (tmp_path / server.PAUSED_FILE).write_text("{}")
        run.update(state="stopped", resume="obsolete-state", resume_mode="state")
        return True

    monkeypatch.setattr(server, "_record_pause", record_pause)
    server._run_stages([], str(tmp_path))
    assert ended == ["stopped", "queue:stopped"]
    assert not (tmp_path / server.PAUSED_FILE).exists()
    assert run["resume"] == "" and run["resume_mode"] == ""



def test_stop_pending_until_watcher_acknowledges_process():
    assert not server._stop_pending({"state": "running", "proc": Exited()})
    assert server._stop_pending({"state": "stopped", "proc": Exited()})
    assert not server._stop_pending({"state": "stopped", "proc": None})
    assert not server._stop_pending({"state": "paused", "proc": None})


def test_stop_after_start_before_watcher_runs_never_launches(tmp_path, monkeypatch):
    from types import SimpleNamespace

    run = dict(server._run, state="starting", proc=None, stage="", pause=False,
               stop_before_spawn=False, values={"MAX_TRAIN_EPOCHS": "1"},
               lora="test", history_id="test", pending_pause_marker=None)
    monkeypatch.setattr(server, "_run", run)
    started, ended, notices = [], [], []
    monkeypatch.setattr(server, "_popen", lambda *a, **kw: started.append(a))
    monkeypatch.setattr(server, "append_log", lambda *_: None)
    monkeypatch.setattr(server.history, "end", lambda _id, result, progress: ended.append(result))
    monkeypatch.setattr(server.webqueue, "on_run_ended",
                        lambda result, lora, starter: ended.append("queue:" + result))
    monkeypatch.setattr(server.push_notifications, "emit", lambda *a: notices.append(a))

    assert server._stop() is True
    assert server._stop_pending(run)
    assert server._stop() is False
    assert "error" in server._start_one("krea2", {}, "", "", None, "", None, "")
    assert server._queue_starter({})[0] is False
    server._run_stages([SimpleNamespace(name="Training", cmd=["unused"])], str(tmp_path))
    assert started == [] and notices == []
    assert ended == ["stopped", "queue:stopped"]
    assert run["state"] == "stopped" and run["proc"] is None
    assert not server._stop_pending(run)


def test_stop_during_first_stage_announcement_before_spawn(tmp_path, monkeypatch):
    from types import SimpleNamespace

    run = dict(server._run, state="starting", proc=None, stage="", pause=False,
               first_stage_pending=True, stop_before_spawn=False,
               values={"MAX_TRAIN_EPOCHS": "1"}, lora="test", history_id="test",
               pending_pause_marker=None)
    monkeypatch.setattr(server, "_run", run)
    started, ended = [], []
    monkeypatch.setattr(server, "_popen", lambda *a, **kw: started.append(a))
    monkeypatch.setattr(server.history, "end", lambda _id, result, progress: ended.append(result))
    monkeypatch.setattr(server.webqueue, "on_run_ended",
                        lambda result, lora, starter: ended.append("queue:" + result))
    monkeypatch.setattr(server.push_notifications, "emit", lambda *a: None)

    def log(message):
        if message.startswith("\n▶"):
            assert run["state"] == "running" and run["proc"] is None
            assert server._stop()
            assert server._stop_pending(run)
    monkeypatch.setattr(server, "append_log", log)
    server._run_stages([SimpleNamespace(name="Training", cmd=["unused"])], str(tmp_path))
    assert started == []
    assert ended == ["stopped", "queue:stopped"]
    assert run["state"] == "stopped" and run["proc"] is None
    assert not server._stop_pending(run) and not run["first_stage_pending"]


def test_empty_attempt_releases_name_only_after_stop_ack(tmp_path, monkeypatch):
    run = dict(server._run, state="stopped", proc=Exited(), fresh_attempt=True,
               completed_training_steps=0, retry_setup=False, progress={"step": 0},
               lora="test", history_id="empty", stop_before_spawn=False)
    monkeypatch.setattr(server, "_run", run)
    calls = []
    def ended(rid, result, progress):
        assert server._stop_pending(run)
        calls.append((rid, result))
    def removed(rid):
        assert server._stop_pending(run)
        calls.append(("remove", rid))
    monkeypatch.setattr(server.history, "end", ended)
    monkeypatch.setattr(server.history, "remove", removed)
    monkeypatch.setattr(server.webqueue, "on_run_ended",
                        lambda result, *_: calls.append(("queue", result)))
    (tmp_path / "dataset.toml").write_text("keep")
    server._finish_stopped_attempt(str(tmp_path))
    assert calls == [("empty", "stopped"), ("remove", "empty"), ("queue", "stopped")]
    assert run["retry_setup"] and not server._stop_pending(run)
    assert (tmp_path / "dataset.toml").read_text() == "keep"
    assert not server.name_taken({}, {"LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "test"})


def test_stopped_attempt_keeps_trained_or_saved_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(server.history, "end", lambda *_: None)
    monkeypatch.setattr(server.webqueue, "on_run_ended", lambda *_: None)
    removed = []
    monkeypatch.setattr(server.history, "remove", removed.append)
    for fresh, steps, saved in [(True, 1, False), (False, 0, False), (True, 0, True)]:
        run = dict(server._run, state="stopped", proc=Exited(), fresh_attempt=fresh,
                   completed_training_steps=steps, retry_setup=False, progress={"step": 0},
                   lora="test", history_id="keep")
        monkeypatch.setattr(server, "_run", run)
        if saved:
            (tmp_path / "test.safetensors").write_bytes(b"checkpoint")
        server._finish_stopped_attempt(str(tmp_path))
        assert not run["retry_setup"] and not server._stop_pending(run)
    assert removed == []
    assert (tmp_path / "test.safetensors").read_bytes() == b"checkpoint"


def test_rapid_same_name_retry_keeps_both_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOGS_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_run_log", {"file": None, "path": "", "bar_at": 0})
    try:
        server._open_run_log("test")
        first = server._run_log["path"]
        server._run_log["file"].write("first attempt")
        server._open_run_log("test")
        assert server._run_log["path"] != first
        from pathlib import Path
        assert Path(first).read_text() == "first attempt"
    finally:
        if server._run_log["file"]:
            server._run_log["file"].close()
