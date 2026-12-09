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
