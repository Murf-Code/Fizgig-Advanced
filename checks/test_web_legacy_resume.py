"""Legacy Krea draft/queue identities and pause/move continuation wiring."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib

import pytest

from fizgig.families.krea2 import KREA2
from fizgig.families import launch
from fizgig.krea2 import refined_int4_archive as archive
from fizgig.training import state_safety
from fizgig.web import batch_plan, helpers, server


def request(path, payload):
    h = object.__new__(server.Handler)
    h._host_ok = lambda: True
    h._api_ok = lambda *a, **k: True
    h.headers = {"X-Fizgig-Token": server.TOKEN}
    h._body = lambda: payload
    h.json = lambda data, code=200, **kw: (data, code)
    h.path = path
    return h._post()


def test_queued_memory_preview_uses_server_pin_not_preferences_or_client(tmp_path, monkeypatch):
    prefs = {"krea2_raw_dit": str(tmp_path / "current"),
             "krea2_refined_int4": str(tmp_path / "current-packed")}
    old = {"krea2_raw_dit": str(tmp_path / "pinned"), "krea2_refined_int4": ""}
    base = {"FAMILY_PRECISION": launch.PRECISION_LABELS["auto"], "BLOCKS_SWAP": "26"}
    job = archive.pin_launch(base, old)
    forged = archive.pin_launch(base, prefs, allow_download=True)
    monkeypatch.setattr(server, "load_prefs", lambda: prefs)
    monkeypatch.setattr(server, "pref_path", lambda p, k: p.get(k, ""))
    monkeypatch.setattr(server.webqueue, "get", lambda i: {"values": job} if i == "q" else None)
    monkeypatch.setattr(server, "captioner_for", lambda _: "")
    monkeypatch.setattr(server, "_look_fetch", lambda *a: "")
    monkeypatch.setattr(server, "_multi_person_notes", lambda *a, **k: {})
    monkeypatch.setattr(server.form, "state", lambda *a, **k:
                        {"kind": "standard", "hidden": [], "disabled": [], "pending": False,
                         "force": {}, "notes": {}})
    monkeypatch.setattr(server, "gpu_env", lambda env, _: env)
    monkeypatch.setattr(batch_plan, "preview", lambda desc, v, env, **kw:
                        ({"paths": {k: kw["files"][k] for k in old}, "pin": v.get(archive.PIN_KEY)}, False))
    body = {"family": "krea2", "values": forged, "queue_id": "q"}
    result, code = request("/api/form/state", body)
    assert code == 200
    assert result["vram_plan"] == {"paths": old, "pin": job[archive.PIN_KEY]}
    result, code = request("/api/form/state", {**body, "queue_id": "missing"})
    assert code == 200 and result["vram_plan"]["unavailable"]
    result, code = request("/api/form/state", {**body, "queue_id": None})
    assert code == 200 and result["vram_plan"] == {"paths": prefs, "pin": None}


def test_legacy_nf4_changes_only_fresh_draft(tmp_path, monkeypatch):
    values = {"FAMILY_PRECISION": launch.PRECISION_LABELS["nf4"], "BLOCKS_SWAP": "0"}
    migrated, _, changed = server._form_model_inputs(KREA2, values, "", {})
    assert changed and launch.precision_key(KREA2, migrated["FAMILY_PRECISION"]) == "auto"
    assert launch.precision_key(KREA2, values["FAMILY_PRECISION"]) == "nf4"
    monkeypatch.setattr(server.webqueue, "get", lambda _: {"values": dict(values)})
    for existing in ({"queue_id": "q", "values": values}, {"queue_id": "",
                      "values": {**values, "RESUME_TRAINING": str(tmp_path / "old-state")}}):
        unchanged, _, changed = server._form_model_inputs(KREA2, prefs={}, **existing)
        assert not changed and launch.precision_key(KREA2, unchanged["FAMILY_PRECISION"]) == "nf4"


def test_resume_prelaunch_write_failure_retains_pause(tmp_path, monkeypatch):
    marker = tmp_path / server.PAUSED_FILE
    marker.write_text(json.dumps({"output_name": "mine", "state_path": "/saved"}))
    blocker = tmp_path / "a_file"
    blocker.touch()
    run = dict(server._run, state="paused", proc=None)
    monkeypatch.setattr(server, "_run", run)
    monkeypatch.setattr(server.studio, "holding_gpu", lambda: False)
    monkeypatch.setattr(server.captions, "status", lambda: {"state": "idle"})
    monkeypatch.setattr(server.captions, "unload", lambda: None)
    monkeypatch.setattr(helpers, "share_stop_all", lambda: None)
    from fizgig.web import tools
    monkeypatch.setattr(tools, "holding_gpu", lambda: False)
    monkeypatch.setattr(server, "_plan", lambda *a:
                        (None, {"LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "mine"},
                         NS(problems=[], dirs=[], files=[(str(blocker / "config"), "")])))
    result = server._start_one("test", {}, "", "/saved", None, "", None, "")
    assert result.get("error") and marker.is_file() and run["state"] == "paused"


@pytest.mark.parametrize("accepted", [False, True])
def test_resume_marker_lifecycle_at_training_boundary(tmp_path, monkeypatch, accepted):
    state = tmp_path / "saved"
    state.mkdir()
    marker = tmp_path / server.PAUSED_FILE
    values = {"LORA_NAME": "mine", "LORA_OUTPUT_DIR": str(tmp_path),
              "FAMILY_PRECISION": launch.PRECISION_LABELS["nf4"]}
    side = {"output_name": "mine", "state_path": str(state), "web":
            {"family": "krea2", "values": values, "image_folder": "original"}}
    marker.write_text(json.dumps(side))
    run = dict(server._run, state="failed", proc=None, pending_pause_marker=side)
    monkeypatch.setattr(server, "_run", run)
    monkeypatch.setattr(server, "load_state", lambda: {"last_run": {
        "family": "krea2", "values": {**values, "FAMILY_PRECISION": "Auto"}, "image_folder": "retry"}})
    monkeypatch.setattr(server.webqueue, "hold", lambda *a, **kw: None)
    monkeypatch.setattr(helpers, "move_restore", lambda *a: False)
    monkeypatch.setattr(state_safety, "resolve_state", lambda p: p)
    if accepted:
        server._consume_resumed_pause(str(tmp_path))
        assert not marker.exists() and run["pending_pause_marker"] is None
    else:
        assert server._resume_failed_before_training(str(tmp_path))
        assert marker.exists() and run["state"] == "paused"
        assert run["values"] == values and run["image_folder"] == "original"


def test_helper_move_matches_models_and_checkpoint_even_without_cache_commands(tmp_path, monkeypatch):
    files = {}
    for stage in ("dit", "latents", "text"):
        local = tmp_path / stage
        local.write_text(stage)
        files[stage] = str(local)
    shas = {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in files.items()}
    monkeypatch.setattr(helpers, "_sha", lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest() if p else "")
    source = tmp_path / "state"
    source.mkdir()
    header = {"resolved_krea2_base": {"precision": "int8", "swap": 23},
              "cache_model_shas": {k: shas[k] for k in ("latents", "text")}}
    (source / "training_state.json").write_text(json.dumps(header))
    monkeypatch.setattr(state_safety, "resolve_state", lambda path: path)
    assert helpers._move_shas(str(tmp_path), "run", {"args": ["--dit", files["dit"]]},
                              state=str(source)) == shas
    assert archive.moved_execution_base("int8", header) == ("int8", 23)
    with pytest.raises(ValueError, match="differs"):
        archive.moved_execution_base("nf4", header)
    fake_srv = NS(pref_path=lambda prefs, key: prefs.get(key, ""))
    checked = helpers._moved_krea2_models(fake_srv, KREA2, files, shas, {})
    assert checked["krea2_raw_dit"] == files["dit"]
    with pytest.raises(ValueError, match="does not match"):
        helpers._moved_krea2_models(fake_srv, KREA2, files, {**shas, "dit": "f" * 64}, {})


def test_helper_requires_actual_training_acceptance(monkeypatch):
    run = {"state": "running", "history_id": "hid", "output_dir": "/moved", "training_accepted": False}
    rec = {"history_id": "hid", "output_dir": "/moved", "run": "test", "launch_pending": True}
    monkeypatch.setattr(helpers, "_mvin_save", lambda: None)
    fake_srv = NS(_run=run, _lock=server._lock)
    assert helpers._move_in_result(fake_srv, rec) == {"starting": True}
    run["state"] = "failed"
    with pytest.raises(ValueError, match="did not accept"):
        helpers._move_in_result(fake_srv, rec)
    run.update(state="running", training_accepted=True)
    assert helpers._move_in_result(fake_srv, rec)["ok"] and rec["started"]


def test_move_in_rebinds_source_pin_and_checks_destination_resume(tmp_path, monkeypatch):
    run_root = tmp_path / "moved"
    run_root.mkdir()
    state = run_root / "mine-000001-state"
    state.mkdir()
    sources = {}
    for role in ("dit", "latents", "text"):
        path = tmp_path / role
        path.write_text(role)
        sources[role] = str(path)
    shas = {r: hashlib.sha256(Path(p).read_bytes()).hexdigest() for r, p in sources.items()}
    (state / "training_state.json").write_text(json.dumps({
        "resolved_krea2_base": {"precision": "int8", "swap": 23},
        "cache_model_shas": {k: shas[k] for k in ("latents", "text")}}))
    run = dict(server._run, state="idle", proc=None, training_accepted=False)
    seen = {}
    def start(family, v, folder, **kw):
        seen.update(family=family, values=v, **kw)
        run.update(output_dir=str(run_root), history_id="moved-history", state="running")
        return {"ok": True}
    monkeypatch.setattr(server, "_run", run)
    monkeypatch.setattr(server, "_gpu_training", lambda: False)
    monkeypatch.setattr(server, "load_prefs", lambda: {})
    monkeypatch.setattr(server, "_start", start)
    monkeypatch.setattr(state_safety, "resolve_state", lambda p: p)
    monkeypatch.setattr(helpers, "models", lambda *a, **kw: {"missing": []})
    monkeypatch.setattr(helpers, "_dir", lambda *a: str(tmp_path.joinpath(*a)))
    monkeypatch.setattr(helpers, "_mvin_save", lambda: None)
    monkeypatch.setattr(helpers, "_sha", lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    record = {"run": "mine", "unpacked": True, "output_dir": str(run_root),
              "folder": str(tmp_path), "base": str(tmp_path)}
    monkeypatch.setattr(helpers, "_mvin_load", lambda: {"0123456789": record})
    old = archive.pin_launch({"FAMILY_PRECISION": "Auto", "BLOCKS_SWAP": "Auto"},
                             {"krea2_raw_dit": "/lead/old", "krea2_refined_int4": ""}, allow_download=True)
    body = {"tag": "0123456789", "run": "mine", "family": "krea2", "values": old,
            "state": state.name, "precision": "int8",
            "files": {k: {"path": v} for k, v in sources.items()}, "model_shas": shas}
    assert helpers.move_in(body) == {"starting": True}
    assert seen["family"] == "krea2" and seen["resume"] == str(state)
    assert seen["models"]["krea2_raw_dit"] == sources["dit"]
    assert seen["values"]["BLOCKS_SWAP"] == "23"
    assert seen["values"]["FAMILY_PRECISION"] == launch.PRECISION_LABELS["int8"]
    assert archive.PIN_KEY not in seen["values"] and archive.PIN_KEY in old
    assert not record.get("started")
    run["training_accepted"] = True
    assert helpers.move_in(body)["ok"] and record["started"]
