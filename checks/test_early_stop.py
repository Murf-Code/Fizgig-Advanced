"""Early stopping on the fixed validation loss: the counter itself, a tiny CPU run whose validation plateaus and
stops early with its best check's LoRA as the final one (each check and checks every N steps, through Save & stop
and Resume), a run that keeps improving and runs to the end, and the form, the command line, the loss graph's
marker and the server's run-card note."""
import json
import os
import sys

import pytest
import torch

from safetensors import safe_open
from safetensors.torch import load_file

from fizgig.training.early_stop import EarlyStop
from test_save_stop import ROOT, SPE, _losses, _run, data, tiny  # noqa: F401  (the tiny CPU family, its fixtures)

PLATEAU = dict(validation_loss=True, validation_images=2, validation_early_stop=True, validation_patience=2,
               max_train_epochs=10, learning_rate=1e-9, lr_scheduler="constant")


def _same(a, b):
    x, y = load_file(str(a)), load_file(str(b))
    return x.keys() == y.keys() and all((x[k] == y[k]).all() for k in x)


def _epoch_meta(path):
    with safe_open(str(path), "pt") as f:
        return f.metadata().get("ss_epoch")


def test_counter():
    es = EarlyStop(patience=2, min_delta=0.001)
    assert es.observe(1.0, 10, 1) == "best"
    assert es.observe(0.9995, 20, 2) == "wait"          # under 0.1% better: noise, not progress
    assert es.observe(0.95, 30, 3) == "best" and es.bad == 0 and es.best_step == 30
    assert es.observe(0.96, 40, 4) == "wait"
    assert es.observe(0.951, 50, 5) == "stop" and es.stopped
    again = EarlyStop(patience=2)
    assert again.load_state_dict(es.state_dict()) is False  # a Continue after it stopped: counts afresh
    assert again.bad == 0 and again.best == 0.95 and not again.stopped
    mid = EarlyStop(patience=3)
    mid.observe(1.0, 1, 1)
    mid.observe(1.0, 2, 1)
    back = EarlyStop(patience=3)
    assert back.load_state_dict(mid.state_dict()) and back.bad == 1      # a resume carries the count on
    assert back.observe(5.0, 3, 1, seg=1) == "best"     # validation changed what it checks: a new best


def test_plateau_stops_early_with_the_best_lora_as_final(tiny, tmp_path, caplog):
    T, cfg = tiny
    out = tmp_path / "plateau"
    caplog.set_level("INFO")
    assert _run(T, cfg, out, **PLATEAU) == "done"
    # checks at the end of epochs 1, 2, 3: the best is epoch 1's, then 2 without better -> stop after epoch 3
    assert "[early stop] no better for 2 checks: stopping at step 12. Best was step 4 (epoch 1)" in caplog.text
    assert "[early stop] Final LoRA = best validation, step 4 (epoch 1): t.safetensors" in caplog.text
    assert _same(out / "t.safetensors", out / "t-000001.safetensors") and _epoch_meta(out / "t.safetensors") == "1"
    assert not _same(out / "t.safetensors", out / "t-000003.safetensors")
    assert (out / "t-000003.safetensors").exists() and not (out / "t-000004.safetensors").exists()  # normal saves
    assert not (out / "t-best.safetensors").exists()                # the final is the best: not kept twice
    assert not (out / "t-000010.safetensors").exists()
    assert len(_losses(out)) == 3 * SPE
    from fizgig.training import step_log
    g = step_log.read(step_log.loss_path(str(out), "t"))
    assert g["stop"] == {"step": 12, "epoch": 3, "best_step": 4, "best_epoch": 1, "best": g["stop"]["best"]}


def test_every_n_steps_through_save_and_stop_and_resume(tiny, tmp_path, caplog):
    T, cfg = tiny
    out = tmp_path / "steps"
    args = {**PLATEAU, "validation_every_steps": 2, "validation_patience": 3}
    assert _run(T, cfg, out, press_at=SPE + 2, **args) == "stopped"   # Save & stop part-way through the count
    es = json.loads((out / "t-000002-state" / "training_state.json").read_text())["early_stop"]
    best, bad = es["best_step"], es["bad"]
    assert best <= SPE and bad == (SPE + 2 - best) // 2 and 0 < bad < 3   # the restore point holds the count
    assert list(out.glob("t-best-early-*-run*.safetensors"))
    os.remove(out / ".pause_requested")
    caplog.set_level("INFO")
    assert _run(T, cfg, out, resume=str(out / "t-000002-state"), **args) == "done"
    assert f"no better for {bad + 1}/3 checks" in caplog.text or bad + 1 == 3   # carried on from the restore point
    stop = best + 3 * 2
    assert f"stopping at step {stop}. Best was step {best} (epoch 1)" in caplog.text
    assert [r["s"] for r in _losses(out)] == list(range(1, stop + 1))
    # stopped inside an epoch: no numbered save for it; at an epoch's last step: that epoch's save as usual
    assert (out / f"t-{-(-stop // SPE):06d}.safetensors").exists() == (stop % SPE == 0)
    assert _epoch_meta(out / "t.safetensors") == "1" and not (out / "t-best.safetensors").exists()


def test_still_improving_runs_to_the_end_and_keeps_the_best(tiny, tmp_path, caplog):
    T, cfg = tiny
    out = tmp_path / "better"
    caplog.set_level("INFO")
    assert _run(T, cfg, out, validation_loss=True, validation_images=2, validation_early_stop=True,
                validation_patience=2, learning_rate=1e-3) == "done"
    assert "stopping" not in caplog.text and "[early stop] didn't stop early" in caplog.text
    assert list(out.glob("t-best-early-*-run*.safetensors")) and (out / "t-000003.safetensors").exists()


def test_off_without_validation(tiny, tmp_path, caplog):
    T, cfg = tiny
    caplog.set_level("INFO")
    assert _run(T, cfg, tmp_path / "noval", validation_early_stop=True, max_train_epochs=2) == "done"
    assert "[early stop] off: it needs Image Validation" in caplog.text


def test_form_and_command(tmp_path):
    from fizgig.families import form, launch, registry
    desc = registry.get("moss_image")
    rows = {r["key"]: r for sec in form.form(desc)["sections"] if sec["id"] == "validation" for r in sec["rows"]}
    assert rows["VALIDATION_EARLY_STOP"]["kind"] == "check" and form.DEFAULTS["VALIDATION_EARLY_STOP"] is False
    assert form.DEFAULTS["VALIDATION_PATIENCE"] == "3"
    st = form.state(desc, {**form.DEFAULTS, "VALIDATION_HOLDOUT": False})
    assert {"VALIDATION_EARLY_STOP", "VALIDATION_PATIENCE"} <= set(st["disabled"])   # Image Validation off
    st = form.state(desc, {**form.DEFAULTS})
    assert "VALIDATION_EARLY_STOP" not in st["disabled"]
    assert "VALIDATION_PATIENCE" in st["disabled"]
    st = form.state(desc, {**form.DEFAULTS, "VALIDATION_LOSS": True})
    assert "VALIDATION_EARLY_STOP" not in st["disabled"] and "VALIDATION_PATIENCE" in st["disabled"]
    st = form.state(desc, {**form.DEFAULTS, "VALIDATION_LOSS": True, "VALIDATION_EARLY_STOP": True})
    assert not {"VALIDATION_EARLY_STOP", "VALIDATION_PATIENCE"} & set(st["disabled"])

    img = tmp_path / "img"
    img.mkdir()
    (img / "a.png").write_bytes(b"x")
    (img / "a.txt").write_text("a photo", encoding="utf-8")
    models = {}
    for mf in desc.model_files:
        if mf.required or mf.pref_key == desc.training_adapter:
            f = tmp_path / f"{mf.pref_key}.safetensors"
            f.write_bytes(b"0")
            models[mf.pref_key] = str(f)

    def cmd(**v):
        inp = form.inputs(desc, {**form.DEFAULTS, "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
                                 "DATASET_CONFIG": str(tmp_path / "dataset.toml"), **v},
                          models=models, python=sys.executable, repo_dir=str(tmp_path), image_folder=str(img),
                          cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "out" / "sample"))
        return launch.plan(desc, inp).stages[-1].cmd
    c = cmd(VALIDATION_LOSS=True, VALIDATION_EARLY_STOP=True, VALIDATION_PATIENCE="5")
    assert "--validation_early_stop" in c and c[c.index("--validation_patience") + 1] == "5"
    assert "--validation_early_stop" not in cmd(VALIDATION_LOSS=False, VALIDATION_EARLY_STOP=True)
    assert "--validation_early_stop" not in cmd(VALIDATION_LOSS=True)


def test_server_note_and_outputs():
    from fizgig.web import server
    line = "INFO:fizgig.families.train:[early stop] Final LoRA = best validation, step 40 (epoch 4): t.safetensors\n"
    assert server.early_stop_note(line) == ("Stopped early: validation stopped improving. Final LoRA = the best "
                                            "check, step 40 (epoch 4).")
    assert server.early_stop_note("INFO:x:[early stop] best so far: 0.7 at step 4") == ""
    assert server._CKPT.match("my-lora-best").group(1) == "my-lora"   # listed with its run, not as its own
    src = open(os.path.join(ROOT, "src/fizgig/web/server.py"), encoding="utf-8").read()
    assert 'and not _run.get("early_stop"))' in src                      # a pending Pause doesn't turn it into one
    js = open(os.path.join(ROOT, "src/fizgig/web/static/app.js"), encoding="utf-8").read()
    assert "const es = data.stop;" in js and '"lg-stop"' in js


def test_owned_best_versions(tmp_path):
    import pytest
    from pathlib import Path
    from fizgig.training.early_stop import keep_best, owned_best_path
    a, ap = keep_best(tmp_path, "t", "run-a", lambda p: Path(p).write_bytes(b"A"))
    b, bp = keep_best(tmp_path, "t", "run-b", lambda p: Path(p).write_bytes(b"B"))
    assert ap != bp and not Path(owned_best_path(tmp_path, "t", "run-b", a)).exists()
    assert owned_best_path(tmp_path, "t", "run-a", "../bad") is None
    def fail(p):
        Path(p).write_bytes(b"partial")
        raise OSError("disk full")
    with pytest.raises(OSError):
        keep_best(tmp_path, "t", "run-a", fail)
    assert Path(ap).read_bytes() == b"A" and Path(bp).read_bytes() == b"B"
    assert len(list(tmp_path.glob("*.safetensors"))) == 2


def test_continue_retains_original_best(tiny, tmp_path):
    T, cfg = tiny
    out = tmp_path / "continuation"
    args = {**PLATEAU, "save_state_on_train_end": True}
    assert _run(T, cfg, out, **args) == "done"
    original = out / "original.safetensors"
    original.write_bytes((out / "t.safetensors").read_bytes())
    assert _run(T, cfg, out, resume=str(out / "t-000003-state"), **args) == "done"
    assert _same(original, out / "t.safetensors")


def test_owned_best_outputs_stay_grouped():
    from fizgig.web.server import _CKPT
    for stem in ("t-best-early-" + "a"*32 + "-run" + "b"*16,
                 "t-best-val-run" + "a"*16 + "-step0000105",
                 "t-best-train-step0000105", "t-best", "t-000001"):
        assert _CKPT.match(stem).group(1) == "t"


def test_best_retention_prunes_only_new_superseded_versions(tmp_path):
    from pathlib import Path
    from fizgig.training.early_stop import BestRetention, keep_best
    write = lambda p: Path(p).write_bytes(b"model")
    legacy_token, legacy = keep_best(tmp_path, "t", "r", write)
    other_token, other = keep_best(tmp_path, "t", "other", write)
    retention = BestRetention(tmp_path, "t", "r")
    first, old = retention.keep(write)
    second, active = retention.keep(write)
    retention.prune(second)
    assert not Path(old).exists()
    assert Path(active).exists() and Path(legacy).exists() and Path(other).exists()


def test_vesper_stop_waits_for_epoch_boundary():
    from fizgig.training.early_stop import stop_at_boundary
    assert not stop_at_boundary(epoch_only=True, epoch_finished=False)
    assert stop_at_boundary(epoch_only=True, epoch_finished=True)
    assert stop_at_boundary(epoch_only=False, epoch_finished=False)


def test_embedded_best_recovers_after_external_copy_removed(tiny, tmp_path):
    T, cfg = tiny
    out = tmp_path / "embedded"
    args = {**PLATEAU, "save_state_on_train_end": True}
    assert _run(T, cfg, out, **args) == "done"
    state = out / "t-000003-state"
    from fizgig.training.state_safety import verified_state
    assert verified_state(state, fresh=True)
    assert _same(state / "early-best.safetensors", out / "t.safetensors")
    original = out / "original.safetensors"
    original.write_bytes((out / "t.safetensors").read_bytes())
    for p in out.glob("t-best-early-*-run*.safetensors"):
        p.unlink()
    assert _run(T, cfg, out, resume=str(state), **args) == "done"
    assert _same(original, out / "t.safetensors")


@pytest.mark.parametrize("helper_returns", [True, False])
def test_shared_round_checks_only_settled_weights(tiny, tmp_path, monkeypatch, caplog, helper_returns):
    """Exercise the actual lead trainer's combine/recovery path through a file-protocol fixture."""
    from pathlib import Path
    from safetensors.torch import save_file
    from fizgig.training import step_log
    T, cfg = tiny
    # A single picture per batch makes the helper's image split exact.
    one = tmp_path / "single.toml"
    one.write_text(Path(cfg).read_text().replace("batch_size = 2", "batch_size = 1"))
    out = tmp_path / "shared"
    monkeypatch.setattr(T, "_helper_share", lambda *a, **k: {"name": "fixture", "frac": .5, "every": 2})
    write_json = T._write_json
    def transport(path, data):
        write_json(path, data)
        if Path(path).name != "job.json":
            return
        folder = Path(path).parent
        assert data["epochs"] == [1, 2]
        if helper_returns:
            initial = load_file(str(folder / "start.safetensors"))
            save_file({k: torch.full_like(v, .001) for k, v in initial.items()},
                      str(folder / "theirs.safetensors"))
        else:
            write_json(str(folder / "failed.json"), {"reason": "fixture"})
    monkeypatch.setattr(T, "_write_json", transport)
    caplog.set_level("INFO")
    assert _run(T, str(one), out, max_train_epochs=2, save_every_n_epochs=2,
                gradient_checkpointing=True, gradient_accumulation_steps=3,
                validation_loss=True, validation_images=2, validation_every_steps=1,
                validation_early_stop=True, validation_patience=100,
                best_checkpoint_mode="validation", best_checkpoint_cooldown=1) == "done"
    graph = step_log.read(step_log.loss_path(str(out), "t"))
    assert [row[0] for row in graph["val"]] == [0, 16]
    assert ("combined -" if helper_returns else "share didn't come back") in caplog.text
    assert list(out.glob("t-best-val-run*-step*.safetensors"))
    assert graph.get("stop") is None


def test_vesper_early_stop_seals_epoch_and_continues(tiny, tmp_path, monkeypatch):
    """Use the actual compact optimizer, with a deterministic plateau signal."""
    from fizgig.training import vesper, step_log
    from fizgig.training.val_loss import FixedValidation
    from fizgig.training.state_safety import verified_state
    T, cfg = tiny
    monkeypatch.setattr(FixedValidation, "run", lambda *a, **k: (1.0, [1.0] * 4, 0.0))
    out = tmp_path / "vesper"
    args = {**PLATEAU, "optimizer_type": "lora_tsd", "optimizer_args": vesper.COMPACT_ARGS,
            "learning_rate": .005, "ema_decay": .98, "validation_every_steps": 1,
            "validation_patience": 1, "max_train_epochs": 4, "save_state_on_train_end": True}
    assert _run(T, cfg, out, **args) == "done"
    state = out / "t-000001-state"
    assert verified_state(state, fresh=True)
    meta = json.loads((state / "training_state.json").read_text())
    assert meta["epoch"] == 1 and meta["global_step"] == SPE and "mid_epoch" not in meta
    payload = torch.load(state / "vesper-wip.pt", weights_only=True, map_location="cpu")
    assert payload["counter"] == SPE and payload["step"] == SPE
    graph = step_log.read(step_log.loss_path(str(out), "t"))
    assert graph["stop"]["step"] == SPE and graph["stop"]["best_step"] == 1
    original = out / "original.safetensors"
    original.write_bytes((out / "t.safetensors").read_bytes())
    assert _run(T, cfg, out, resume=str(state), **args) == "done"
    state2 = out / "t-000002-state"
    assert verified_state(state2, fresh=True)
    payload2 = torch.load(state2 / "vesper-wip.pt", weights_only=True, map_location="cpu")
    assert payload2["counter"] == 2 * SPE and payload2["step"] == 2 * SPE
    assert _same(original, out / "t.safetensors")


def test_shared_round_real_cpu_helper_trainer(tiny, tmp_path, monkeypatch, caplog):
    """Separate trainer processes exchange actual weights via the helper file protocol.

    The transport is local disk, not the web Helpers network service or CUDA.
    """
    import shutil
    import subprocess
    import time
    from pathlib import Path
    from fizgig.training import step_log
    T, cfg = tiny
    one = tmp_path / "single.toml"
    one.write_text(Path(cfg).read_text().replace("batch_size = 2", "batch_size = 1"))
    out = tmp_path / "lead"
    worker_dir = tmp_path / "worker-jobs"
    worker_dir.mkdir()
    worker_out = tmp_path / "worker-output"
    worker_log = tmp_path / "worker.log"
    runner = r"""
import dataclasses, sys
from pathlib import Path
root, cfg, out, jobs = sys.argv[1:]
sys.path[:0] = [str(Path(root) / "checks"), str(Path(root) / "src")]
import torch
from test_save_stop import TinyDriver, _CpuTorch
from fizgig.families import registry, train as T
registry.FAMILIES["zimage"] = dataclasses.replace(registry.FAMILIES["zimage"],
    driver="test_save_stop:TinyDriver", batch_training=True)
T.torch = _CpuTorch("torch")
torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
torch.cuda.max_memory_reserved = lambda *a, **k: 0
T.train_family("zimage", "x", cfg, out, "t", network_dim=4, network_alpha=4,
    learning_rate=.001, lr_scheduler="constant", max_train_epochs=2,
    seed=7, compile_blocks="off", gradient_checkpointing=True,
    gradient_accumulation_steps=3, validation_loss=True, validation_images=2,
    validation_every_steps=1, validation_early_stop=True, validation_patience=100,
    share_worker=jobs)
"""
    monkeypatch.setattr(T, "_helper_share", lambda *a, **k: {"name": "cpu-worker", "frac": .5, "every": 2})
    write_json = T._write_json
    def transport(path, data):
        write_json(path, data)
        if Path(path).name != "job.json":
            return
        folder = Path(path).parent
        start = worker_dir / "start.safetensors"
        delta = worker_dir / "delta.safetensors"
        shutil.copyfile(folder / "start.safetensors", start)
        write_json(str(worker_dir / "round.job.json"), {**data, "start": str(start), "out": str(delta)})
        # A separate Python process has its own real trainer, optimizer and RNG.
        with worker_log.open("w") as log:
            proc = subprocess.Popen([sys.executable, "-c", runner, ROOT, str(one), str(worker_out),
                                     str(worker_dir)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 90
                done = worker_dir / "round.done.json"
                while not done.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(.1)
                assert done.exists(), worker_log.read_text(errors="replace")
                result = json.loads(done.read_text())
                assert result["ok"] and result["steps"] == 8
                weights = load_file(str(delta))
                assert weights and any(torch.count_nonzero(v).item() for v in weights.values())
                shutil.copyfile(delta, folder / "theirs.safetensors")
                (worker_dir / "stop").touch()
                assert proc.wait(timeout=15) == 0, worker_log.read_text(errors="replace")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
    monkeypatch.setattr(T, "_write_json", transport)
    caplog.set_level("INFO")
    assert _run(T, str(one), out, max_train_epochs=2, save_every_n_epochs=2,
                lr_scheduler="constant", gradient_checkpointing=True, gradient_accumulation_steps=3,
                validation_loss=True, validation_images=2, validation_every_steps=1,
                validation_early_stop=True, validation_patience=100,
                best_checkpoint_mode="validation", best_checkpoint_cooldown=1) == "done"
    graph = step_log.read(step_log.loss_path(str(out), "t"))
    assert [row[0] for row in graph["val"]] == [0, 16]
    assert "combined -" in caplog.text
    assert list(out.glob("t-best-val-run*-step*.safetensors"))
    assert "[validation] step" not in worker_log.read_text(errors="replace")


@pytest.mark.parametrize("accum", [1, 2, 4, 8])
@pytest.mark.parametrize("frac", [.375, .625])
@pytest.mark.parametrize("helper_returns", [True, False])
def test_shared_scheduler_uneven_split(tiny, tmp_path, monkeypatch, accum, frac, helper_returns):
    """Measure the actual lead scheduler with an uneven eight-image split.

    The global schedule must match a full-dataset run even when a helper
    fails and its images are caught up locally. Preserve local optimizer cadence.
    """
    import math
    from pathlib import Path
    from safetensors.torch import save_file
    T, cfg = tiny
    one = tmp_path / "scheduler-single.toml"
    one.write_text(Path(cfg).read_text().replace("batch_size = 2", "batch_size = 1"))
    out = tmp_path / "scheduler-share"
    monkeypatch.setattr(T, "_helper_share", lambda *a, **k: {"name": "fixture", "frac": frac, "every": 2})
    write_json = T._write_json
    local_steps = []
    def transport(path, data):
        write_json(path, data)
        if Path(path).name == "lead.json":
            local_steps.append(data["steps"])
        if Path(path).name == "job.json":
            folder = Path(path).parent
            if helper_returns:
                initial = load_file(str(folder / "start.safetensors"))
                save_file({k: torch.zeros_like(v) for k, v in initial.items()},
                          str(folder / "theirs.safetensors"))
            else:
                write_json(str(folder / "failed.json"), {"reason": "fixture"})
    monkeypatch.setattr(T, "_write_json", transport)
    build = T._step_scheduler
    schedules, optimizer_positions, clock_positions = [], [], []
    effective_rates, updated_weights = [], []
    before = []
    def record(*args, **kwargs):
        scheduler = build(*args, **kwargs)
        schedules.append(scheduler)
        def before_step(opt, *_):
            optimizer_positions.append(scheduler.last_epoch)
            effective_rates.append(opt.param_groups[0]["lr"])
            before[:] = [(p, p.detach().clone()) for g in opt.param_groups for p in g["params"]]
        def after_step(*_):
            updated_weights.append(any(not torch.equal(p, old) for p, old in before))
        scheduler.optimizer.register_step_pre_hook(before_step)
        scheduler.optimizer.register_step_post_hook(after_step)
        original_step = scheduler.step
        def clock_step(*a, **k):
            result = original_step(*a, **k)
            clock_positions.append(scheduler.last_epoch)
            return result
        scheduler.step = clock_step
        return scheduler
    monkeypatch.setattr(T, "_step_scheduler", record)
    assert _run(T, str(one), out, max_train_epochs=2, save_every_n_epochs=2,
                lr_scheduler="linear", lr_warmup_steps=2,
                gradient_checkpointing=True, gradient_accumulation_steps=accum) == "done"
    assert len(schedules) == 1 and local_steps == [2 * (8 - round(8 * frac))]
    actual = schedules[0].last_epoch
    expected = 2 * math.ceil(8 / accum)
    assert actual == expected
    assert clock_positions == list(range(1, expected + 1))
    local = 2 * math.ceil((8 - round(8 * frac)) / accum)
    catchup = 0 if helper_returns else math.ceil(2 * round(8 * frac) / accum)
    assert len(optimizer_positions) == local + catchup
    assert optimizer_positions == sorted(optimizer_positions)
    assert all(0 <= pos < expected for pos in optimizer_positions[:local])
    assert optimizer_positions[local:] == [expected] * catchup
    assert all(lr > 0 for lr in effective_rates[local:])
    if catchup:
        assert all(updated_weights[local:])
    assert [g["lr"] for g in schedules[0].optimizer.param_groups] == schedules[0].get_last_lr()
