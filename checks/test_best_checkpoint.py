"""Rolling-best checkpoint scoring, persistence and CLI/UI regression checks."""
import json
import math

from fizgig.training.best_checkpoint import RollingBest, save_snapshot


def test_train_smoothing_requires_complete_window():
    t = RollingBest("train", window=3, cooldown=4, min_delta=0.05)
    assert t.training(0.5, 1) is None
    assert t.training(0.4, 2) is None
    score = t.training(0.3, 3)
    assert score is not None and math.isclose(score, 0.4)
    t.saved(score, 3, 1)
    assert t.training(0.2, 4) is None
    assert t.training(0.15, 5) is None
    assert t.training(0.1, 6) is None  # even a lower score cannot write within cooldown
    assert t.training(0.1, 7) < 0.4 * 0.95


def test_train_optimize_boundary_and_invalid_losses():
    t = RollingBest("train", window=2, cooldown=1)
    assert t.training(float("nan"), 1) is None
    assert t.training(float("inf"), 2) is None
    assert t.training(-1, 3) is None
    assert t.training(0.3, 4, ready=False) is None
    assert math.isclose(t.training(0.2, 5, ready=True), 0.25)


def test_validation_ignores_noise_and_resets_when_validation_set_changes():
    t = RollingBest("validation", cooldown=5, min_delta=0.01)
    assert t.validation(0.25, 10, seg=0) == 0.25
    t.saved(0.25, 10, 1, seg=0)
    assert t.validation(0.249, 15, seg=0) is None  # less than 1% relative
    assert t.validation(0.23, 15, seg=0) == 0.23
    t.saved(0.23, 15, 1, seg=0)
    assert t.validation(0.21, 16, seg=0) is None  # cooldown
    assert t.validation(0.4, 17, seg=1) == 0.4  # different validation set, incomparable


def test_best_score_advances_only_after_saver_commits():
    t = RollingBest("train", window=2, cooldown=10)
    assert t.training(0.2, 1) is None
    assert math.isclose(t.training(0.1, 2), 0.15)
    assert t.best is None  # save failed or was never called
    assert math.isclose(t.training(0.1, 3), 0.1)
    t.saved(0.1, 3, 1)
    assert t.best == 0.1 and t.step == 3 and t.epoch == 1


def test_resume_restores_score_but_not_training_window(tmp_path):
    path = tmp_path / "best.json"
    original = RollingBest("train", window=3, cooldown=50)
    original.saved(0.14, 200, 4)
    save_snapshot(str(path), original.snapshot())
    loaded = RollingBest("train", window=3, cooldown=50)
    assert not loaded.restore(str(path), checkpoint_exists=False)
    assert loaded.restore(str(path), checkpoint_exists=True)
    assert loaded.best == 0.14 and loaded.step == 200
    assert len(loaded.values) == 0
    assert not RollingBest("train", window=8, cooldown=50).restore(
        str(path), checkpoint_exists=True)


def test_saved_metadata_is_atomic_json(tmp_path):
    path = tmp_path / "rolling.json"
    save_snapshot(str(path), {"mode": "validation", "score": 0.01})
    assert json.loads(path.read_text())["score"] == 0.01
    assert not (tmp_path / "rolling.json.tmp").exists()


def test_checkpoint_modes_and_ui_choices():
    from fizgig.families import form
    from fizgig.training.best_checkpoint import MODES
    assert MODES == ("off", "train", "validation")
    assert form.DEFAULTS["BEST_CHECKPOINT_MODE"] == "Off"
    assert form.DEFAULTS["BEST_CHECKPOINT_COOLDOWN"] == "100"


def test_best_checkpoint_mode_is_in_save_cadence_only():
    from fizgig.families import form
    from fizgig.families.registry import get
    rows = [r for section in form.form(get("krea2"))["sections"]
            for r in section["rows"] if r and r.get("key") == "BEST_CHECKPOINT_MODE"]
    assert len(rows) == 1
    assert rows[0]["place"] == "save_cadence"
    assert rows[0]["choices"] == ["Off", "Smoothed training loss", "Fixed validation loss"]


def test_parser_accepts_both_modes_without_old_cli_changes():
    from fizgig.families.train import setup_parser
    p = setup_parser()
    assert p.get_default("best_checkpoint_mode") == "off"
    assert p.get_default("best_checkpoint_window") == 128
    assert p.get_default("best_checkpoint_min_delta") == 0.005


def _training_command(tmp_path, best_mode):
    from fizgig.families import form, launch
    from fizgig.families.registry import get
    desc = get("krea2")
    vals = {**form.DEFAULTS, "LORA_NAME": "rolling", "LORA_OUTPUT_DIR": str(tmp_path),
            "DATASET_CONFIG": str(tmp_path / "dataset.toml"),
            "BEST_CHECKPOINT_MODE": best_mode, "VALIDATION_LOSS": False}
    inputs = form.inputs(desc, vals, models={}, python="python",
                         repo_dir=str(tmp_path), image_folder=str(tmp_path / "images"),
                         cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "sample"))
    return launch.train_command(desc, inputs, launch.LaunchPlan())


def test_off_mode_keeps_training_arguments_unchanged(tmp_path):
    cmd = _training_command(tmp_path, "Off")
    assert "--best_checkpoint_mode" not in cmd


def test_training_mode_enables_rolling_smoothing_without_validation(tmp_path):
    cmd = _training_command(tmp_path, "Smoothed training loss")
    assert cmd[cmd.index("--best_checkpoint_mode") + 1] == "train"
    assert cmd[cmd.index("--best_checkpoint_window") + 1] == "128"
    assert "--validation_loss" not in cmd


def test_validation_best_enables_fixed_check_without_early_stop(tmp_path):
    cmd = _training_command(tmp_path, "Fixed validation loss")
    assert cmd[cmd.index("--best_checkpoint_mode") + 1] == "validation"
    assert "--validation_loss" in cmd
    assert "--validation_early_stop" not in cmd


def test_step_named_best_checkpoint_and_legacy_resume(tmp_path):
    from fizgig.training.best_checkpoint import checkpoint_path, previous_checkpoint
    from pathlib import Path
    for mode, suffix in (("train", "train"), ("validation", "val")):
        legacy = tmp_path / f"test-best-{suffix}.safetensors"
        meta = tmp_path / f".test-best-{suffix}.json"
        t = RollingBest(mode)
        t.saved(.2, 260, 10)
        legacy.write_bytes(b"legacy")
        save_snapshot(str(meta), t.snapshot())
        assert previous_checkpoint(legacy, meta, mode) == str(legacy)
        path = checkpoint_path(legacy, 360)
        assert Path(path).name == f"test-best-{suffix}-step0000360.safetensors"
        assert checkpoint_path(legacy, 10000000).endswith("-step10000000.safetensors")
        Path(path).write_bytes(b"new")
        t.saved(.1, 360, 14)
        save_snapshot(str(meta), {**t.snapshot(), "checkpoint_filename": Path(path).name})
        assert previous_checkpoint(legacy, meta, mode) == path
        resumed = RollingBest(mode)
        assert resumed.restore(str(meta), checkpoint_exists=previous_checkpoint(legacy, meta, mode) is not None)
        assert resumed.step == 360
        Path(path).unlink()
        assert previous_checkpoint(legacy, meta, mode) is None  # no false fallback to legacy
        save_snapshot(str(meta), {**t.snapshot(), "checkpoint_filename": "../unrelated.safetensors"})
        assert previous_checkpoint(legacy, meta, mode) is None


def test_step_named_install_preserves_previous_on_failure(tmp_path):
    import pytest
    from pathlib import Path
    from fizgig.training.best_checkpoint import checkpoint_path, install_checkpoint
    base = tmp_path / "test-best-train.safetensors"
    old = Path(checkpoint_path(base, 100))
    new = checkpoint_path(base, 200)
    old.write_bytes(b"old")
    def fail(path):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        install_checkpoint(new, fail)
    assert old.read_bytes() == b"old"
    assert not Path(new).exists() and not Path(new+".tmp.safetensors").exists()
    install_checkpoint(new, lambda path: Path(path).write_bytes(b"new"))
    assert Path(new).read_bytes() == b"new" and old.read_bytes() == b"old"


def test_default_window_and_explicit_override():
    from fizgig.training.best_checkpoint import DEFAULT_WINDOW
    from fizgig.families import form
    from fizgig.families.registry import get
    assert DEFAULT_WINDOW == 128
    assert form.DEFAULTS["BEST_CHECKPOINT_WINDOW"] == "128"
    row = next(r for section in form.form(get("krea2"))["sections"]
               for r in section["rows"] if r and r.get("key") == "BEST_CHECKPOINT_WINDOW")
    assert row["default"] == "128"
    tracker = RollingBest("train")
    for step in range(1, 128):
        assert tracker.training(0.25, step) is None
    assert tracker.training(0.25, 128) == 0.25
    custom = RollingBest("train", window=64)
    for step in range(1, 64):
        assert custom.training(0.25, step) is None
    assert custom.training(0.25, 64) == 0.25
    assert RollingBest("validation").validation(0.25, 1) == 0.25


def test_restore_rejects_non_object_metadata_without_mutating_state(tmp_path):
    path = tmp_path / "best.json"
    for mode in ("train", "validation"):
        tracker = RollingBest(mode)
        tracker.saved(.25, 100, 2, seg=3)
        before = tracker.snapshot()
        for malformed in (None, [], [1], 42, True, "not an object"):
            path.write_text(json.dumps(malformed), encoding="utf-8")
            assert not tracker.restore(str(path), checkpoint_exists=True)
            assert tracker.snapshot() == before


def test_retained_checkpoint_marker_uses_committed_sidecar_and_existing_file(tmp_path):
    from pathlib import Path
    from fizgig.training.best_checkpoint import checkpoint_path, retained_checkpoint
    base = tmp_path / "run-best-train.safetensors"
    meta = tmp_path / ".run-best-train.json"
    t = RollingBest("train")
    assert retained_checkpoint(tmp_path, "run", "Smoothed training loss") is None
    old = Path(checkpoint_path(base, 128))
    old.write_bytes(b"saved")
    t.saved(.15, 128, 1)
    save_snapshot(str(meta), {**t.snapshot(), "checkpoint_filename": old.name})
    expected = {"mode": "train", "step": 128, "epoch": 1, "score": .15, "filename": old.name}
    assert retained_checkpoint(tmp_path, "run", "Smoothed training loss") == expected
    new = Path(checkpoint_path(base, 260))
    new.write_bytes(b"new")
    # A candidate or an uncommitted save cannot move the star.
    assert retained_checkpoint(tmp_path, "run", "train") == expected
    t.saved(.13, 260, 2)
    save_snapshot(str(meta), {**t.snapshot(), "checkpoint_filename": new.name})
    assert retained_checkpoint(tmp_path, "run", "train")["step"] == 260
    assert retained_checkpoint(tmp_path, "run", "Off") is None
    assert retained_checkpoint(tmp_path, "run", "Fixed validation loss") is None
    new.unlink()
    assert retained_checkpoint(tmp_path, "run", "train") is None
    save_snapshot(str(meta), {**t.snapshot(), "checkpoint_filename": old.name})
    assert retained_checkpoint(tmp_path, "run", "train") is None


def test_retained_checkpoint_marker_validation_and_legacy_metadata(tmp_path):
    from fizgig.training.best_checkpoint import retained_checkpoint
    meta = tmp_path / ".run-best-val.json"
    legacy = tmp_path / "run-best-val.safetensors"
    legacy.write_bytes(b"saved")
    t = RollingBest("validation")
    t.saved(.1234, 0, 0, seg=0)
    save_snapshot(str(meta), t.snapshot())
    assert retained_checkpoint(tmp_path, "run", "Fixed validation loss") == {
        "mode": "validation", "step": 0, "epoch": 0, "score": .1234, "filename": legacy.name}
    for bad in ({"step": True}, {"epoch": -1}, {"score": float("nan")}, {"score": "0.1"},
                {"mode": "train"}, {"checkpoint_filename": "../unrelated.safetensors"}):
        save_snapshot(str(meta), {**t.snapshot(), **bad})
        assert retained_checkpoint(tmp_path, "run", "validation") is None
    meta.write_text("{", encoding="utf-8")
    assert retained_checkpoint(tmp_path, "run", "validation") is None


def test_best_publication_failure_preserves_committed_state(tmp_path, monkeypatch):
    from fizgig.training import best_checkpoint as bc
    legacy = str(tmp_path / "a-best-train.safetensors")
    meta = str(tmp_path / ".a-best-train.json")
    tracker = bc.RollingBest("train")
    def writer(path):
        from pathlib import Path
        Path(path).write_bytes(b"model")
    first = bc.publish(tracker, legacy, meta, score=2., step=10, epoch=1, seg=None,
                       run_id="first", write=writer)
    assert bc.retained_checkpoint(str(tmp_path), "a", "train", run_id="first")["step"] == 10
    assert bc.retained_checkpoint(str(tmp_path), "a", "train", run_id="second") is None
    def fail(*a, **kw):
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(bc, "save_snapshot", fail)
        import pytest
        with pytest.raises(OSError):
            bc.publish(tracker, legacy, meta, score=1., step=10, epoch=1, seg=None,
                       run_id="second", write=writer)
    from pathlib import Path
    assert Path(first).read_bytes() == b"model"
    assert tracker.best == 2.
    assert not Path(bc.checkpoint_path(legacy,10,"second")).exists()
    second = bc.publish(tracker, legacy, meta, score=1., step=10, epoch=1, seg=None,
                        run_id="second", write=writer)
    assert first != second and tracker.best == 1.
    assert bc.retained_checkpoint(str(tmp_path), "a", "train", run_id="first") is None


def test_run_owned_sidecars_restore_and_isolate(tmp_path):
    from fizgig.training import best_checkpoint as bc
    from pathlib import Path
    legacy = str(tmp_path / "a-best-train.safetensors")
    shared = str(tmp_path / ".a-best-train.json")
    def writer(path):
        Path(path).write_bytes(b"model")
    a, b = bc.RollingBest("train"), bc.RollingBest("train")
    ma, mb = bc.run_metadata_path(shared, "a"), bc.run_metadata_path(shared, "b")
    pa = bc.publish(a, legacy, ma, score=.2, step=10, epoch=1, seg=None, run_id="a", write=writer)
    pb = bc.publish(b, legacy, mb, score=.1, step=10, epoch=1, seg=None, run_id="b", write=writer)
    assert ma != mb and pa != pb
    assert bc.previous_checkpoint(legacy, mb, "train", run_id="a") is None
    resumed = bc.RollingBest("train")
    assert not resumed.restore(mb, checkpoint_exists=True, run_id="a")
    assert resumed.restore(ma, checkpoint_exists=True, run_id="a")
    assert resumed.best == .2
    assert bc.retained_checkpoint(tmp_path, "a", "train", run_id="a")["score"] == .2
    assert bc.retained_checkpoint(tmp_path, "a", "train", run_id="b")["score"] == .1
    newer = bc.publish(resumed, legacy, ma, score=.15, step=20, epoch=2, seg=None, run_id="a", write=writer)
    Path(pa).unlink()
    assert Path(pb).exists() and Path(newer).exists()


def test_partial_window_can_publish_at_update_without_double_recording():
    t = RollingBest("train", window=2, cooldown=1)
    assert t.training(.4, 1, ready=False) is None
    assert t.training(.2, 2, ready=False) is None
    assert math.isclose(t.training_candidate(2), .3)
    t.saved(t.training_candidate(2), 2, 1)
    assert t.training(.1, 3, ready=False) is None
    assert math.isclose(t.training_candidate(3), .15)
    assert list(t.values) == [.2, .1]
    assert t.training(float("nan"), 4, ready=False) is None
    assert t.training_candidate(4) is None


def test_cooldown_clock_survives_rebased_batch_steps(tmp_path):
    from pathlib import Path
    from fizgig.training.best_checkpoint import publish, previous_checkpoint, retained_checkpoint
    base = str(tmp_path / "t-best-val.safetensors")
    meta = str(tmp_path / ".t-best-val.json")
    t = RollingBest("validation", cooldown=5)
    writer = lambda path: Path(path).write_bytes(b"model")
    old = publish(t, base, meta, score=1., step=100, epoch=1, seg=0, run_id="r", write=writer)
    resumed = RollingBest("validation", cooldown=5)
    resumed.clock_offset = 100 - 25  # the same completed history, now displayed as step 25
    assert resumed.restore(meta, checkpoint_exists=True, run_id="r")
    assert resumed.validation(.5, 29, seg=0) is None
    assert resumed.validation(.5, 30, seg=0) == .5
    new = publish(resumed, base, meta, score=.5, step=30, epoch=2, seg=0, run_id="r", write=writer)
    assert new != old and new.endswith("-step0000105.safetensors")
    assert previous_checkpoint(base, meta, "validation", run_id="r") == new
    # A second rebase carries the clock rather than reusing the current display step.
    again = RollingBest("validation", cooldown=5)
    again.clock_offset = resumed.clock(30) - 12
    assert again.restore(meta, checkpoint_exists=True, run_id="r")
    assert again.validation(.25, 16, seg=0) is None
    assert again.validation(.25, 17, seg=0) == .25
