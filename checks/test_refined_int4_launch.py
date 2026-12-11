"""Exercise the ordinary web form and launch command, not a research monkeypatch."""
import os

import pytest

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.krea2 import refined_int4_archive as archive


@pytest.fixture
def setup(tmp_path, monkeypatch):
    desc = get("krea2")
    packed = tmp_path / "locked archive.safetensors"
    packed.write_bytes(b"fixture")
    monkeypatch.setattr(archive, "ARCHIVE_BYTES", packed.stat().st_size)
    raw = tmp_path / "raw.safetensors"
    raw.write_bytes(b"raw")
    values = {**form.DEFAULTS, "FAMILY_PRECISION": "Refined INT4",
              "BLOCKS_SWAP": "26", "KREA2_TRAINING_METHOD": "Global replay",
              "KREA2_SELECTIVE_BLOCK_CHECK": False, "BATCH_SIZE": "1",
              "OPTIMIZER_TYPE": "muon_me", "OPTIMIZER_ARGS": "",
              "NETWORK_DIM": "32", "NETWORK_ALPHA": "32", "NETWORK_TYPE": "LoRA (standard)",
              "LEARNING_RATE": ".00045", "MAX_TRAIN_EPOCHS": "1",
              "SAVE_EVERY_N_EPOCHS": "1", "SEED": "42",
              "DATASET_MEGAPIXELS": "1.0", "DATASET_CONFIG": str(tmp_path/"dataset.toml"),
              "LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "qualification",
              "SAMPLE_ENABLED": False}
    def inputs(**changes):
        return form.inputs(desc, {**values, **changes},
                           models={"krea2_raw_dit": str(raw), "krea2_refined_int4": str(packed)},
                           python="python", repo_dir=str(tmp_path), image_folder=str(tmp_path),
                           cache_root=str(tmp_path), samples_dir=str(tmp_path),
                           vram_reclaim={"auto_reclaim_vram": "0"})
    return desc, packed, inputs


def test_refined_manual_form_command_and_native_auto(setup):
    desc, packed, inputs = setup
    row = next(r for s in form.form(desc)["sections"] for r in s["rows"]
               if r.get("key") == "FAMILY_PRECISION")
    assert "Refined INT4" in row["choices"]
    assert "krea2_refined_int4" in form.model_keys(desc)
    mf = next(f for f in desc.model_files if f.pref_key == "krea2_refined_int4")
    from fizgig.krea2.refined_int4_archive import ARCHIVE_REPO, ARCHIVE_FILENAME
    assert not mf.required and not mf.bulk_fetch and not mf.gated
    assert (mf.repo, mf.path) == (ARCHIVE_REPO, ARCHIVE_FILENAME)
    assert "refined_int4" not in desc.auto_precisions
    st = inputs()
    assert launch.precision_problems(desc, st) == []
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--precision")+1] == "refined_int4"
    assert cmd[cmd.index("--refined_int4_archive")+1] == os.path.abspath(packed)
    assert cmd[cmd.index("--blocks_to_swap")+1] == "26"
    assert "--no-auto_reclaim_vram" in cmd and "training_method=global_replay" in cmd
    auto = launch.train_command(desc, inputs(FAMILY_PRECISION=launch.PRECISION_LABELS["auto"]),
                                launch.LaunchPlan())
    assert auto[auto.index("--precision")+1] == "auto"
    assert auto[auto.index("--refined_int4_archive")+1] == os.path.abspath(packed)
    packed.unlink()
    no_archive = launch.train_command(desc, inputs(FAMILY_PRECISION=launch.PRECISION_LABELS["auto"]),
                                     launch.LaunchPlan())
    assert "--refined_int4_archive" not in no_archive


@pytest.mark.parametrize("changes", [
    {"BLOCKS_SWAP": "27"},
    {"OPTIMIZER_TYPE": "unknown.CustomOptimizer"},
    {"NETWORK_DIM": "0", "NETWORK_ALPHA": "32"},
    {"DATASET_MEGAPIXELS": "0"},
])
def test_refined_incompatible_form_is_rejected(setup, changes):
    desc, packed, inputs = setup
    assert launch.precision_problems(desc, inputs(**changes))


def test_refined_missing_archive_is_rejected(setup):
    desc, packed, inputs = setup
    packed.unlink()
    assert any("missing" in p.lower() for p in launch.precision_problems(desc, inputs()))


def test_first_use_refined_pin_and_launch_without_archive(setup):
    from fizgig.krea2.refined_int4_archive import PIN_KEY, pin_launch, pinned_models
    desc, packed, inputs = setup
    packed.unlink()
    st = inputs(refined_on_demand=True)
    assert not launch.precision_problems(desc, st)
    pinned = pin_launch(st, st["models"], allow_download=True)
    assert pinned[PIN_KEY]["allow_download"] is True
    assert pinned_models(desc.key, pinned)["krea2_refined_int4"] == ""
    auto = {**st, "FAMILY_PRECISION": launch.PRECISION_LABELS["auto"]}
    old = pin_launch(auto, auto["models"])
    assert not old[PIN_KEY].get("allow_download")
    assert pin_launch(old, pinned_models(desc.key, old), allow_download=True)[PIN_KEY] == old[PIN_KEY]
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert "--refined_int4_on_demand" in cmd
    assert "--refined_int4_on_demand" not in launch.train_command(desc, inputs(), launch.LaunchPlan())


def test_explicit_refined_on_unsupported_family():
    from types import SimpleNamespace
    desc = SimpleNamespace(precisions=("bf16","int8"), precision_labels={}, display_name="Other")
    with pytest.raises(ValueError, match="does not support"):
        launch.precision_key(desc, "Refined INT4")
    assert launch.precision_key(desc, "") == "auto"
    assert launch.precision_problems(desc, {"FAMILY_PRECISION": "Refined INT4"})

@pytest.mark.parametrize("continuing", [False, True])
def test_real_queue_edit_handler_preserves_pin(tmp_path, monkeypatch, continuing):
    from types import SimpleNamespace
    from fizgig.web import server
    from fizgig.krea2.refined_int4_archive import PIN_KEY, pin_launch, pinned_models

    original = {"krea2_raw_dit": str(tmp_path/"original-raw"),
                "krea2_refined_int4": str(tmp_path/"original-packed")}
    prefs = {"krea2_raw_dit": str(tmp_path/"different-raw"),
             "krea2_refined_int4": str(tmp_path/"different-packed")}
    vals = pin_launch({"FAMILY_PRECISION": "Refined INT4", "BLOCKS_SWAP": "26",
                       "MAX_TRAIN_EPOCHS": "2"}, original)
    rec = {"family": "krea2", "lora": "q4", "output_dir": str(tmp_path), "values": dict(vals)}
    if continuing:
        vals["__continue"] = "run"
    item = {"id": "job", "family": "krea2", "lora": "q4",
            "output_dir": str(tmp_path), "image_folder": str(tmp_path), "values": vals}
    monkeypatch.setattr(server.webqueue, "get", lambda _: item)
    monkeypatch.setattr(server.webqueue, "clashes", lambda *a, **kw: None)
    monkeypatch.setattr(server.webqueue, "status", lambda: {"items": [item]})
    monkeypatch.setattr(server, "name_taken", lambda *a: "")
    monkeypatch.setattr(server, "_run", dict(server._run, proc=None, state="idle"))
    monkeypatch.setattr(server.history, "get", lambda _: rec)
    monkeypatch.setattr(server, "_continue_point", lambda _: {"key": "MAX_TRAIN_EPOCHS", "done": 1, "kind": "state"})

    def plan(fam, values, folder):
        models = {**prefs, **pinned_models(fam, values)}
        assert models == original
        return get("krea2"), {"models": models, "LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "q4"}, SimpleNamespace(problems=[])
    monkeypatch.setattr(server, "_plan", plan)
    def update(id, fam, values, folder, lora, out):
        item["values"] = values
        return True
    monkeypatch.setattr(server.webqueue, "update", update)

    handler = object.__new__(server.Handler)
    handler._host_ok = lambda: True
    handler._api_ok = lambda *a, **kw: True
    handler.headers = {"X-Fizgig-Token": server.TOKEN}
    handler.json = lambda data, code=200, **kw: (data, code)
    handler.path = "/api/queue/item?id=job"
    data, status = handler._get()
    assert status == 200 and PIN_KEY not in data["values"]
    changed = {**data["values"], "MAX_TRAIN_EPOCHS": "4"}
    handler.path = "/api/queue/update"
    handler._body = lambda: {"id": "job", "family": "krea2", "values": changed,
                             "image_folder": str(tmp_path)}
    data, status = handler._post()
    assert status == 200 and data["ok"], data
    assert pinned_models("krea2", item["values"]) == original
    assert item["values"]["MAX_TRAIN_EPOCHS"] == "4"
    if continuing:
        assert item["values"]["__continue"] == "run"



def test_real_pause_resume_handler_preserves_locked_pin(tmp_path, monkeypatch):
    from fizgig.web import server
    from fizgig.web import helpers
    from fizgig.krea2.refined_int4_archive import PIN_KEY, pin_launch, pinned_models

    models = {"krea2_raw_dit": str(tmp_path/"original-raw"),
              "krea2_refined_int4": str(tmp_path/"original-packed")}
    values = pin_launch({"FAMILY_PRECISION": "Refined INT4", "BLOCKS_SWAP": "26",
                         "LORA_NAME": "q4", "LORA_OUTPUT_DIR": str(tmp_path),
                         "MAX_TRAIN_EPOCHS": "2"}, models)
    state_dir = tmp_path/"q4-000001-state"
    state_dir.mkdir()
    monkeypatch.setattr(server, "_run", dict(server._run, state="paused", proc=None,
                        family="krea2", values=values, image_folder=str(tmp_path),
                        resume=str(state_dir), resume_mode="state"))
    monkeypatch.setattr(helpers, "move_busy", lambda: "")
    monkeypatch.setattr(server, "_resumed", lambda result: result)

    def start(family, received, folder, resume="", **kw):
        assert family == "krea2" and folder == str(tmp_path)
        assert resume == str(state_dir)
        assert pinned_models(family, received) == models
        assert received[PIN_KEY] == values[PIN_KEY]
        assert received["FAMILY_PRECISION"] == "Refined INT4"
        return {"ok": True}
    monkeypatch.setattr(server, "_start", start)
    handler = object.__new__(server.Handler)
    handler._host_ok = lambda: True
    handler._api_ok = lambda *a, **kw: True
    handler.headers = {"X-Fizgig-Token": server.TOKEN}
    handler.json = lambda data, code=200, **kw: (data, code)
    handler.path = "/api/resume"
    # The Resume form may update samples and permitted sizes, not the base.
    handler._body = lambda: {"FAMILY_PRECISION": "Auto", PIN_KEY: {},
                             "samples": {}}
    data, status = handler._post()
    assert status == 200 and data["ok"], data


def test_auto_web_preview_matches_launcher_recipe(setup):
    from fizgig.web.batch_plan import run_for
    desc, packed, inputs = setup
    st = inputs(FAMILY_PRECISION=launch.PRECISION_LABELS["auto"],
                BLOCKS_SWAP="Auto (detect from GPU)")
    values = {**st, "STAGE_MP": "Off"}
    run = run_for(desc, values, st["models"])
    assert run["global_replay"] and run["refined_auto"]
    assert run["refined_archive"] == str(packed)
    assert run_for(desc, {**values, "vram_reclaim": {"auto_reclaim_vram": "1"}},
                       st["models"])["refined_auto"]


@pytest.mark.parametrize("rank,alpha,mp", [(64,64,1.0),(32,16,1.5),(128,64,2.0)])
def test_refined_workload_launch_not_fixed_to_research_rank(setup, rank, alpha, mp):
    desc, packed, inputs = setup
    st = inputs(NETWORK_DIM=str(rank), NETWORK_ALPHA=str(alpha), DATASET_MEGAPIXELS=str(mp))
    assert launch.precision_problems(desc, st) == []
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--network_dim")+1] == str(rank)
    assert float(cmd[cmd.index("--network_alpha")+1]) == alpha


def test_explicit_refined_auto_swap_form_passes_unresolved_to_trainer(setup):
    desc, packed, inputs = setup
    st = inputs(BLOCKS_SWAP="Auto (detect from GPU)")
    assert launch.precision_problems(desc, st) == []
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--precision")+1] == "refined_int4"
    assert cmd[cmd.index("--blocks_to_swap")+1] == "-1"
    assert cmd[cmd.index("--refined_int4_archive")+1] == os.path.abspath(packed)
    assert not launch.precision_problems(desc, inputs(BLOCKS_SWAP="Auto (detect from GPU)",
                                                KREA2_TRAINING_METHOD="Standard"))


def test_refined_swap_choices_cover_every_supported_integer(setup):
    desc, packed, inputs = setup
    row = next(r for s in form.form(desc)["sections"] for r in s["rows"] if r.get("key")=="BLOCKS_SWAP")
    assert "Auto (detect from GPU)" in row["choices"]
    assert all(str(n) in row["choices"] for n in range(27))
    for n in range(27):
        st = inputs(BLOCKS_SWAP=str(n))
        assert not launch.precision_problems(desc,st)


@pytest.mark.parametrize("value", ["-1", "27", "15.5", "15abc", "foo"])
def test_invalid_custom_swap_rejected_for_all_krea2_precisions(setup,value):
    desc, packed, inputs = setup
    for precision in ("Refined INT4", launch.PRECISION_LABELS["auto"], launch.PRECISION_LABELS["int8"]):
        assert launch.precision_problems(desc, inputs(FAMILY_PRECISION=precision,BLOCKS_SWAP=value))


@pytest.mark.parametrize("swap", ["0","22","26","Auto (detect from GPU)"])
def test_standard_refined_form_and_auto_recipe(setup, swap):
    from fizgig.web.batch_plan import run_for, refined_preview_issue
    desc, packed, inputs = setup
    st = inputs(KREA2_TRAINING_METHOD="Standard", BLOCKS_SWAP=swap)
    assert not launch.precision_problems(desc, st)
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--precision")+1] == "refined_int4"
    assert "training_method=global_replay" not in cmd
    run = run_for(desc, st, st["models"])
    assert not run["global_replay"] and run["refined_auto"]
    assert refined_preview_issue(desc, st, ("refined_int4", launch.swap_blocks(swap),1.,1), run) is None

def test_refined_specific_eligibility_messages(setup):
    desc, packed, inputs = setup
    errors = launch.precision_problems(desc, inputs(OPTIMIZER_TYPE="unknown.CustomOptimizer"))
    assert any("no supported LoRA memory model" in e for e in errors)
    assert all("requires Global" not in e for e in errors)


@pytest.mark.parametrize("method", ["Standard","Global replay"])
@pytest.mark.parametrize("precision", ["Refined INT4",launch.PRECISION_LABELS["auto"]])
def test_refined_reclaim_enabled_launch(setup, method, precision):
    from fizgig.web.batch_plan import run_for
    desc, packed, inputs = setup
    st = inputs(KREA2_TRAINING_METHOD=method, FAMILY_PRECISION=precision,
                BLOCKS_SWAP="Auto (detect from GPU)")
    st["vram_reclaim"] = {"auto_reclaim_vram":"1"}
    assert not launch.precision_problems(desc,st)
    assert run_for(desc,st,st["models"])["refined_auto"]
    cmd = launch.train_command(desc,st,launch.LaunchPlan())
    assert "--no-auto_reclaim_vram" not in cmd
    assert "--refined_int4_archive" in cmd


def test_refined_all_catalog_optimizer_launches(setup):
    from fizgig.training.optimizers import _CATALOG
    desc,packed,inputs=setup
    for opt in _CATALOG:
        for selective in (False,True):
            st=inputs(OPTIMIZER_TYPE=opt,KREA2_SELECTIVE_BLOCK_CHECK=selective)
            assert not launch.precision_problems(desc,st), (opt,selective)


@pytest.mark.parametrize("precision", ["Refined INT4", launch.PRECISION_LABELS["auto"]])
def test_fresh_web_start_and_preview_ignore_stale_history_pin(tmp_path, monkeypatch, precision):
    """Start again / live settings may retain an old pin in a cached browser."""
    from types import SimpleNamespace
    from fizgig.web import server, helpers

    old_models = {"krea2_raw_dit": str(tmp_path / "old-raw"),
                  "krea2_refined_int4": str(tmp_path / "old-packed")}
    new_models = {"krea2_raw_dit": str(tmp_path / "new-raw"),
                  "krea2_refined_int4": str(tmp_path / "new-packed")}
    original = archive.pin_launch({"FAMILY_PRECISION": "Refined INT4",
                                   "BLOCKS_SWAP": "26"}, old_models)
    edited = {**original, "FAMILY_PRECISION": precision, "BLOCKS_SWAP": "9",
              "LORA_NAME": "fresh"}
    assert archive.PIN_KEY in edited
    with pytest.raises(ValueError, match="differs from the pinned base"):
        archive.pinned_models("krea2", edited)

    seen = []
    def plan(family, vals, folder):
        assert family == "krea2"
        assert archive.PIN_KEY not in vals
        assert vals["BLOCKS_SWAP"] == "9"
        assert vals["FAMILY_PRECISION"] == precision
        seen.append("plan")
        return get("krea2"), {}, SimpleNamespace(problems=[], stages=[], dataset_toml="")
    def start(family, vals, folder):
        assert archive.PIN_KEY not in vals
        pinned = archive.pin_launch(vals, new_models)
        assert pinned[archive.PIN_KEY]["swap"] == 9
        assert archive.pinned_models(family, pinned)["krea2_raw_dit"] == new_models["krea2_raw_dit"]
        seen.append("start")
        return {"ok": True}
    monkeypatch.setattr(server, "_plan", plan)
    monkeypatch.setattr(server, "_start", start)
    monkeypatch.setattr(server, "name_taken", lambda *a: "")
    monkeypatch.setattr(launch, "start_checks", lambda *a: [])
    monkeypatch.setattr(launch, "stale_likeness_picks", lambda *a: "")
    monkeypatch.setattr(helpers, "move_busy", lambda: "")
    handler = object.__new__(server.Handler)
    handler._host_ok = lambda: True
    handler._api_ok = lambda *a, **kw: True
    handler.headers = {"X-Fizgig-Token": server.TOKEN}
    handler.json = lambda data, code=200, **kw: (data, code)
    handler._body = lambda: {"family": "krea2", "values": edited,
                             "image_folder": str(tmp_path), "anyway": True}
    handler.path = "/api/plan"
    data, status = handler._post()
    assert status == 200 and not data["problems"], data
    handler.path = "/api/start"
    data, status = handler._post()
    assert status == 200 and data["ok"], data
    assert seen == ["plan", "plan", "start"]
    assert original[archive.PIN_KEY]["swap"] == 26
    assert edited[archive.PIN_KEY] == original[archive.PIN_KEY]


def test_history_form_drops_pin_without_mutating_saved_run(tmp_path):
    from fizgig.web import server
    models = {"krea2_raw_dit": str(tmp_path / "raw"),
              "krea2_refined_int4": str(tmp_path / "packed")}
    saved = archive.pin_launch({"FAMILY_PRECISION": "Refined INT4",
                                "BLOCKS_SWAP": "26", "__preset": "custom"}, models)
    result = server._run_form({"family": "krea2", "values": saved})
    assert result["values"] == {k: v for k, v in saved.items() if k != archive.PIN_KEY}
    assert archive.pinned_models("krea2", saved) == models
    assert archive.PIN_KEY not in server._draft_values(saved)


@pytest.mark.parametrize("batch", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("method", ["Standard", "Global replay"])
def test_refined_fixed_batch_launch(setup, batch, method):
    from fizgig.web.batch_plan import run_for, refined_preview_issue
    desc, packed, inputs = setup
    st = inputs(BATCH_SIZE=str(batch), KREA2_TRAINING_METHOD=method)
    assert launch.batch_size(desc, st) == batch
    assert not launch.precision_problems(desc, st)
    run = run_for(desc, st, st["models"])
    assert refined_preview_issue(desc, st, ("refined_int4", 26, 1., batch), run) is None
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--precision")+1] == "refined_int4"
