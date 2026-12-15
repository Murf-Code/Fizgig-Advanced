import json
from pathlib import Path
import sys

from PIL import Image
import pytest

from fizgig.families import form, launch
from fizgig.families.krea2 import KREA2
from fizgig.krea2 import detail_crops as crops, resolution_staging as staging
from fizgig.training import step_log

BASE = dict(DATASET_MEGAPIXELS="1", MAX_TRAIN_EPOCHS="10", RESOLUTION_STAGING=True)


def test_normal_form():
    rows = {r["key"]: r for s in form.form(KREA2)["sections"] if s["id"] == "params" for r in s["rows"]}
    assert rows["RARE_TARGETING"]["default"] is False
    assert "DETAIL_PERCENT" not in rows
    assert not rows["DETAIL_CROPPING"]["default"]
    assert not rows["CONCEPT_LOSS"]["default"]
    assert not rows["RESOLUTION_STAGING"]["default"]
    default = form.state(KREA2, form.DEFAULTS)["hidden"]
    assert "RARE_TARGETING" not in default and "STAGE2_MP" in default
    assert "RARE_CROP_LEVEL" in default
    assert "CONCEPT_LOSS" in default
    on = form.state(KREA2, {**form.DEFAULTS, **BASE, "DETAIL_CROPPING": True})
    assert "RARE_TARGETING" not in on["hidden"]
    assert "CONCEPT_LOSS" not in on["hidden"]
    assert "STAGE3_MP" in on["hidden"]
    assert "16 epochs" in on["notes"]["RESOLUTION_STAGES"]


def test_ratios_and_overrides():
    stages = staging.schedule(dict(BASE, RESOLUTION_STAGES="3", DATASET_MEGAPIXELS="1.5"))
    assert [(s["mp"], s["epochs"]) for s in stages] == [(1.5, 10), (.75, 3), (.375, 3)]
    assert [staging.at_epoch(stages, i)[0] for i in (9, 10, 12, 13, 15)] == [0, 1, 1, 2, 2]
    assert staging.schedule(dict(BASE, STAGE2_EPOCHS="4", STAGE2_MP=".6"))[1]["mp"] == .6
    with pytest.raises(ValueError):
        staging.schedule(dict(BASE, STAGE2_MP="nan"))


def build(tmp_path, **values):
    on_demand = values.pop("_resolution_on_demand", False)
    folder = tmp_path / "photos"
    folder.mkdir()
    Image.new("RGB", (640, 640), "white").save(folder / "wolf.png")
    (folder / "wolf.txt").write_text("wolf, white fur")
    opts = form.inputs(KREA2, dict(BASE, **values), models={}, python=sys.executable, repo_dir=str(tmp_path),
                       image_folder=str(folder), cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path))
    opts["DATASET_CONFIG"] = str(tmp_path / "train.toml")
    opts["_resolution_on_demand"] = on_demand
    plan = launch.LaunchPlan()
    args = ["--max_train_epochs", "10", "--dataset_config", opts["DATASET_CONFIG"]]
    staging.plan_views(KREA2, opts, plan, args)
    for file, body in plan.files:
        Path(file).write_text(body)
    path = Path(args[-1])
    return args, plan, path, json.loads(path.read_text())


def test_crop_only(tmp_path):
    args, plan, path, cfg = build(tmp_path, RESOLUTION_STAGING=False, DETAIL_CROPPING=True,
                                  RARE_TARGETING=False, VERIFY_CROPS=False)
    assert args[1] == "10" and list(cfg["views"]) == ["crop-1"]
    assert plan.stages[0].name == "Prepare detail crops"
    crops.prepare(path)
    out = Path(cfg["sources"][0]["target"])
    entries = json.loads(path.with_suffix(".audit.json").read_text())[0]["exposures"]
    assert len(entries) == 1 and entries[0]["kind"] == "detail"
    key = entries[0]["key"]
    assert Image.open(out / (key + ".png")).size == (453, 453)
    assert (out / (key + ".txt")).read_text() == "wolf, white fur"
    assert not out.is_relative_to(tmp_path / "photos")
    assert not (tmp_path / "photos" / "fizgig_training_crops").exists()
    report = json.loads((tmp_path / "photos" / "fizgig_crop_audit.json").read_text())
    assert report["records"] == json.loads(path.with_suffix(".audit.json").read_text())
    assert report["views"][0]["crop_folder"] == str(out)
    assert json.loads((out / "crop-index.json").read_text())[0]["kind"] == "detail"
    assert launch.subfolders(str(tmp_path / "photos")) == []
    assert Image.open(tmp_path / "photos/wolf.png").size == (640, 640)
    assert staging.select_view(cfg, cfg["stages"][0], 0, 0, 42) is None


def test_concept_toggle_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(crops.taggers, "research_tagger", lambda: ("test", None, None))
    _, _, _, cfg = build(tmp_path, DETAIL_CROPPING=True, CONCEPT_LOSS=True)
    assert cfg["concept_loss"] is True


def test_three_stages(tmp_path):
    args, plan, path, cfg = build(tmp_path, RESOLUTION_STAGES="3", STAGE2_OPTIMIZER="Muon-ME",
                                  OPTIMIZER_TYPE="polaris_me", STAGE_REINFORCE="100")
    assert args[1] == "16" and list(cfg["views"]) == ["whole-0.5", "whole-0.25"]
    assert len(plan.stages) == 4
    assert staging.select_view(cfg, cfg["stages"][1], 10, 0, 42) is None
    cfg.update(reinforce=0)
    assert staging.select_view(cfg, cfg["stages"][2], 13, 0, 42) == "whole-0.25"


def test_rare_target_and_verification():
    class Tagger:
        categories = {"wolf": crops.wd.GENERAL, "scarf": crops.wd.GENERAL}

        def scores(self, image):
            return {"wolf": 1, "scarf": 1 if image.getpixel((0, 0))[0] else 0}

    image = Image.new("RGB", (100, 100))
    image.putpixel((0, 0), (255, 0, 0))
    args = image, None, .25, "wolf, scarf", dict(wolf=8, scarf=1), 8, Tagger(), .4
    assert crops.choose(*args, True, True)["box"] == (0, 0, 50, 50)
    assert "scarf" not in crops.choose(*args, False, True)["caption"]
    assert "scarf" in crops.choose(*args, False, False)["caption"]


def test_graph_resume(tmp_path):
    log = step_log.StepLog(str(tmp_path), "run")
    log.add_stage(1, "Stage 1", "polaris_me")
    log.add(1, 1, .2)
    log.flush()
    log = step_log.StepLog(str(tmp_path), "run", start_step=1)
    log.add_stage(2, "Stage 2", "muon_me")
    log.add(2, 2, .1)
    log.flush()
    data = step_log.read(log.path)
    assert data["steps"] == 2
    assert data["stages"] == [[1, "Stage 1", "polaris_me"], [2, "Stage 2", "muon_me"]]


def test_alternate_cache_roundtrip(tmp_path):
    import argparse
    import torch
    from safetensors.torch import save_file
    from fizgig.dataset import config
    _, _, path, cfg = build(tmp_path, DETAIL_CROPPING=True, VERIFY_CROPS=False, RARE_TARGETING=False)
    crops.prepare(path)
    for view, toml in cfg["views"].items():
        raw = config.load_user_config(toml)
        directory = Path(raw["datasets"][0]["cache_directory"])
        directory.mkdir(parents=True)
        key = next(Path(raw["datasets"][0]["image_directory"]).glob("*.png")).stem if view.startswith("crop-") else "wolf"
        pic = Image.open(Path(raw["datasets"][0]["image_directory"]) / (key + ".png"))
        w, h = pic.size
        side = min(raw["general"]["resolution"][0], round(w/16)*16)//8
        save_file({f"latent_{side}x{side}": torch.zeros(16, side, side)},
                  str(directory / f"{key}_{w:04}x{h:04}_krea2drv.safetensors"), metadata={"vae_encoder":"sha256:test"})
        save_file({"cond__hidden_states":torch.zeros(1, 12, 2560), "cond__attention_mask":torch.ones(1, dtype=torch.bool)},
                  str(directory / f"{key}_krea2drv_te.safetensors"), metadata={"text_encoder":"sha256:test"})
        bp = config.BlueprintGenerator(config.ConfigSanitizer()).generate(raw, argparse.Namespace(), architecture="krea2drv")
        group = config.generate_dataset_group_by_blueprint(bp.dataset_group, training=True)
        manager, idx = staging.index_view(group)[key]
        batch = manager[idx]
        assert batch["item_keys"] == [key]
        assert batch["latents"].shape[-1] == side


def test_resume_extension():
    assert staging.total_epochs(BASE) == 16
    initial = dict(stages=staging.schedule(BASE))
    extended = dict(stages=staging.schedule(dict(BASE, STAGE2_EPOCHS="9")))
    assert staging.compatible(initial, extended)
    assert not staging.compatible(extended, initial)
    assert not staging.compatible(initial, dict(stages=staging.schedule(dict(BASE, MAX_TRAIN_EPOCHS="15"))))


@pytest.mark.parametrize("deferred,ema_change,rank_change,batch_change,optimizer_switch", [
    (False, False, False, False, None), (True, False, False, False, None),
    (True, True, False, False, None), (True, True, True, False, None),
    (True, False, False, True, None), (True, False, False, False, "puresoap"),
    (True, False, False, False, "adamw_me"), (True, False, False, False, "lora_tsd"),
    (True, True, True, False, "puresoap"), (True, True, True, True, "puresoap"),
    (True, True, False, True, "puresoap"),
    (True, "off", False, False, "puresoap"), (True, "decay", False, False, "puresoap"),
    (True, "off", False, False, "polaris_me")])
def test_cpu_training_handoff(tmp_path, monkeypatch, deferred, ema_change, rank_change, batch_change, optimizer_switch):
    import dataclasses
    import torch
    from safetensors.torch import load_file, save_file
    from test_save_stop import _CpuTorch, TinyDriver
    from fizgig.families import cache, train, registry

    desc = dataclasses.replace(registry.FAMILIES["zimage"], driver=f"{TinyDriver.__module__}:TinyDriver", batch_training=True)
    monkeypatch.setitem(registry.FAMILIES, "zimage", desc)
    monkeypatch.setattr(train, "torch", _CpuTorch("torch"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 0)
    image = tmp_path / "photos"
    image.mkdir()
    Image.new("RGB", (128, 128), "blue").save(image / "wolf.png")
    (image / "wolf.txt").write_text("blue wolf")
    if batch_change:
        Image.new("RGB", (128, 128), "red").save(image / "fox.png")
        (image / "fox.txt").write_text("red fox")
    for side in (128, 64):
        folder = tmp_path / str(side)
        toml = tmp_path / f"{side}.toml"
        toml.write_text(f'[general]\nresolution = [{side}, {side}]\nbatch_size = {2 if batch_change and side == 64 else 1}\ncaption_extension = ".txt"\n'
                        f'[[datasets]]\nimage_directory = "{image.as_posix()}"\ncache_directory = "{folder.as_posix()}"\n')
        for kind in ("latents", "text"):
            monkeypatch.setattr(sys, "argv", ["cache", "--family", "zimage", "--stage", kind, "--dataset_config",
                                              str(toml), "--model", "x", "--device", "cpu"])
            cache.main()
        for file in folder.glob("*.safetensors"):
            save_file(load_file(file), file, metadata={"vae_encoder":"sha256:test", "text_encoder":"sha256:test"})
    monkeypatch.setitem(registry.FAMILIES, "krea2", dataclasses.replace(desc, key="krea2"))
    path = tmp_path / "views.json"
    stages = staging.schedule(dict(BASE, MAX_TRAIN_EPOCHS=1, STAGE2_EPOCHS=2, STAGE2_OPTIMIZER="Muon-ME"))
    ema_target = 0. if ema_change == "off" or not ema_change else .99 if ema_change == "decay" else .98
    if ema_change:
        stages[1]["ema"] = [str(ema_target) if ema_target else "Off", False]
    if rank_change:
        stages[1]["rank"] = [2, 2.0]
    if batch_change:
        stages[1]["batch"] = 2
    cfg = dict(stages=stages, views={"whole-0.25":str(toml)}, percent=0, reinforce=0)
    ema_source = (rank_change and optimizer_switch == "puresoap") or isinstance(ema_change, str)
    if deferred:
        cfg.update(on_demand=True, initial_ema=["0.98" if ema_source else "Off", False], initial_rank=[4, 4.0], initial_batch=1, active_batch=1, views={})
    if optimizer_switch:
        from fizgig.training.vesper import COMPACT_ARGS
        cfg["initial_optimizer"] = ["polaris_me", .02, "", True, 1.0]
        cfg["stages"][1].update(optimizer=optimizer_switch,
                                lr=.005 if optimizer_switch == "lora_tsd" else .02 if optimizer_switch == "polaris_me" else .00025,
                                args={"puresoap": "max_precond_dim=32", "adamw_me": "", "lora_tsd": COMPACT_ARGS, "polaris_me": ""}[optimizer_switch])
    path.write_text(json.dumps(cfg))
    out = str(tmp_path / "out")
    kwargs = dict(network_dim=4, network_alpha=4, optimizer_type="polaris_me", learning_rate=.02,
                  max_train_epochs=3, compile_blocks="off", lr_scheduler="constant",
                  resolution_plan=str(path), save_state=deferred, keep_last_n_states=1, seed=7, adaptive_lr=bool(optimizer_switch))
    if optimizer_switch == "adamw_me":
        kwargs.update(precision="bf16", blocks_to_swap=0)
    if deferred:
        with pytest.raises(SystemExit) as exited:
            train.train_family("krea2", "x", str(tmp_path / "128.toml"), out, "test",
                               ema_decay=.98 if ema_source else 0., **kwargs)
        assert exited.value.code == 0
        checkpoint = Path(out) / "test-000001-state"
        header = json.loads((checkpoint / "training_state.json").read_text())
        assert header["epoch"] == 1 and not header.get("mid_epoch")
        assert step_log.read(step_log.loss_path(out, "test"))["steps"] == (2 if batch_change else 1)
        if rank_change:
            kwargs.update(network_dim=2, network_alpha=2)
        cfg["views"] = {"whole-0.25":str(toml)}
        if batch_change:
            cfg.update(primary_mp=.25, active_batch=2, views={})
        path.write_text(json.dumps(cfg))
        if ema_change == "off":
            original_load = train._load_state
            expected = torch.load(checkpoint / "ema.pt", map_location="cpu", weights_only=True)["shadow"]
            def check_load(*args, **kwargs):
                result = original_load(*args, **kwargs)
                if str(args[0]) == str(checkpoint):
                    assert kwargs["stage_promote_ema"]
                    assert result[2]["fresh_optimizer"]
                    assert not args[2].state
                    for param, shadow in zip(args[1].parameters(), expected):
                        torch.testing.assert_close(param.detach().cpu(), shadow)
                return result
            monkeypatch.setattr(train, "_load_state", check_load)
        elif ema_change == "decay":
            from fizgig.training.ema import EMAWeights
            original_ema_load = EMAWeights.load_state_dict
            restored_counts = []
            def check_ema_load(self, state):
                original_ema_load(self, state)
                restored_counts.append(self.n)
                assert self.decay == .99
            monkeypatch.setattr(EMAWeights, "load_state_dict", check_ema_load)
        train.train_family("krea2", "x", str(tmp_path / ("64.toml" if batch_change else "128.toml")), out, "test", **kwargs,
                           ema_decay=ema_target, resume_state_dir=str(checkpoint))
        second = Path(out) / "test-000002-state"
        assert checkpoint.is_dir()  # stage boundary survives rolling retention of one
        assert (second / "ema.pt").exists() == bool(ema_target)
        if ema_change == "decay":
            assert restored_counts and restored_counts[0] > 0
        if rank_change:
            assert (second / "stage_frozen.safetensors").exists()
            assert json.loads((second / "training_state.json").read_text())["stage_rank"] == [2, 2.0]
            first_factors = load_file(checkpoint / "lora.safetensors")
            frozen = load_file(second / "stage_frozen.safetensors")
            assert first_factors.keys() == frozen.keys()
            if ema_source:
                # The exported stage-1 sample uses EMA; the frozen prefix must
                # represent that same adapter after the simultaneous SOAP switch.
                first_factors = load_file(str(Path(out) / "test-000001.safetensors"))
            for k in first_factors:
                torch.testing.assert_close(first_factors[k].float(), frozen[k].float(),
                                           rtol=.005 if ema_source else 1e-5,
                                           atol=1e-5 if ema_source else 1e-8)
        if optimizer_switch:
            after = json.loads((second / "training_state.json").read_text())
            assert after["stage_active_optimizer"] == staging.optimizer_at(cfg["stages"], 1, cfg["initial_optimizer"])
            assert after["optimizer"] == {"puresoap": "SOAP", "adamw_me": "AdamW", "lora_tsd": "LoRATSD", "polaris_me": "Polora"}[optimizer_switch]
            assert "adaptive_lr_state" in after
            if optimizer_switch == "adamw_me":
                assert after["bounded_me_recipe"]["name"] == "adamw_me"
            if optimizer_switch == "lora_tsd":
                assert after["vesper_wip"] and (second / "vesper-wip.pt").exists()
        assert json.loads((second / "training_state.json").read_text())["stage_ema"] == (
            [str(ema_target), False] if ema_target else ["Off", False])
    else:
        train.train_family("krea2", "x", str(tmp_path / "128.toml"), out, "test", **kwargs)
        # Epoch-level recovery must exist even with normal state export disabled.
        for epoch in (1, 2):
            header = json.loads((Path(out) / f"test-{epoch:06d}-state" / "training_state.json").read_text())
            assert header["epoch"] == epoch and header["resolution_recipe"]["stages"] == stages
    log = step_log.read(step_log.loss_path(out, "test"))
    assert log["steps"] == (4 if batch_change else 3)
    assert [s[2] for s in log["stages"]] == ["polaris_me", optimizer_switch or "muon_me"]
    train.train_family("krea2", "x", str(tmp_path / ("64.toml" if batch_change else "128.toml")), out, "test", network_dim=2 if rank_change else 4, network_alpha=2 if rank_change else 4,
                       optimizer_type="polaris_me", learning_rate=.02, max_train_epochs=3, compile_blocks="off",
                       lr_scheduler="constant", resolution_plan=str(path), save_state=True, seed=7,
                       ema_decay=ema_target,
                       resume_state_dir=str(Path(out) / "test-000002-state"),
                       **({"precision": "bf16", "blocks_to_swap": 0} if optimizer_switch == "adamw_me" else {}))
    resumed = step_log.read(step_log.loss_path(out, "test"))
    assert resumed["points"] == log["points"]
    assert resumed["stages"] == log["stages"]

def test_three_stage_chain_rank_optimizer_ema_and_batch_roundtrip(tmp_path, monkeypatch):
    import dataclasses
    import torch
    from safetensors.torch import load_file, save_file
    from test_save_stop import _CpuTorch, TinyDriver
    from fizgig.families import cache, train, registry
    desc = dataclasses.replace(registry.FAMILIES["zimage"], driver=f"{TinyDriver.__module__}:TinyDriver",
                               batch_training=True)
    monkeypatch.setitem(registry.FAMILIES, "zimage", desc)
    monkeypatch.setattr(train, "torch", _CpuTorch("torch"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 0)
    image = tmp_path / "photos"
    image.mkdir()
    for name, color in (("wolf", "blue"), ("fox", "red")):
        Image.new("RGB", (128, 128), color).save(image / f"{name}.png")
        (image / f"{name}.txt").write_text(name)
    configs = []
    for side, batch in ((128, 1), (64, 2)):
        directory = tmp_path / str(side)
        config = tmp_path / f"{side}.toml"
        config.write_text(f'[general]\nresolution = [{side}, {side}]\nbatch_size = {batch}\ncaption_extension = ".txt"\n'
                          f'[[datasets]]\nimage_directory = "{image.as_posix()}"\ncache_directory = "{directory.as_posix()}"\n')
        configs.append(str(config))
        for kind in ("latents", "text"):
            monkeypatch.setattr(sys, "argv", ["cache", "--family", "zimage", "--stage", kind, "--dataset_config",
                                              str(config), "--model", "x", "--device", "cpu"])
            cache.main()
        for file in directory.glob("*.safetensors"):
            save_file(load_file(file), file, metadata={"vae_encoder":"sha256:test", "text_encoder":"sha256:test"})
    monkeypatch.setitem(registry.FAMILIES, "krea2", dataclasses.replace(desc, key="krea2"))
    stages = [
        dict(mp=1., epochs=1, optimizer="Inherit"),
        dict(mp=.25, epochs=1, optimizer="puresoap", lr=.00025, args="max_precond_dim=32",
             rank=[2,4.], batch=2, ema=["0.98",True], adaptive=False),
        dict(mp=1., epochs=2, optimizer="adamw", lr=.00025, args="", rank=[4,2.],
             batch=1, ema=["Off",False], adaptive=True)]
    cfg = dict(stages=stages, views={}, percent=0, reinforce=0, on_demand=True,
               initial_optimizer=["polaris_me",.02,"",True,1.], initial_ema=["0.98",False],
               initial_rank=[4,4.], initial_batch=1, active_batch=1)
    path = tmp_path / "views.json"
    out = tmp_path / "out"
    args = dict(resolution_plan=str(path), max_train_epochs=4, optimizer_type="polaris_me",
                learning_rate=.02, lr_scheduler="constant", compile_blocks="off", precision="bf16",
                blocks_to_swap=0, save_state=False, keep_last_n_states=1, seed=17)
    path.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as exit1:
        train.train_family("krea2", "x", configs[0], str(out), "chain",
                           network_dim=4, network_alpha=4, ema_decay=.98, **args)
    assert exit1.value.code == 0
    state1 = out / "chain-000001-state"
    cfg.update(primary_mp=.25, active_batch=2)
    path.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as exit2:
        train.train_family("krea2", "x", configs[1], str(out), "chain",
                           network_dim=2, network_alpha=4, ema_decay=.98, ema_device="cpu",
                           resume_state_dir=str(state1), **args)
    assert exit2.value.code == 0
    state2 = out / "chain-000002-state"
    cfg.pop("primary_mp")
    cfg.update(active_batch=1)
    path.write_text(json.dumps(cfg))
    train.train_family("krea2", "x", configs[0], str(out), "chain",
                       network_dim=4, network_alpha=2, ema_decay=0.,
                       resume_state_dir=str(state2), **args)
    state3 = out / "chain-000003-state"
    header = json.loads((state3 / "training_state.json").read_text())
    assert header["epoch"] == 3 and header["stage_rank"] == [4,2.]
    assert header["stage_ema"] == ["Off",False] and header["stage_active_optimizer"][0] == "adamw"
    assert state1.is_dir() and state2.is_dir()
    prefix = load_file(state3 / "stage_frozen.safetensors")
    assert all(float(value) == 6. for key,value in prefix.items() if value.ndim == 0)
    assert step_log.read(step_log.loss_path(str(out), "chain"))["steps"] == 7


def test_explicit_stage_snapshots_and_first_launch():
    def row(mp, epochs, optimizer="polaris_me", lr=".02", args=""):
        return dict(mp=mp, epochs=epochs, optimizer=optimizer, lr=lr, args=args)
    values = dict(BASE, DATASET_MEGAPIXELS=".25", MAX_TRAIN_EPOCHS="99",
                  OPTIMIZER_TYPE="muon_me", RESOLUTION_STAGE_PLAN=[
                      row(1, 10), row(.75, 2), row(.5, 3, "muon_me", ".00045"),
                      row(.25, 4, "muon_me", ".00045")])
    canonical = staging.first_stage_values(values)
    assert canonical["DATASET_MEGAPIXELS"] == "1.0"
    assert canonical["MAX_TRAIN_EPOCHS"] == "10"
    assert canonical["OPTIMIZER_TYPE"] == "polaris_me"
    assert values["DATASET_MEGAPIXELS"] == ".25"
    stages = staging.schedule(canonical)
    assert [(s["mp"], s["epochs"]) for s in stages] == [(1,10),(.75,2),(.5,3),(.25,4)]
    assert [s["optimizer"] for s in stages] == ["Inherit", "Inherit", "Muon-ME", "Inherit"]
    assert stages[2]["lr"] == .00045 and stages[2]["args"] == ""
    assert staging.at_epoch(stages, 18)[0] == 3
    assert staging.total_epochs(canonical) == 19
    with pytest.raises(ValueError):
        staging.schedule(dict(values, RESOLUTION_STAGE_PLAN=[row(1, 2), row(2, 1)]))
    general = staging.schedule(dict(values, RESOLUTION_STAGE_PLAN=[row(1, 2), row(.5, 1, "adamw")]))
    assert general[1]["optimizer"] == "adamw"
    with pytest.raises(ValueError):
        staging.schedule(dict(values, RESOLUTION_STAGE_PLAN=[]))


def test_legacy_switch_recipe_resume_is_semantic():
    legacy = dict(stages=[dict(mp=1, epochs=10, optimizer="Inherit"),
                          dict(mp=.25, epochs=6, optimizer="Muon-ME")])
    migrated = dict(stages=[legacy["stages"][0], dict(legacy["stages"][1], lr=.00045, args="")])
    assert staging.compatible(legacy, migrated)
    assert not staging.compatible(legacy, dict(stages=[legacy["stages"][0],
        dict(migrated["stages"][1], lr=.001)]))
    assert staging.compatible(legacy, dict(stages=[legacy["stages"][0],
        dict(migrated["stages"][1], epochs=9)]))


def test_detail_crop_rejects_same_stem_before_writing(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for ext in (".png", ".jpg"):
        Image.new("RGB", (32, 32), "white").save(source / ("wolf" + ext))
    (source / "wolf.txt").write_text("wolf")
    target = tmp_path / "crops"
    cfg = dict(sources=[dict(folder=str(source), target=str(target), mp=.5, ext=".txt")],
               stages=[dict(mp=1)], rare=False, verify=False)
    plan = tmp_path / "views.json"
    plan.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Ambiguous detail crop destination"):
        crops.prepare(plan)
    assert not target.exists()


def test_resolution_cache_key_collision_and_repeat():
    from types import SimpleNamespace as NS

    def manager(path):
        item = NS(item_key="wolf", latent_cache_path=path)
        return NS(bucket_batch_indices=[(0, 0), (0, 0)], buckets={0: [item]})

    first, second = manager("a"), manager("b")
    group = NS(datasets=[NS(batch_manager=first)])
    assert staging.index_view(group) == {"wolf": (first, 0)}
    group.datasets.append(NS(batch_manager=second))
    with pytest.raises(ValueError, match="Ambiguous resolution cache key"):
        staging.index_view(group)


def test_on_demand_only_prepares_active_grid(tmp_path):
    _, plan, _, cfg = build(tmp_path, RESOLUTION_STAGES="3", _resolution_on_demand=True)
    assert cfg["on_demand"] and cfg["views"] == {}
    assert not plan.stages
    assert len(cfg["stages"]) == 3


def test_on_demand_resume_prepares_new_grid_and_ema(tmp_path):
    checkpoint = tmp_path / "state"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({"epoch": 2}))
    rows = [dict(mp=1, epochs=2, optimizer="muon_me", lr=.00045, ema="Off"),
            dict(mp=.5, epochs=2, optimizer="muon_me", lr=.00045, ema="0.98 (recommended)"),
            dict(mp=.25, epochs=2, optimizer="muon_me", lr=.00045, ema="Off")]
    args, plan, _, cfg = build(tmp_path, RESOLUTION_STAGE_PLAN=rows, FAMILY_EMA="Off",
                               RESUME_TRAINING=str(checkpoint), _resolution_on_demand=True)
    assert cfg["on_demand"] and list(cfg["views"]) == ["whole-0.5"]
    assert cfg["initial_ema"] == ["Off", False]
    assert cfg["stages"][1]["ema"] == ["0.98", False]
    assert args[args.index("--ema_decay")+1] == "0.98"
    assert len(plan.stages) == 2


def test_native_batch_stage_plan(tmp_path):
    checkpoint = tmp_path / "state"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({"epoch": 2}))
    rows = [dict(mp=1, epochs=2, optimizer="muon_me", lr=.00045, batch=1),
            dict(mp=.5, epochs=2, optimizer="muon_me", lr=.00045, batch=2)]
    args, plan, _, cfg = build(tmp_path, RESOLUTION_STAGE_PLAN=rows, FAMILY_PRECISION=launch.PRECISION_LABELS["int8"],
                               VALIDATION_HOLDOUT=False, RESUME_TRAINING=str(checkpoint), _resolution_on_demand=True)
    assert cfg["active_batch"] == 2 and cfg["primary_mp"] == .5 and not cfg["views"]
    import toml
    assert toml.load(args[args.index("--dataset_config")+1])["general"]["batch_size"] == 2
    assert len(plan.stages) == 2


@pytest.mark.parametrize("mp", [1., .5])
def test_return_from_initial_batch_two_to_one(tmp_path, mp):
    checkpoint = tmp_path / "state"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({"epoch": 2}))
    rows = [dict(mp=1, epochs=2, optimizer="muon_me", lr=.00045, batch=2),
            dict(mp=mp, epochs=2, optimizer="muon_me", lr=.00045, batch=1)]
    args, plan, _, cfg = build(tmp_path, RESOLUTION_STAGE_PLAN=rows, BATCH_SIZE="2",
                               FAMILY_PRECISION=launch.PRECISION_LABELS["int8"],
                               VALIDATION_HOLDOUT=False, RESUME_TRAINING=str(checkpoint),
                               _resolution_on_demand=True)
    import toml
    assert cfg["initial_batch"] == 2 and cfg["active_batch"] == 1
    assert cfg.get("primary_mp") is None
    assert toml.load(args[args.index("--dataset_config")+1])["general"]["batch_size"] == 1
    for view in cfg["views"].values():
        assert toml.load(view)["general"]["batch_size"] == 1
    assert list(cfg["views"]) == ([] if mp == 1 else ["whole-0.5"])


def test_training_method_and_stages_are_independent():
    rows = {r["key"]: r for sec in form.form(KREA2)["sections"] for r in sec["rows"]}
    assert rows["RESOLUTION_STAGING"]["label"] == "Training stages"
    assert rows["KREA2_TRAINING_METHOD"]["choices"] == ["Standard", "Global replay"] or tuple(rows["KREA2_TRAINING_METHOD"]["choices"]) == ("Standard", "Global replay")
    for method in ("Standard", "Global replay"):
        assert not launch.obsolete_krea2_method(KREA2, {"KREA2_TRAINING_METHOD": method})
        assert "RESOLUTION_STAGING" not in form.state(KREA2, {**form.DEFAULTS, **BASE, "KREA2_TRAINING_METHOD": method})["hidden"]
    for values in ({"KREA2_TRAINING_METHOD": "Latent Forge"}, {"FAMILY_OPTIONS": {"training_method": "latent_forge"}}):
        assert launch.obsolete_krea2_method(KREA2, values)
    state = form.state(KREA2, {**form.DEFAULTS, "KREA2_TRAINING_METHOD": "Latent Forge"})
    assert state["notes"]["KREA2_TRAINING_METHOD"] == launch.OBSOLETE_KREA2_METHOD_NOTE


def test_general_optimizer_recipes_and_adaptive():
    first = dict(mp=1, epochs=2, optimizer="polaris_me", lr=".02", adaptive=True, args="")
    second = dict(first, mp=.5, optimizer="puresoap", lr=".00025",
                  args="max_precond_dim=3072 precondition_frequency=10 weight_decay=0.01")
    third = dict(second, mp=.25, lr=".0001", args="max_precond_dim=512")
    fourth = dict(third, optimizer="prodigyplus", lr="1", args="", ema="Off")
    fifth = dict(first, mp=.25, optimizer="adamw", lr=".0002")
    values = dict(BASE, RESOLUTION_STAGE_PLAN=[first, second, third, fourth, fifth])
    rows = staging.explicit_rows(values)
    stages = staging.schedule(values)
    staging.validate_optimizer_stages(values, stages)
    initial = staging.optimizer_recipe(rows[0])
    assert [staging.optimizer_at(stages, i, initial) for i in range(len(rows))] == [
        staging.optimizer_recipe(row) for row in rows]
    assert stages[1]["optimizer"] == "puresoap" and stages[2]["lr"] == .0001
    assert rows[3]["adaptive"] is False and rows[3]["ema"] == ["Off", False]
    assert rows[4]["adaptive"] is True
    assert staging.first_stage_values(values)["ADAPTIVE_LR"] is True
    with pytest.raises(ValueError, match="staged web runner"):
        staging.validate_optimizer_stages(values, stages, on_demand=False)
    bad = dict(values, RESOLUTION_STAGE_PLAN=[first, dict(second, args="not_a_soap_arg=1")])
    with pytest.raises(ValueError, match="PureSOAP"):
        staging.schedule(bad)
    special = dict(values, RESOLUTION_STAGE_PLAN=[first, dict(second, optimizer="adamw_me", args="")])
    staging.validate_optimizer_stages(special, staging.schedule(special))


@pytest.mark.parametrize("optimizer", ["adamw", "muon", "muon_me", "polora", "polaris_me", "lora_tsd",
    "soap", "puresoap", "adafactor", "came", "adamw8bit", "pagedadamw8bit", "ademamix8bit",
    "pagedademamix8bit", "lion8bit", "automagic3", "automagic4", "prodigy", "prodigyplus",
    "adamw_me", "lion_me", "ademamix_me"])
def test_catalog_stage_recipes(optimizer):
    rows = [dict(mp=1, epochs=2, optimizer="adamw", lr=".00025"),
            dict(mp=.5, epochs=2, optimizer=optimizer, lr=".00025", adaptive=True)]
    values = dict(BASE, RESOLUTION_STAGE_PLAN=rows)
    canonical = staging.explicit_rows(values)
    stages = staging.schedule(values)
    staging.validate_optimizer_stages(values, stages)
    assert staging.optimizer_at(stages, 1, staging.optimizer_recipe(canonical[0])) == staging.optimizer_recipe(canonical[1])


def test_recover_stage_schedule_from_checkpoint_preserves_valid_edits():
    first = dict(mp=1, epochs=2, optimizer="polaris_me", lr=.02, rank=32, alpha=32)
    second = dict(mp=.5, epochs=2, optimizer="puresoap", lr=.00025, rank=8, alpha=8)
    third = dict(second, mp=.25, epochs=2)
    saved = dict(BASE, RESOLUTION_STAGE_PLAN=[first, second, third])
    header = dict(epoch=3, resolution_recipe={"stages": staging.schedule(saved)},
                  stage_initial_optimizer=staging.optimizer_recipe(staging.explicit_rows(saved)[0]),
                  stage_setup_rows=saved["RESOLUTION_STAGE_PLAN"])
    stale = dict(saved, RESOLUTION_STAGE_PLAN=[first, dict(second, rank=16), third])
    restored = staging.recover_stage_values(stale, header)
    assert staging.schedule(restored) == staging.schedule(saved)
    assert restored["NETWORK_DIM"] == "32"
    edited = dict(saved, RESOLUTION_STAGE_PLAN=[first, second, dict(third, mp=.75)])
    assert staging.schedule(staging.recover_stage_values(edited, header)) == staging.schedule(edited)
    with pytest.raises(ValueError, match="Edited stage"):
        staging.recover_stage_values(stale, header, explicit_override=True)
    assert staging.schedule(staging.recover_stage_values(dict(BASE, RESOLUTION_STAGING=False), header)) == staging.schedule(saved)
    completed = dict(header, epoch=6)
    assert staging.schedule(staging.recover_stage_values(stale, completed)) == staging.schedule(saved)


def test_recover_legacy_stage_schedule_without_explicit_rows():
    header = {"epoch": 4, "resolution_recipe": {"stages": staging.schedule(BASE)}}
    assert staging.recover_stage_values(BASE, header) == BASE


def test_rare_crop_coverage_preserves_legacy_and_adds_distinct_tags(monkeypatch):
    def judge(tagger, threshold, caption, pixels, counts, total):
        colors = set(pixels.getdata())
        visible = {tag: .9 for tag, color in (("book", (255, 0, 0)), ("stripe", (0, 255, 0)),
                                              ("eye", (0, 0, 255))) if color in colors}
        return dict(caption=caption, dropped=[], visible=visible,
                    score=sum(v / counts[k] for k, v in visible.items()))
    monkeypatch.setattr(crops, "judge", judge)
    image = Image.new("RGB", (100, 100))
    for pos, color in [((0, 0), (255, 0, 0)), ((99, 0), (0, 255, 0)), ((99, 99), (0, 0, 255))]:
        image.putpixel(pos, color)
    args = image, None, .25, "book, stripe, eye", dict(book=1, stripe=2, eye=3), 16, object(), .4, True, True
    old = crops.choose(*args)
    assert crops.choose_variants(*args, 1) == [old]
    expanded = crops.choose_variants(*args, 4)
    assert expanded[0] == old
    assert len(expanded) == 3
    assert set().union(*(set(p["visible"]) for p in expanded)) == {"book", "stripe", "eye"}
    assert crops.choose_variants(*args, 2) == expanded[:2]


def test_variant_rotation_and_source_identity():
    records = [{"source": "wolf.png", "mp": .5, "variants": [{"key": "fgrare_a"}, {"key": "fgrare_b"}]}]
    indexes = {"crop-0.5": {"wolf": 1, "fgrare_a": 2, "fgrare_b": 3}}
    variants = staging.crop_variant_index(records, indexes)
    sequence = [staging.rotated_crop_key(variants, "crop-0.5", "wolf", e, 42) for e in range(6)]
    assert set(sequence[:3]) == set(indexes["crop-0.5"])
    assert sequence[:3] == sequence[3:]
    assert staging.rotated_crop_key(variants, "whole-0.5", "wolf", 1, 42) == "wolf"
    with pytest.raises(ValueError, match="Missing or ambiguous rare crop cache"):
        staging.crop_variant_index(records, {"crop-0.5": {"wolf": 1}})
    assert not staging.crop_variant_index(records, {"crop-0.5": {"fgrare_a": 2}})


def test_rare_crop_coverage_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(crops.taggers, "research_tagger", lambda: ("test", None, None))
    _, _, _, cfg = build(tmp_path, DETAIL_CROPPING=True, RARE_TARGETING=True, RARE_CROP_LEVEL="4")
    assert cfg["rare_crop_level"] == 4
    assert len(cfg["views"]) == 3



def test_additive_rare_crop_exposures_include_primary_and_variants():
    records = [
        dict(source="wolf.png", mp=.5, source_count=20, visible={"book": .9},
             tag_counts={"book": 2}, variants=[{"key": "fgrare_a"}, {"key": "fgrare_b"}]),
        dict(source="cat.png", mp=.5, source_count=20, visible={"fur": .9},
             tag_counts={"fur": 20}),
        dict(source="held.png", mp=.5, source_count=20, visible={"book": .9},
             tag_counts={"book": 2}),
        dict(source="fox.png", mp=.5, source_count=20, visible={"book": .9},
             tag_counts={"book": 2}),
    ]
    indexes = {"crop-0.5": dict(wolf=1, fgrare_a=2, fgrare_b=3, cat=4, held=5, fox=6)}
    extras = staging.rare_crop_exposures(records, indexes, {"wolf", "cat", "fox"})["crop-0.5"]
    assert set(extras) == {("wolf", "wolf"), ("wolf", "fgrare_a"), ("wolf", "fgrare_b"), ("fox", "fox")}
    for epoch in range(5):
        slots = staging.interleave_rare_crops(3, extras, epoch, 42)
        assert slots.count(None) == 3
        assert sorted(x for x in slots if x is not None) == sorted(extras)
        assert slots == staging.interleave_rare_crops(3, extras, epoch, 42)


def test_additive_crop_budget_for_single_and_multiple_resolutions():
    stages = [{"mp": 1., "epochs": 2}, {"mp": .5, "epochs": 3}]
    assert staging.exposure_budget(stages[:1], 100, {1.: 40}) == (280, 280)
    assert staging.exposure_budget(stages, 100, {1.: 40, .5: 20}, accumulation=3) == (640, 214)
    assert staging.exposure_budget(stages, 100, {1.: 40}, start=2, fallback=40) == (420, 420)


def test_additive_rare_crop_plan_without_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(crops.taggers, "research_tagger", lambda: ("test", None, None))
    _, _, _, cfg = build(tmp_path, RESOLUTION_STAGING=False, DETAIL_CROPPING=False, RARE_TARGETING=True, RARE_CROP_LEVEL="4")
    assert cfg["rare_crop_policy"] == "additive-v2"
    assert cfg["rare_crop_level"] == 4
    assert len(cfg["stages"]) == 1
    assert list(cfg["views"]) == ["crop-1"]

def test_staged_batch_conflicts_report_enabled_settings_only():
    stages = [{"mp": 1., "epochs": 12, "batch": 1},
              {"mp": .5, "epochs": 15},
              {"mp": .25, "epochs": 15, "batch": 2}]
    values = dict(form.DEFAULTS, BATCH_SIZE="1", FAMILY_PRECISION=launch.PRECISION_LABELS["int8"],
                  KREA2_TRAINING_METHOD="Standard", LR_SCHEDULER="constant",
                  VALIDATION_HOLDOUT=False, VALIDATION_LOSS=False, VALIDATION_EARLY_STOP=False,
                  DETAIL_CROPPING=False, STAGE_REINFORCE="0", LR_WARMUP_STEPS="0")
    staging.validate_batch_changes(KREA2, values, stages)
    staging.validate_batch_changes(KREA2, dict(values, DETAIL_CROPPING=True, VALIDATION_HOLDOUT=True), stages)
    with pytest.raises(ValueError) as exc:
        staging.validate_batch_changes(KREA2, dict(values, DETAIL_CROPPING=True, VALIDATION_LOSS=True), stages)
    msg = str(exc.value)
    assert "Stage 3 (batch 2)" in msg
    assert "Detail Cropping" not in msg and "Image Validation (fixed training-image loss)" in msg
    assert "Global Replay" not in msg and "LR warmup" not in msg
    assert "Stage 2" not in msg
    staging.validate_batch_changes(KREA2, dict(values, DETAIL_CROPPING=True), stages)
    staging.validate_batch_changes(KREA2, dict(values, DETAIL_CROPPING=True, VALIDATION_HOLDOUT=True),
                                   [dict(s, batch=1) for s in stages])


@pytest.mark.parametrize("detail,rare,has_view", [(False, False, False), (False, True, True), (True, False, True), (True, True, True)])
def test_batched_crop_plan_independent_toggles(tmp_path, monkeypatch, detail, rare, has_view):
    monkeypatch.setattr(crops.taggers, "research_tagger", lambda: ("test", None, None))
    checkpoint = tmp_path / "state"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({"epoch": 2}))
    rows = [dict(mp=1, epochs=2, optimizer="muon_me", lr=.00045, batch=1),
            dict(mp=.25, epochs=2, optimizer="muon_me", lr=.00045, batch=2)]
    _, plan, _, cfg = build(tmp_path, RESOLUTION_STAGE_PLAN=rows,
        FAMILY_PRECISION=launch.PRECISION_LABELS["int8"], VALIDATION_HOLDOUT=False,
        RESUME_TRAINING=str(checkpoint), _resolution_on_demand=True,
        DETAIL_CROPPING=detail, RARE_TARGETING=rare, VERIFY_CROPS=False)
    assert cfg["primary_mp"] == .25 and cfg["active_batch"] == 2
    assert cfg["percent"] == 0
    assert bool(cfg.get("detail")) is detail and cfg["rare"] is rare
    assert list(cfg["views"]) == (["crop-0.25"] if has_view else [])
    assert (cfg.get("rare_crop_policy") == "additive-v2") is has_view
    assert any(s.name == "Prepare detail crops" for s in plan.stages) is has_view


def test_batched_crop_epoch_keeps_whole_rare_and_all_extras():
    from types import SimpleNamespace as NS
    from collections import Counter
    from fizgig.dataset.image_dataset import BucketBatchManager
    def item(key):
        return NS(item_key=key, latent_cache_path=key)
    whole = BucketBatchManager({(64, 64): [item("wolf"), item("cat"), item("fox"), item("wolf")],
                                (48, 80): [item("bird")]}, 2)
    crop = BucketBatchManager({(64, 64): [item("wolf"), item("fgrare_a"), item("cat")],
                               (48, 80): [item("fgrare_b"), item("bird"), item("fox")]}, 1)
    group = NS(datasets=[NS(batch_manager=whole)])
    index = staging.index_view(NS(datasets=[NS(batch_manager=crop)]))
    extras = [("wolf", "wolf"), ("wolf", "fgrare_a"), ("wolf", "fgrare_b")]
    def signature(plan):
        return [(m.bucket_batch_indices[i][0], ids) for m, i, ids in plan]
    for percent in (0, 50, 100):
        plan = staging.plan_batched_crop_epoch(group, index, extras, percent, .25, 2, 3, 42)
        assert signature(plan) == signature(staging.plan_batched_crop_epoch(group, index, extras, percent, .25, 2, 3, 42))
        identities = Counter(pair for _, _, ids in plan for pair in ids)
        assert sum(identities.values()) == 8
        assert identities["wolf", None] == 2
        assert all(identities[pair] == 1 for pair in extras)
        assert all(sum(n for (source, _), n in identities.items() if source == k) == 1 for k in ("cat", "fox", "bird"))
        if percent == 0:
            assert all(identities[k, None] == 1 for k in ("cat", "fox", "bird"))
        if percent == 100:
            assert all(identities[k, k] == 1 for k in ("cat", "fox", "bird"))
        assert all(1 <= len(ids) <= 2 for _, _, ids in plan)
        assert len(whole.buckets[(64,64)]) == 4 and crop.batch_size == 1


def test_zero_crop_noop_needs_no_cache_or_tagger():
    plan = launch.LaunchPlan()
    train = ["--max_train_epochs", "10"]
    staging.plan_views(KREA2, dict(DETAIL_CROPPING=False,
                                   RARE_TARGETING=False, VERIFY_CROPS=True), plan, train)
    assert train == ["--max_train_epochs", "10"]
    assert not plan.files and not plan.stages


def test_single_resolution_batch_rare_only(tmp_path, monkeypatch):
    monkeypatch.setattr(crops.taggers, "research_tagger", lambda: ("test", None, None))
    _, plan, _, cfg = build(tmp_path, RESOLUTION_STAGING=False, BATCH_SIZE="2",
        FAMILY_PRECISION=launch.PRECISION_LABELS["int8"], VALIDATION_HOLDOUT=False,
        DETAIL_CROPPING=False, RARE_TARGETING=True, RARE_CROP_LEVEL="4")
    assert len(cfg["stages"]) == 1 and cfg["primary_mp"] == 1.
    assert cfg["active_batch"] == 2 and cfg["rare_crop_policy"] == "additive-v2"
    assert list(cfg["views"]) == ["crop-1"]


def test_batched_crop_source_aliases_and_subfolder_audit():
    from fizgig.krea2.concept_loss import audit_tags
    row = dict(source="fox/wolf.png", source_key="fox/wolf", mp=.5, source_count=20,
               tag_counts={"book": 2}, visible={"book": .9},
               variants=[dict(key="fox/fgrare_a", tag_counts={"hat": 2}, visible={"hat": .9})])
    indexes = {"crop-0.5": {"fox/wolf": 1, "fox/fgrare_a": 2}}
    assert staging.rare_crop_exposures([row], indexes, {"fox/wolf"}) == {
        "crop-0.5": [("fox/wolf", "fox/fgrare_a"), ("fox/wolf", "fox/wolf")]}
    assert audit_tags([row])["fox/wolf", .5, "crop:fox/fgrare_a"] == {"hat"}
    batch = staging.read_batched_crop((
        [{"item_keys": ["fox/wolf", "fox/fgrare_a"], "item_te_paths": ["primary", "variant"]}],
        0, [("fox/wolf", "fox/wolf"), ("fox/wolf", "fox/fgrare_a")]), .5)
    assert batch["item_keys"] == ["fox/wolf", "fox/wolf"]
    assert batch["_resolution_crop_keys"] == ["fox/wolf", "fox/fgrare_a"]
    assert batch["item_te_paths"] == ["primary", "variant"]
    assert batch["_concept_views"] == [("fox/wolf", "crop", .5), ("fox/wolf", "crop:fox/fgrare_a", .5)]


@pytest.mark.parametrize("percent,policy", [(0,"additive-v1"),(100,"additive-v1"),(0,"additive-v2")])
def test_cpu_native_batched_rare_crop_training(tmp_path, monkeypatch, percent, policy):
    """Run actual cache -> trainer -> optimizer -> source loss logging, not only the planner."""
    import dataclasses
    from collections import Counter
    import torch
    from safetensors.torch import load_file, save_file
    from test_save_stop import _CpuTorch, TinyDriver
    from fizgig.families import cache, train, registry

    desc = dataclasses.replace(registry.FAMILIES["zimage"],
                               driver=f"{TinyDriver.__module__}:TinyDriver", batch_training=True)
    monkeypatch.setitem(registry.FAMILIES, "zimage", desc)
    monkeypatch.setattr(train, "torch", _CpuTorch("torch"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 0)

    configs = {}
    crop_keys = ("wolf", "cat", "fox", "fgrare_a") + (("fgrare_detail",) if policy == "additive-v2" else ())
    for name, keys, batch in (("whole", ("wolf", "cat", "fox"), 2),
                               ("crop", crop_keys, 1)):
        images = tmp_path / name
        images.mkdir()
        for i, key in enumerate(keys):
            Image.new("RGB", (64, 64), (20 + i * 40, 50, 100)).save(images / (key + ".png"))
            (images / (key + ".txt")).write_text("book, " + key)
        folder = tmp_path / (name + "-cache")
        cfg_path = tmp_path / (name + ".toml")
        cfg_path.write_text(f'[general]\nresolution = [64, 64]\nbatch_size = {batch}\ncaption_extension = ".txt"\n'
                            f'[[datasets]]\nimage_directory = "{images.as_posix()}"\ncache_directory = "{folder.as_posix()}"\n')
        for kind in ("latents", "text"):
            monkeypatch.setattr(sys, "argv", ["cache", "--family", "zimage", "--stage", kind,
                                              "--dataset_config", str(cfg_path), "--model", "x", "--device", "cpu"])
            cache.main()
        for file in folder.glob("*.safetensors"):
            save_file(load_file(file), file, metadata={"vae_encoder": "sha256:test", "text_encoder": "sha256:test"})
        configs[name] = str(cfg_path)
    monkeypatch.setitem(registry.FAMILIES, "krea2", dataclasses.replace(desc, key="krea2"))
    path = tmp_path / "views.json"
    cfg = dict(stages=[dict(mp=.25, epochs=2, optimizer="Inherit")], percent=percent, reinforce=0,
               views={"crop-0.25": configs["crop"]}, initial_batch=2, active_batch=2, primary_mp=.25,
               rare_crop_policy=policy, rare_crop_level=2, concept_loss=True)
    path.write_text(json.dumps(cfg))
    audit = [
        dict(source="wolf.png", mp=.25, source_count=8, visible={"book": .9},
             tag_counts={"book": 2}, variants=[dict(key="fgrare_a", visible={"hat": .9}, tag_counts={"hat": 2})]),
        dict(source="cat.png", mp=.25, source_count=8, visible={}, tag_counts={}),
        dict(source="fox.png", mp=.25, source_count=8, visible={}, tag_counts={}),
    ]
    if policy == "additive-v2":
        audit[0]["exposures"] = [dict(key="fgrare_detail",kind="detail"),
                                dict(key="wolf",kind="rare",visible={"book":.9},tag_counts={"book":2}),
                                dict(key="fgrare_a",kind="rare",visible={"hat":.9},tag_counts={"hat":2})]
        audit[1]["exposures"] = [dict(key="cat",kind="detail")]
        audit[2]["exposures"] = [dict(key="fox",kind="detail")]
    path.with_suffix(".audit.json").write_text(json.dumps(audit))
    observed = []
    original_read = staging.read_batched_crop
    def read(entry, mp):
        batch = original_read(entry, mp)
        observed.append((list(entry[2]), int(batch["latents"].shape[0])))
        return batch
    monkeypatch.setattr(staging, "read_batched_crop", read)
    out = str(tmp_path / "out")
    train.train_family("krea2", "x", configs["whole"], out, "test",
        network_dim=4, network_alpha=4, optimizer_type="polaris_me", learning_rate=.02,
        max_train_epochs=2, compile_blocks="off", lr_scheduler="constant",
        resolution_plan=str(path), save_state=True, seed=7, ema_decay=0.,
        log_per_image_loss=True, per_image_lr=True)
    steps = 5 if policy == "additive-v2" else 3
    assert len(observed) == 2 * steps
    assert all(len(rows) == n <= 2 for rows, n in observed)
    if policy == "additive-v2":
        expected = Counter([("wolf",None),("cat",None),("fox",None),("wolf","wolf"),
                            ("wolf","fgrare_a"),("wolf","fgrare_detail"),("cat","cat"),("fox","fox")])
    else:
        expected = Counter([("wolf", None), ("wolf", "wolf"), ("wolf", "fgrare_a"),
                            ("cat", "cat" if percent else None), ("fox", "fox" if percent else None)])
    for offset in (0, steps):
        assert Counter(pair for rows, _ in observed[offset:offset+steps] for pair in rows) == expected
    assert step_log.read(step_log.loss_path(out, "test"))["steps"] == 2 * steps


def test_holdout_excluded_before_crop_and_rarity_preparation(tmp_path):
    from fizgig.training import holdout
    source = tmp_path / "photos"
    target = tmp_path / "generated"
    source.mkdir()
    target.mkdir()
    for key in ("train", "held"):
        Image.new("RGB", (64, 64), "blue").save(source / (key + ".png"))
        (source / (key + ".txt")).write_text(key)
    # Previously generated derivatives of the now held-out source.
    Image.new("RGB", (32, 32), "red").save(target / "held.png")
    (target / "held.txt").write_text("held")
    variant = "fgrare_" + "a"*24
    Image.new("RGB", (32, 32), "red").save(target / (variant + ".png"))
    (target / (variant + ".txt")).write_text("held")
    (target / ".rare-crop-variants.json").write_text(json.dumps([variant]))
    hfile = tmp_path / "held.json"
    hfile.write_text(holdout.content([str(source / "held.png")], ["held.png"]))
    path = tmp_path / "views.json"
    path.write_text(json.dumps(dict(
        holdout_file=str(hfile), stages=[dict(mp=1., epochs=1)],
        sources=[dict(folder=str(source), target=str(target), mp=1., ext=".txt")],
        rare=False, verify=False)))
    crops.prepare(path)
    audit = json.loads(path.with_suffix(".audit.json").read_text())
    assert [row["source_key"] for row in audit] == ["train"]
    assert audit[0]["source_count"] == 1
    assert sorted(p.name for p in target.glob("*.png")) == ["train.png"]
    assert (source / "held.png").exists() and (source / "held.txt").exists()


def test_batched_stage_validation_stays_at_initial_resolution(tmp_path):
    import toml
    from fizgig.training import holdout
    folder = tmp_path / "photos"
    folder.mkdir()
    hfile = tmp_path / "held.json"
    hfile.write_text(holdout.content([str(folder / "held.png")], ["held.png"]))
    checkpoint = tmp_path / "state"
    checkpoint.mkdir()
    (checkpoint / "training_state.json").write_text(json.dumps({"epoch": 2}))
    rows = [dict(mp=1, epochs=2, optimizer="muon_me", lr=.00045, batch=1),
            dict(mp=.25, epochs=2, optimizer="muon_me", lr=.00045, batch=2)]
    inputs = form.inputs(KREA2, dict(BASE, RESOLUTION_STAGE_PLAN=rows,
        FAMILY_PRECISION=launch.PRECISION_LABELS["int8"], VALIDATION_HOLDOUT=True,
        DETAIL_CROPPING=True, DETAIL_PERCENT="100", RARE_TARGETING=False, VERIFY_CROPS=False),
        models={}, python=sys.executable, repo_dir=str(tmp_path), image_folder=str(folder),
        cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path))
    inputs.update(DATASET_CONFIG=str(tmp_path / "train.toml"), _holdout_file=str(hfile),
                  _resolution_on_demand=True, RESUME_TRAINING=str(checkpoint))
    plan = launch.LaunchPlan()
    args = ["--max_train_epochs", "4", "--dataset_config", inputs["DATASET_CONFIG"]]
    staging.plan_views(KREA2, inputs, plan, args)
    files = dict(plan.files)
    cfg = json.loads(files[args[-1]])
    active = args[args.index("--dataset_config") + 1]
    assert active != inputs["DATASET_CONFIG"]
    assert cfg["validation_dataset"] == inputs["DATASET_CONFIG"]
    assert cfg["holdout_file"] == str(hfile)
    assert toml.loads(files[active])["general"]["holdout_file"] == hfile.as_posix()
    assert cfg["primary_mp"] == .25 and cfg["active_batch"] == 2


@pytest.mark.parametrize("detail,rare,expected", [(False,False,0),(True,False,1),(False,True,4),(True,True,5)])
def test_independent_additive_crop_selection(monkeypatch, detail, rare, expected):
    def judge(tagger, threshold, caption, pixels, counts, total):
        colors = set(pixels.getdata())
        visible = {tag: .9 for tag, color in zip(counts, colors_by_tag) if color in colors}
        return dict(caption=caption, dropped=[], visible=visible, score=sum(visible.values()))
    colors_by_tag = [(255,0,0),(0,255,0),(0,0,255),(255,255,0)]
    counts = dict(book=1, stripe=1, eye=1, hat=1)
    image = Image.new("RGB",(100,100))
    for pos,color in zip(((0,0),(99,0),(0,99),(99,99)),colors_by_tag):
        image.putpixel(pos,color)
    monkeypatch.setattr(crops,"judge",judge)
    picks = crops.choose_additive(image,None,.25,"book, stripe, eye, hat",counts,16,object(),.4,
                                  detail,rare,True,4)
    assert len(picks) == expected
    assert len({tuple(p["box"]) for p in picks}) == len(picks)
    assert sum(p["kind"] == "detail" for p in picks) == int(detail)
    assert sum(p["kind"] == "rare" for p in picks) == (4 if rare else 0)


def test_additive_v2_audit_preserves_whole_sources():
    records = [dict(source="wolf.png",mp=.5,source_count=20,exposures=[
        dict(key="detail",kind="detail"), *(dict(key=f"rare{i}",kind="rare") for i in range(4))]),
        dict(source="held.png",mp=.5,exposures=[dict(key="heldcrop",kind="detail")])]
    indexes = {"crop-0.5":dict(detail=1,heldcrop=9,**{f"rare{i}":i+2 for i in range(4)})}
    extras = staging.additive_crop_exposures(records,indexes,{"wolf","cat"})["crop-0.5"]
    assert len(extras) == 5 and all(source == "wolf" for source,_ in extras)
    assert staging.interleave_rare_crops(2,extras,0,42).count(None) == 2
    assert staging.exposure_budget([dict(mp=.5,epochs=3)],2,{.5:len(extras)}) == (21,21)


def test_migrate_dormant_rare_toggle():
    assert form.migrate_values(KREA2,dict(DETAIL_CROPPING=False,DETAIL_PERCENT="50",RARE_TARGETING=True)) == {
        "DETAIL_CROPPING":False,"RARE_TARGETING":False}
    assert form.migrate_values(KREA2,dict(DETAIL_CROPPING=True,DETAIL_PERCENT="0",RARE_TARGETING=True)) == {
        "DETAIL_CROPPING":False,"RARE_TARGETING":True}


def test_additive_rare_no_eligible_crop(tmp_path, monkeypatch):
    from types import SimpleNamespace
    class Tagger:
        def __init__(self, folder): pass
        def close(self): pass
    monkeypatch.setattr(crops.taggers, "research_tagger",
                        lambda: ("test", SimpleNamespace(Tagger=Tagger, KEEP_SCORE=.5), None))
    monkeypatch.setattr(crops,"judge",lambda *a: dict(caption="wolf",dropped=[],visible={},score=0))
    _, _, path, cfg = build(tmp_path,RESOLUTION_STAGING=False,DETAIL_CROPPING=False,
                            RARE_TARGETING=True,RARE_CROP_LEVEL="4")
    crops.prepare(path)
    rows = json.loads(path.with_suffix(".audit.json").read_text())
    assert rows[0]["exposures"] == []
    assert not list(Path(cfg["sources"][0]["target"]).glob("*.png"))
    assert staging.additive_crop_exposures(rows,{"crop-1":{}},{"wolf"}) == {}
