"""Mac backend selection, image LoRA launch paths, and resume checks."""
import json
import sys

import pytest
import torch
from PIL import Image

from fizgig.families import launch
from fizgig.families.anima import ANIMA
from fizgig.families.registry import get
from fizgig.utils import gpu_backend


def test_device_selection(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("FIZGIG_GPU_BACKEND", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert gpu_backend.default_device(allow_cpu=True) == "cpu"
    assert gpu_backend.default_device() == "cuda"
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "rocm")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert gpu_backend.default_device(allow_cpu=True) == "cuda"
    monkeypatch.delenv("FIZGIG_GPU_BACKEND")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert gpu_backend.backend_label() == "MPS"
    with pytest.raises(RuntimeError, match="Apple MPS is unavailable"):
        gpu_backend.default_device()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert gpu_backend.default_device(allow_cpu=True) == "mps"


MAC_MODELS = ("anima", "sdxl", "anima_29b", "zimage", "zimage_base", "flux3", "qwen_image21", "moss_image")


@pytest.mark.parametrize("family", [get(key) for key in MAC_MODELS], ids=MAC_MODELS)
@pytest.mark.parametrize("form,cli,message", [
    ({"FAMILY_PRECISION": launch.PRECISION_LABELS["nf4"]}, {"precision": "nf4"}, "BF16"),
    ({"blocks_swap": "8"}, {"blocks_to_swap": 8}, "Block Swap"),
    ({"OPTIMIZER_TYPE": "adamw8bit"}, {"optimizer_type": "adamw8bit"}, "AdamW"),
    ({"OPTIMIZER_ARGS": "fused=True"}, {"optimizer_args": "fused=True"}, "fused"),
    ({"NETWORK_TYPE": "LoKR"}, {"network_type": "lokr"}, "standard LoRA"),
    ({"FAMILY_FT": True}, {"finetune": True}, "Fine-tuning"),
    ({"COMPILE_BLOCKS": "On"}, {"compile_blocks": "on"}, "Compile Blocks"),
    ({"loss_watch": {"recaption": True}, "captioner": "qwen"}, {"auto_recaption": True}, "recaptioning"),
])
def test_unsupported_settings_fail_before_caching_or_training(monkeypatch, family, form, cli, message):
    from fizgig.families import train
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    plan = launch.plan(family, form)
    assert message in plan.problems[0] and not plan.stages and not plan.files
    with pytest.raises(ValueError, match=message):
        train._train_family(family.key, "x", "x", "out", "test", **cli)


@pytest.mark.parametrize("key", ["klein", "fibo2", "krea2", "vimoo", "acestep15xl", "minimax", "minimax_image"])
def test_unsupported_models_rejected_before_loading(key, monkeypatch):
    from fizgig.families import train
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    plan = launch.plan(get(key), {})
    assert not plan.stages and "unavailable for Apple MPS" in plan.problems[0]
    with pytest.raises(ValueError, match="unavailable for Apple MPS"):
        train._train_family(key, "x", "x", "out", "test")


@pytest.mark.parametrize("key", ["flux3", "qwen_image21"])
def test_edit_requests_rejected_before_loading(key, monkeypatch):
    from fizgig.families import train
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    for st in ({"FAMILY_EDIT": True}, {"samples": {"reference": "a.png"}}):
        assert "edit pairs" in launch.start_problems(get(key), st)[0]
    with pytest.raises(ValueError, match="reference"):
        train._train_family(key, "x", "x", "out", "test", sample_reference=["a.png"])


def test_downloads_match_mac_training_models(monkeypatch):
    from fizgig.families.macos import model_files
    from fizgig.scripts import fetch_models
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    downloads = fetch_models._described_families()
    for key in MAC_MODELS:
        desc = get(key)
        files = model_files(desc)
        roles = {f.role for f in files}
        assert roles <= {"dit", "vae", "text_encoder", "training_adapter"}
        assert bool(desc.training_adapter) == ("training_adapter" in roles)
        if key == "moss_image":
            assert not any(f.alt_path for f in files)
        paths = {w.pref_key for w in downloads[key]}
        assert not paths.intersection(f.pref_key for f in desc.model_files if f.role not in roles)
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "cuda")
    monkeypatch.setattr(sys, "platform", "linux")
    assert model_files(get("moss_image")) == get("moss_image").model_files


def test_anima_split_files_and_base_previews(tmp_path, monkeypatch):
    from fizgig.families.macos import SUPPORTED_FAMILIES, model_problem
    from fizgig.families.workbench import WorkbenchEngine
    from fizgig.web import studio

    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    assert tuple(d.key for d in studio.families()) == SUPPORTED_FAMILIES == MAC_MODELS
    assert all(not model_problem(key) for key in MAC_MODELS)
    models = {f.pref_key: str(tmp_path / (f.pref_key + ".safetensors")) for f in ANIMA.model_files}
    for key in models:
        (tmp_path / (key + ".safetensors")).touch()
    prefs = dict(models, inference_int8=True, inference_blocks_to_swap="18")
    samples = {"enabled": True, "every": "1", "steps": "10", "cfg": "1", "prompts": ["test"],
               "checkpoint": True, "int8": True, "turbo": "1"}
    kw, settings, _, problems = studio.plan(ANIMA, prefs, dict.get, samples=samples)
    assert not problems and settings["turbo"] == "0"
    assert not kw["use_checkpoint_sampling"] and not kw["speed_lora_path"]
    assert kw["dit_path"] == models["anima_dit"]
    assert kw["text_encoder_path"] == models["anima_text_encoder"]
    assert kw["vae_path"] == models["anima_vae"]
    assert (kw["device"], kw["precision"], kw["blocks_to_swap"]) == ("mps", "bf16", 0)
    assert not WorkbenchEngine(ANIMA).int8_attention

    # An older saved run can request CUDA Auto and both optional Turbo files.
    values = dict(ANIMA.presets[0][1], models=models, samples=samples, python=sys.executable, repo_dir=".",
                  OPTIMIZER_TYPE="adamw", OPTIMIZER_ARGS="", LORA_OUTPUT_DIR=str(tmp_path), LORA_NAME="test",
                  DATASET_CONFIG="dataset.toml", BATCH_SIZE="Auto", INT8_ROTATED_BACKWARD=True,
                  blocks_swap="Auto (detect from GPU)")
    for stage, key in (("latents", "anima_vae"), ("text", "anima_text_encoder")):
        cmd = launch.cache_command(ANIMA, values, stage)
        assert cmd[cmd.index("--model") + 1] == models[key]
    cmd = launch.train_command(ANIMA, values, launch.LaunchPlan())
    for flag, val in (("--dit", models["anima_dit"]), ("--vae", models["anima_vae"]),
                      ("--text_encoder", models["anima_text_encoder"]), ("--precision", "bf16"),
                      ("--compile_blocks", "off"), ("--sample_steps", "20"), ("--sample_cfg_scale", "4.5")):
        assert cmd[cmd.index(flag) + 1] == val
    assert "--no-auto_reclaim_vram" in cmd
    assert not ({"--blocks_to_swap", "--speed_lora", "--preview_checkpoint", "--int8_rotated_backward",
                 "--batch_size_auto", "--preview_int8"} & set(cmd))


def test_anima_unsupported_acceleration_fails_before_model_load(monkeypatch):
    from fizgig.families import cache, quant, train
    from fizgig.families.workbench import WorkbenchEngine

    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    for option in ({"preview_checkpoint": "turbo"}, {"speed_lora": "speed"}, {"preview_int8": True},
                   {"preview_lora": "look"}):
        with pytest.raises(ValueError, match="Turbo"):
            train._train_family("anima", "x", "x", "out", "test", **option)
    with pytest.raises(ValueError, match="Turbo"):
        WorkbenchEngine(ANIMA).ensure_pipeline("dit", "vae", "te", "speed", device="mps")
    for precision, swap in (("int8", 0), ("bf16", 1)):
        with pytest.raises(ValueError, match="resident BF16"):
            quant.load_base(None, "dit", "mps", precision, swap)
    monkeypatch.setattr(sys, "argv", ["cache", "--family", "anima", "--stage", "latents", "--model", "vae",
                                      "--dataset_config", "config", "--device", "cuda"])
    with pytest.raises(SystemExit, match="MPS or CPU"):
        cache.main()


def test_anima_studio_worker_reloads_and_renders(tmp_path, monkeypatch):
    """Run the Studio load/render/reset commands with small models and fixed text embeddings."""
    from macos_anima_models import tiny_dit, tiny_vae

    from fizgig.anima.driver import AnimaDriver
    from fizgig.families.lora import FamilyLoRA
    from fizgig.scripts import studio_worker

    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    adapter = FamilyLoRA(tiny_dit("cpu"), ANIMA.load_driver(), "cpu")
    adapter.add_trainable(rank=2, alpha=1)
    path = str(tmp_path / "anima.safetensors")
    adapter.save(path)

    class Encoder:
        def encode(self, prompts):
            return [{"qwen": torch.ones(2, 1024, dtype=torch.bfloat16), "t5_ids": torch.tensor([3, 1])}
                    for _ in prompts]

        def unload(self):
            pass

    events = []
    monkeypatch.setattr(studio_worker, "S", {"engine": None, "desc": None, "render": None})
    monkeypatch.setattr(studio_worker, "emit", lambda **item: events.append(item))
    monkeypatch.setattr(AnimaDriver, "load_dit", lambda self, path, device: tiny_dit(device))
    monkeypatch.setattr(AnimaDriver, "load_vae", lambda self, path, device: tiny_vae(device))
    monkeypatch.setattr(AnimaDriver, "load_text_encoder", lambda *args: Encoder())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("Studio tried to free CUDA memory"))
    studio_worker.cmd_load({"family": "anima", "primary": path,
                            "preview_settings": {"steps": "2", "cfg": "3", "negative": "red"},
                            "plan": {"dit_path": "dit", "vae_path": "vae", "text_encoder_path": "te",
                                     "device": device, "precision": "bf16", "blocks_to_swap": 0}})
    engine = studio_worker.S["engine"]
    assert len(engine.primary_block_ids) == 28 and not engine.int8_attention
    state = engine.default_state(64, 64)
    state.prompt = "green"
    studio_worker._render({"gen": 1, "out_dir": str(tmp_path), "state": state.to_json()})
    assert not [item for item in events if item["ev"] == "error"]
    with Image.open(tmp_path / "baseline_1.png") as im:
        assert im.size == (64, 64)
    studio_worker.cmd_reset({})
    assert studio_worker.S["engine"] is None


@pytest.mark.parametrize("key", MAC_MODELS)
def test_studio_ignores_saved_cuda_inference_preferences(tmp_path, monkeypatch, key):
    from fizgig.families import quant, workbench
    from fizgig.web import studio

    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    desc = get(key)
    prefs = {"inference_blocks_to_swap": "12", "inference_int8": True}
    for name in desc.required_pref_keys:
        path = tmp_path / f"{name}.safetensors"
        path.touch()
        prefs[name] = str(path)
    kw, _, _, problems = studio.plan(desc, prefs, dict.get)
    assert not problems
    assert (kw["device"], kw["precision"], kw["blocks_to_swap"]) == ("mps", "bf16", 0)
    engine = workbench.WorkbenchEngine(desc)
    # An explicit MPS load must also clear any previous CUDA attention setting.
    engine.int8_attention = True
    monkeypatch.setattr(quant, "load_base", lambda *a, **kw: (object(), 0))
    monkeypatch.setattr(engine.driver, "load_vae", lambda *a: object())
    monkeypatch.setattr(workbench, "FamilyLoRA", lambda *a, **kw: object())
    engine.ensure_pipeline(**kw)
    assert engine.precision == "bf16" and not engine.int8_attention
    assert not engine.driver.keep_text_encoder


def test_resume_keeps_adamw_moments_and_drops_cuda_flags(tmp_path):
    from safetensors.torch import load_file, save_file

    from fizgig.families.train import _load_state, _save_state

    class Adapter(torch.nn.Linear):
        def save(self, path, dtype):
            save_file({k: v.to(dtype) for k, v in self.state_dict().items()}, path)

        def load_trainable(self, path):
            self.load_state_dict(load_file(path))
            return 1

    net = Adapter(4, 4)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    net(torch.ones(1, 4)).sum().backward()
    opt.step()
    opt.param_groups[0].update(fused=True, capturable=True, foreach=False)
    path = _save_state(str(tmp_path), "test", net, opt, epoch=1, global_step=1, arch_id="test")
    other = Adapter(4, 4)
    restored = torch.optim.AdamW(other.parameters(), lr=0.001)
    _load_state(path, other, restored, "mps", "test")
    group = restored.param_groups[0]
    assert not any(group[k] for k in ("fused", "capturable", "foreach"))
    assert group["lr"] == 0.002
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(restored.state[other.weight][key], opt.state[net.weight][key])


def test_cache_train_preview_and_resume(tmp_path, monkeypatch):
    """Exercise SDXL, including both CLIPs, with tiny random local weights."""
    pytest.importorskip("diffusers")
    from macos_sdxl_smoke import tiny_encoders, tiny_unet, tiny_vae
    from safetensors.torch import load_file

    from fizgig.families import cache, train
    from fizgig.sdxl.driver import SDXLDriver

    metal = torch.backends.mps.is_available()
    displayed = []
    if metal:
        original_postfix = train.tqdm.set_postfix

        def capture_postfix(bar, *args, **kwargs):
            if "avr_loss" in kwargs:
                displayed.append(kwargs["avr_loss"])
            return original_postfix(bar, *args, **kwargs)

        monkeypatch.setattr(train.tqdm, "set_postfix", capture_postfix)
    if not metal:
        # The Linux control exercises the same stages without claiming to emulate Metal.
        monkeypatch.setattr(train, "default_device", lambda: "cpu")
        monkeypatch.setattr(cache, "default_device", lambda **kw: "cpu")
    for prop in ("reset_peak_memory_stats", "max_memory_reserved", "mem_get_info"):
        monkeypatch.setattr(torch.cuda, prop, lambda *a: pytest.fail("unexpected CUDA memory call"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(SDXLDriver, "load_vae", lambda self, path, device: tiny_vae(device))
    monkeypatch.setattr(SDXLDriver, "load_dit", lambda self, path, device: tiny_unet(device))
    monkeypatch.setattr(SDXLDriver, "load_text_encoder", lambda self, path, device: tiny_encoders(device))
    folder = tmp_path / "training images"
    folder.mkdir()
    Image.new("RGB", (64, 64), "green").save(folder / "photo.png")
    (folder / "photo.txt").write_text("a green square")
    cfg = tmp_path / "test.toml"
    cfg.write_text('[general]\nresolution = [64, 64]\ncaption_extension = ".txt"\nbatch_size = 1\n'
                   f'[[datasets]]\nimage_directory = "{folder.as_posix()}"\n'
                   f'cache_directory = "{(tmp_path / "cache").as_posix()}"\n')
    for stage in ("latents", "text"):
        monkeypatch.setattr(sys, "argv", ["cache", "--family", "sdxl", "--stage", stage,
                                          "--model", "tiny", "--dataset_config", str(cfg)])
        cache.main()
    out = tmp_path / "out"
    options = {
        "network_dim": 2, "network_alpha": 1, "optimizer_type": "adamw", "save_state": True,
        "save_state_on_train_end": True, "ema_decay": 0.98, "validation_loss": True,
        "validation_timesteps": 1, "validation_images": 1, "te_path": "tiny", "vae_path": "tiny",
        "sample_prompts": ["green"], "sample_negative": "red", "sample_every_n_epochs": 1,
        "sample_width": 64, "sample_height": 64, "sample_steps": 2,
    }
    if metal:
        options.update(precision="auto", blocks_to_swap=-1)
    for epoch in (1, 2):
        displayed.clear()
        train.train_family("sdxl", "tiny", str(cfg), str(out), "test", max_train_epochs=epoch, **options)
        if metal:
            # One step per epoch. Even the first progress update must show that step's loss.
            entries = [json.loads(line) for line in (out / ".fizgig_loss_test.jsonl").read_text().splitlines()]
            loss = next(e["l"] for e in entries if e["s"] == epoch and "l" in e)
            assert float(displayed[0]) == pytest.approx(loss, abs=0.000051)
        state = out / f"test-{epoch:06d}-state"
        options["resume_state_dir"] = str(state)
        assert json.loads((state / "training_state.json").read_text())["global_step"] == epoch
        assert list((out / "sample").glob(f"test_e{epoch:06d}_*.png"))
        result = load_file(out / "test.safetensors")
        assert any(v.any() for k, v in result.items() if k.endswith("lora_up.weight"))
        assert all(torch.isfinite(v).all() for v in result.values())
