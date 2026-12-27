"""Corrected expectations adapted from Astra's independent 9ec0def reproductions."""
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from safetensors.torch import load_file, save_file
from fizgig.families import cache, launch, train
from fizgig.families.lora import FamilyLoRA, TRAINABLE
from fizgig.training.epoch_safety import StateRestorationError
from fizgig.training.muon_me import MuonME
from fizgig.training.numerical_safety import NumericalError
from fizgig.training.state_safety import staged_state
from fizgig.training.train_utils import prune_state_dirs

def adapter(alpha=2):
    model = torch.nn.ModuleDict({name: torch.nn.Linear(4, 4) for name in ("left", "right")})
    model.requires_grad_(False)
    fmt = SimpleNamespace(file_prefix="", kohya=False, down="down", up="up",
                          alpha_key="{prefix}.alpha", save_fused=False)
    driver = SimpleNamespace(description=SimpleNamespace(lora=fmt),
                             lora_target_names=lambda _: ("left", "right"))
    result = FamilyLoRA(model, driver)
    result.add_trainable(2, alpha)
    return result

def state(root, net, opt, epoch=1):
    return Path(train._save_state(os.fspath(root), "test", net, opt, epoch=epoch,
                                 global_step=epoch, arch_id="test"))

def test_missing_adapter_rejected(tmp_path):
    net = adapter()
    opt = MuonME(net.parameters())
    dst = state(tmp_path, net, opt)
    path = dst / "lora.safetensors"
    sd = {k: v for k, v in load_file(path).items() if not k.startswith("right.")}
    save_file(sd, path)
    from fizgig.training.state_safety import seal_state
    seal_state(dst)
    with pytest.raises(RuntimeError, match="payload keys"):
        train._load_state(dst, net, opt, "cpu", "test")

def test_alpha_change_rejected(tmp_path):
    original = adapter()
    dst = state(tmp_path, original, MuonME(original.parameters()))
    net = adapter(alpha=6)
    with pytest.raises(RuntimeError, match="alpha mismatch"):
        train._load_state(dst, net, MuonME(net.parameters()), "cpu", "test")

@pytest.mark.parametrize("problem", ["scalar", "shape"])
def test_invalid_optimizer_rejected(tmp_path, problem):
    net = adapter()
    opt = MuonME(net.parameters())
    dst = state(tmp_path, net, opt)
    path = dst / "optimizer.pt"
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if problem == "scalar":
        sd["param_groups"][0]["momentum"] = float("nan")
    else:
        sd["state"][0] = {"momentum_buffer": torch.zeros(1, 1)}
    torch.save(sd, path)
    from fizgig.training.state_safety import seal_state
    seal_state(dst)
    with pytest.raises(RuntimeError, match="scalar|momentum shape"):
        train._load_state(dst, net, opt, "cpu", "test")

def test_previous_discovered_and_incomplete_not_pruned(tmp_path):
    net = adapter()
    opt = MuonME(net.parameters())
    old = state(tmp_path, net, opt)
    dst = state(tmp_path, net, opt, epoch=2)
    prev = Path(str(dst) + ".previous")
    dst.rename(prev)
    assert Path(launch.latest_state(str(tmp_path), "test")) == prev
    dst.mkdir()
    (dst / "training_state.json").write_text("{}")
    with pytest.raises(OSError):
        with staged_state(str(dst)):
            raise OSError(errno.ENOSPC, "disk full")
    assert (dst / "optimizer.pt").exists()
    incomplete = tmp_path / "test-000003-state"
    incomplete.mkdir()
    prune_state_dirs(str(tmp_path), "test", 1)
    assert dst.exists() and incomplete.exists()

def test_incomplete_newer_never_displaces_healthy(tmp_path):
    net = adapter()
    dst = state(tmp_path, net, MuonME(net.parameters()))
    (tmp_path / "test-000002-state").mkdir()
    prune_state_dirs(str(tmp_path), "test", 1)
    assert dst.exists()

def test_nonfinite_aux_rejected(tmp_path):
    model = tmp_path / "encoder"
    model.write_bytes(b"encoder")
    stamp = cache.encoder_stamp(model, strict=True)
    path = tmp_path / "uncond.safetensors"
    save_file({"cond__hidden_states": torch.full((3, 4), float("nan"))}, path,
              metadata={"caption1": "", "architecture": "krea2drv", "text_encoder": stamp})
    assert not cache.cond_file_matches(path, "", encoder=stamp)
    with pytest.raises(NumericalError):
        train._load_dop_cond(path)

def test_atomic_cache_write_preserves_payload(tmp_path, monkeypatch):
    from fizgig.dataset import compact_text
    import safetensors.torch
    path = tmp_path / "image_krea2drv_te.safetensors"
    expected = {"cond__hidden_states": torch.ones(3, 4)}
    compact_text.save(expected, path, compact_it=False)
    before = path.read_bytes()
    def interrupted(_tensors, dest, metadata):
        Path(dest).write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "disk full")
    monkeypatch.setattr(safetensors.torch, "save_file", interrupted)
    with pytest.raises(OSError):
        compact_text.save(expected, path, compact_it=False)
    assert path.read_bytes() == before

def test_live_prompt_partial_park_is_fatal():
    def park(*_):
        raise OSError("partial park")
    driver = SimpleNamespace(park_for=park)
    with pytest.raises(StateRestorationError):
        train._encode_override(driver, None, ["prompt"], object(), "cpu")

def test_preview_cleanup_still_unparks(tmp_path, monkeypatch):
    events = []
    def empty_cache(device):
        assert torch.device(device).type == "cpu"
        events.append("cache")
        if events.count("cache") == 2:
            raise RuntimeError("cleanup failed")
    def load(*_, **_kw):
        raise ValueError("render setup failed")
    driver = SimpleNamespace(park_for_preview=lambda *_: "token",
                             load_preview_checkpoint=load,
                             unpark_after_preview=lambda *_: events.append("unpark"))
    preview = train._CheckpointPreviews(driver, "checkpoint", "cpu", cache_mode="off")
    preview._lora_file = str(tmp_path / "preview.safetensors")
    monkeypatch.setattr(train, "empty_device_cache", empty_cache)
    with pytest.raises(StateRestorationError):
        preview.render(object(), SimpleNamespace(save=lambda *a, **kw: None), None, None)
    assert "unpark" in events

def test_maps_restore_error_propagates(tmp_path, monkeypatch):
    from fizgig.training.epoch_safety import TransactionalEMA
    from fizgig.training.train_maps import TrainingMaps
    model = torch.nn.Linear(2, 2)
    ema = TransactionalEMA(model, .98)
    def failed_restore():
        raise StateRestorationError("EMA restore failed")
    def fail_body(*_):
        raise OSError("map body")
    calls = []
    monkeypatch.setattr(ema, "swap_out", failed_restore)
    driver = SimpleNamespace(block_swap_mode=lambda _d, inference: calls.append(inference),
                             batch_cond=fail_body)
    maps = object.__new__(TrainingMaps)
    maps.failed = False
    maps.keys = ["item"]
    maps.batches = {"item": {"latents": torch.ones((1, 1))}}
    maps.dir = tmp_path
    with pytest.raises(StateRestorationError):
        maps.capture(1, driver, model, None, "cpu", swapped=True, ema=ema)
    assert calls == [True, False]


@pytest.mark.parametrize("after_install", [False, True])
def test_process_kill_between_checkpoint_renames(tmp_path, after_install):
    import subprocess
    import sys
    net = adapter()
    opt = MuonME(net.parameters())
    state(tmp_path, net, opt)
    dst = state(tmp_path, net, opt, epoch=2)
    child = """
import os, shutil, sys
sys.path.insert(0, sys.argv[2])
from fizgig.training.state_safety import staged_state
dst = sys.argv[1]
replace = os.replace
def stop_at_install(src, target):
    if target == dst and os.path.basename(src).startswith('.fizgig-state-'):
        if sys.argv[3] == "after":
            replace(src, target)
        os._exit(86)
    return replace(src, target)
os.replace = stop_at_install
with staged_state(dst) as stage:
    for name in ('training_state.json', 'lora.safetensors', 'optimizer.pt', 'rng.pt'):
        shutil.copyfile(os.path.join(dst, name), os.path.join(stage, name))
"""
    src = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", child, str(dst), src,
                           "after" if after_install else "before"], check=False)
    assert proc.returncode == 86 and dst.exists() == after_install
    prev = Path(str(dst) + ".previous")
    assert (prev / "optimizer.pt").exists()
    resolved = dst if after_install else prev
    assert Path(launch.latest_state(str(tmp_path), "test")) == resolved
    train._load_state(resolved, net, opt, "cpu", "test")
    prune_state_dirs(str(tmp_path), "test", 1)
    assert resolved.exists()


def test_sol_corrupt_newest_does_not_prune_last_good(tmp_path):
    net = adapter()
    opt = torch.optim.AdamW(net.parameters())
    previous = state(tmp_path, net, opt)
    newest = state(tmp_path, net, opt, epoch=2)
    path = newest / "optimizer.pt"
    path.write_bytes(path.read_bytes()[:24])
    assert Path(launch.latest_state(str(tmp_path), "test")) == previous
    prune_state_dirs(str(tmp_path), "test", 1)
    assert previous.exists() and newest.exists()
    train._load_state(previous, net, opt, "cpu", "test")


def test_sol_corrupt_canonical_preserves_backup_on_disk_full(tmp_path):
    import shutil
    net = adapter()
    opt = torch.optim.AdamW(net.parameters())
    current = state(tmp_path, net, opt)
    backup = Path(str(current) + ".previous")
    shutil.copytree(current, backup)
    (current / "lora.safetensors").write_bytes(b"truncated")
    assert Path(launch.latest_state(str(tmp_path), "test")) == backup
    with pytest.raises(OSError):
        with staged_state(str(current)):
            raise OSError(errno.ENOSPC, "injected disk full")
    train._load_state(current, net, opt, "cpu", "test")


def test_sol_history_continue_backup(tmp_path):
    from fizgig.web.server import _continue_point
    net = adapter()
    path = state(tmp_path, net, torch.optim.AdamW(net.parameters()))
    backup = Path(str(path) + ".previous")
    path.rename(backup)
    rec = {"source": "web", "result": "stopped", "family": "krea2", "lora": "test",
           "output_dir": str(tmp_path), "values": {"MAX_TRAIN_EPOCHS": "3"}}
    assert Path(_continue_point(rec)["path"]) == backup


@pytest.fixture
def isolated_bnb_manager(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    assert bnb.__version__ == "0.50.2"
    # 0.50.2 retains integer parameter IDs and group/index overrides in a
    # process-wide manager. A freed tensor's ID can be reused in another
    # parametrized case. Swap the singleton for this test only; pytest
    # restores the previous instance (including its configuration) on exit.
    manager_type = bnb.optim.GlobalOptimManager
    monkeypatch.setattr(manager_type, "_instance", None)
    return bnb


def test_sol_bnb_manager_isolation_restores_previous_instance(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    assert bnb.__version__ == "0.50.2"
    manager_type = bnb.optim.GlobalOptimManager
    monkeypatch.setattr(manager_type, "_instance", None)
    previous = manager_type.get_instance()
    p = torch.nn.Parameter(torch.zeros(2, 4))
    previous.override_config(p, "min_8bit_size", 0)
    previous.register_parameters([p])
    assert previous.pid2config[id(p)]["min_8bit_size"] == 0
    assert previous.index2config[(0, 0)]["min_8bit_size"] == 0
    with monkeypatch.context() as isolated:
        isolated.setattr(manager_type, "_instance", None)
        fresh = manager_type.get_instance()
        assert fresh is not previous
        assert fresh.pid2config == {} and fresh.index2config == {}
        opt = bnb.optim.AdamW8bit([p])
        assert opt.mng is fresh
        opt.init_state(opt.param_groups[0], p, 0, 0)
        assert opt.state[p]["state1"].dtype == torch.float32
    assert manager_type.get_instance() is previous
    assert previous.pid2config[id(p)]["min_8bit_size"] == 0
    assert previous.index2config[(0, 0)]["min_8bit_size"] == 0


@pytest.mark.parametrize("class_name", ["AdamW8bit", "PagedAdamW8bit", "AdEMAMix8bit",
                                       "PagedAdEMAMix8bit", "Lion8bit"])
def test_sol_native_bnb_serialization_roundtrip(tmp_path, class_name, isolated_bnb_manager):
    bnb = isolated_bnb_manager
    net = adapter()
    params = net.parameters()
    cls = getattr(bnb.optim, class_name)
    opt = cls(params)
    assert opt.mng.pid2config == {} and opt.mng.index2config == {}
    opt.mng.override_config(params[1], "min_8bit_size", 0)
    opt.check_overrides()
    for i, p in enumerate(params):
        opt.init_state(opt.param_groups[0], p, 0, i)
    sd = opt.state_dict()
    key = "__bnb_optimizer_quant_state__"
    assert sd["state"][0][key]["state1"].dtype == torch.float32
    assert sd["state"][1][key]["state1"].dtype == torch.uint8
    path = state(tmp_path, net, opt)
    twin = adapter()
    restored = cls(twin.parameters())
    train._load_state(path, twin, restored, "cpu", "test")
    assert restored.state[twin.parameters()[1]]["state1"].dtype == torch.uint8
    assert restored.state[twin.parameters()[0]]["state1"].dtype == torch.float32


@pytest.mark.parametrize("alpha,update", [(1, True), (2, False)])
def test_sol_fibo_native_split_checkpoint(tmp_path, alpha, update):
    from fizgig.families.fibo2 import _FIBO2
    from fizgig.fibo2.driver import DIM
    driver = _FIBO2.load_driver()
    attention = torch.nn.ModuleDict({f"to_{part}": torch.nn.Linear(4, DIM) for part in "qkv"})
    model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([torch.nn.ModuleDict({"attention": attention})])})
    model.requires_grad_(False)
    net = FamilyLoRA(model, driver)
    net.add_trainable(2, alpha)
    opt = torch.optim.AdamW(net.parameters())
    if update:
        for p in net.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
    path = state(tmp_path, net, opt)
    original = [p.detach().clone() for p in net.parameters()]
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    train._load_state(path, net, opt, "cpu", "test")
    assert all(torch.equal(a, b) for a, b in zip(original, net.parameters()))


@pytest.mark.parametrize("kind", ["missing_step", "negative_variance"])
@pytest.mark.parametrize("optimizer", ["adamw", "adafactor"])
def test_sol_semantic_optimizer_rejects_before_weights_change(tmp_path, optimizer, kind):
    from fizgig.training.state_safety import seal_state
    if optimizer == "adafactor":
        from transformers.optimization import Adafactor
        make = lambda net: Adafactor(net.parameters(), lr=.001, relative_step=False, scale_parameter=False)
        variance = "exp_avg_sq_col"
    else:
        make = lambda net: torch.optim.AdamW(net.parameters(), lr=.001)
        variance = "exp_avg_sq"
    net = adapter()
    opt = make(net)
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    path = state(tmp_path, net, opt)
    sd = torch.load(path / "optimizer.pt", weights_only=True)
    entry = next(iter(sd["state"].values()))
    if kind == "missing_step":
        if optimizer == "adafactor":
            entry["step"] = -3
        else:
            del entry["step"]
    else:
        entry[variance].fill_(-100)
    torch.save(sd, path / "optimizer.pt")
    seal_state(path)
    twin = adapter()
    restored = make(twin)
    before = [p.detach().clone() for p in twin.parameters()]
    with pytest.raises(RuntimeError, match="scalar|counter|variance"):
        train._load_state(path, twin, restored, "cpu", "test")
    assert all(torch.equal(a, b) for a, b in zip(before, twin.parameters()))
    assert not restored.state


def test_sol_map_multiplier_restore_is_fatal(tmp_path):
    from fizgig.training.train_maps import TrainingMaps
    class Net:
        multiplier = 1.0
        def set_trainable_multiplier(self, m):
            if m == 1.0:
                raise RuntimeError("injected failed multiplier restoration")
            self.multiplier = m
    maps = TrainingMaps(tmp_path, "audit", [])
    maps.keys = ["picture"]
    maps.batches = {"picture": {"latents": torch.ones(1, 1, 4, 4)}}
    maps.ts = (.5,)
    maps.trig = {}
    maps.dir = tmp_path
    driver = SimpleNamespace(batch_cond=lambda *a: {}, noise_latents=lambda lat, *a, **k: lat,
                             map_target=lambda lat, s: lat, predict=lambda dit, s, cond: s)
    net = Net()
    with pytest.raises(StateRestorationError, match="multiplier"):
        maps.capture(1, driver, torch.nn.Identity(), net, "cpu")
    assert net.multiplier == 0.0


def test_sol_live_caption_unpark_is_fatal(tmp_path, monkeypatch):
    from fizgig.families import loss_watch, quant
    placement = {"device": "cuda"}
    def move(_model, device):
        if device == "cuda":
            raise OSError("injected unpark failure")
        placement["device"] = device
    def load_encoder(*_):
        raise ValueError("injected recoverable encoder failure")
    watcher = loss_watch.Watch.__new__(loss_watch.Watch)
    watcher.output_dir, watcher.watch = tmp_path, None
    # Live caption refresh now checks the authoritative source path before
    # parking. Populate the real watcher\'s folder fields in this fixture.
    watcher.folders, watcher.image_dir, watcher.caption_ext = {}, "", ".txt"
    item = SimpleNamespace(item_key="image")
    watcher.group = SimpleNamespace(datasets=[SimpleNamespace(
        batch_manager=SimpleNamespace(buckets={(512, 512): [item]}))])
    watcher.driver = SimpleNamespace(description=SimpleNamespace(), load_text_encoder=load_encoder)
    watcher.auto_recaption, watcher.te_path = False, "unused"
    monkeypatch.setattr(quant, "move", move)
    monkeypatch.setattr(watcher, "_scan_sources", lambda: ({}, {"image": "edited caption"}))
    monkeypatch.setattr(watcher, "_images", lambda *a: None)
    monkeypatch.setattr(watcher, "_admit_new_images", lambda *a: None)
    monkeypatch.setattr(watcher, "_refresh_masks", lambda *a: None)
    monkeypatch.setattr(watcher, "_report_unscheduled_inputs", lambda: None)
    monkeypatch.setattr(watcher, "_owner_dataset", lambda key: None)
    monkeypatch.setattr(loss_watch, "_tag_settings", lambda group: {})
    with pytest.raises(StateRestorationError, match="unpark"):
        watcher.boundary(1, object(), "cuda", parkable=True)
    assert placement["device"] == "cpu"


def test_sol_new_ema_shadow_uses_loaded_raw_factors(tmp_path):
    from fizgig.training.epoch_safety import TransactionalEMA
    original = adapter()
    with torch.no_grad():
        for p in original.parameters():
            p.fill_(3)
    path = state(tmp_path, original, torch.optim.AdamW(original.parameters()))
    net = adapter()
    ema = TransactionalEMA(net, .98)
    train._load_state(path, net, torch.optim.AdamW(net.parameters()), "cpu", "test")
    ema.reset_from_raw()
    ema.swap_in()
    assert all(torch.all(p == 3) for p in net.parameters())
    ema.swap_out()
    assert all(torch.all(p == 3) for p in net.parameters())


def test_sol_manifest_missing_required_file_is_not_legacy(tmp_path):
    from fizgig.training.state_safety import complete_state
    net = adapter()
    path = state(tmp_path, net, torch.optim.AdamW(net.parameters()))
    (path / "state_integrity.json").unlink()
    assert not complete_state(path)


def test_sol_manual_resume_resolves_recovered_backup(tmp_path):
    from fizgig.training.state_safety import resolve_state
    from fizgig.families import checks
    net = adapter()
    path = state(tmp_path, net, torch.optim.AdamW(net.parameters()))
    backup = Path(str(path) + ".previous")
    path.rename(backup)
    assert Path(resolve_state(path)) == backup
    problems = checks.run({"RESUME_TRAINING": str(path), "LORA_OUTPUT_DIR": str(tmp_path)},
                          blocks_swap=0, swap_max=10, arch_label="test", name_error=None)
    assert not any("Resume" in p for p in problems)


def test_sol_same_length_payload_corruption_rejected(tmp_path):
    from fizgig.training.state_safety import complete_state
    net = adapter()
    path = state(tmp_path, net, torch.optim.AdamW(net.parameters()))
    data = path / "optimizer.pt"
    raw = bytearray(data.read_bytes())
    raw[len(raw)//2] ^= 1
    data.write_bytes(raw)
    assert not complete_state(path)


def test_sol_missing_declared_ema_rejected(tmp_path):
    from fizgig.training.epoch_safety import TransactionalEMA
    from fizgig.training.state_safety import complete_state
    net = adapter()
    path = Path(train._save_state(str(tmp_path), "test", net, torch.optim.AdamW(net.parameters()),
                                  epoch=1, global_step=1, arch_id="test", ema=TransactionalEMA(net,.98)))
    (path / "ema.pt").unlink()
    assert not complete_state(path)


@pytest.mark.parametrize("name", ["adamw8bit", "pagedadamw8bit", "ademamix8bit",
    "pagedademamix8bit", "lion8bit", "adafactor", "automagic3", "muon", "muon_me",
    "adamw", "prodigy", "missing_optimizer", "missing_module.MissingOptimizer"])
def test_optimizer_construction_never_substitutes_adamw(monkeypatch, name):
    from fizgig.training import optimizers
    p = torch.nn.Parameter(torch.ones(2, 2))
    def forbidden(*args, **kwargs):
        pytest.fail("optimizer construction must not substitute AdamW")
    if name != "adamw":
        monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    with pytest.raises(ValueError, match="could not create"):
        optimizers.create_optimizer(name, [p], .00045, "unknown_audit_kwarg=123")


def test_native_optimizer_selection_still_works():
    from fizgig.training.optimizers import create_optimizer
    p = torch.nn.Parameter(torch.ones(2, 2))
    opt, label = create_optimizer("adamw", [p], .00045, "fused=False")
    assert isinstance(opt, torch.optim.AdamW) and label.startswith("adamw(")
    p.grad = torch.ones_like(p)
    opt.step()
    assert torch.all(p < 1)


@pytest.mark.parametrize("name, expected", [
    ("polora", {"ns_steps": 7, "weight_decay": .02}),
    ("polaris_me", {"ns_steps": 7, "weight_decay": .02}),
    ("lora_tsd", {"ns_steps": 7, "momentum": .8, "weight_decay": .02}),
])
def test_optimizer_pair_args_survive_legacy_cleanup(name, expected):
    from fizgig.training.optimizer_metadata import strip_muon_args, parse_optimizer_args
    from fizgig.families import form
    from fizgig.families.registry import get
    raw = "ns_steps=7 momentum=0.8 weight_decay=0.02 nesterov=True"
    assert parse_optimizer_args(strip_muon_args(raw, name)) == expected
    values = {**form.DEFAULTS, "OPTIMIZER_TYPE": name, "OPTIMIZER_ARGS": raw}
    result = form.state(get("krea2"), values)
    # The form may return other forced values, but may not discard these arguments.
    assert parse_optimizer_args(result["force"].get("OPTIMIZER_ARGS", raw)) == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_puresoap_factor_dtype_step_and_continuation(dtype):
    import copy
    from fizgig.training.optimizers import create_optimizer
    p = torch.nn.Parameter(torch.ones(4, 4, dtype=dtype))
    args = "max_precond_dim=4 precondition_frequency=2 weight_decay=0.01"
    opt, label = create_optimizer("puresoap", [p], .02, args)
    for i in range(3):
        p.grad = torch.arange(16, dtype=torch.float32).reshape(4, 4).add(i+1).to(dtype)
        opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    other, _ = create_optimizer("puresoap", [q], .02, args)
    other.load_state_dict(copy.deepcopy(opt.state_dict()))
    for i in range(3, 6):
        p.grad = torch.arange(16, dtype=torch.float32).reshape(4, 4).add(i+1).to(dtype)
        q.grad = p.grad.clone()
        opt.step()
        other.step()
        assert torch.equal(p, q) and torch.isfinite(p).all()
    assert p.dtype == dtype and label.startswith("PureSOAP(")
