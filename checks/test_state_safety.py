import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fizgig.training.state_safety import staged_state, parameter_identity
from fizgig.training.epoch_safety import StateRestorationError


def write_state(path, value):
    with open(os.path.join(path, "training_state.json"), "w") as f:
        json.dump({"value": value, "epoch": 1}, f)
    from safetensors.torch import save_file
    save_file({"weight": torch.tensor([float(value)])}, os.path.join(path, "lora.safetensors"))
    torch.save({"state": {}, "param_groups": []}, os.path.join(path, "optimizer.pt"))
    torch.save({"torch": torch.get_rng_state()}, os.path.join(path, "rng.pt"))


def test_staging_write_failure_preserves_previous(tmp_path):
    dst = str(tmp_path / "run-000001-state")
    with staged_state(dst) as stage:
        write_state(stage, 1)
    with pytest.raises(OSError):
        with staged_state(dst) as stage:
            write_state(stage, 2)
            raise OSError("disk full")
    assert json.load(open(os.path.join(dst, "training_state.json"))) == {"value": 1, "epoch": 1}
    with staged_state(dst) as stage:
        write_state(stage, 3)
    assert json.load(open(os.path.join(dst, "training_state.json"))) == {"value": 3, "epoch": 1}


def test_publication_rename_failure_restores_previous(tmp_path):
    dst = str(tmp_path / "run-000001-state")
    with staged_state(dst) as stage:
        write_state(stage, 1)
    replace = os.replace
    def fail(src, dest):
        if os.path.basename(src).startswith(".fizgig-state-") and dest == dst:
            raise OSError("rename failure")
        return replace(src, dest)
    with patch("os.replace", fail), pytest.raises(OSError):
        with staged_state(dst) as stage:
            write_state(stage, 2)
    assert json.load(open(os.path.join(dst, "training_state.json"))) == {"value": 1, "epoch": 1}


def test_identity_distinguishes_same_shape_parameter_order():
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    a = torch.optim.SGD(net.parameters(), lr=.1)
    b = torch.optim.SGD(list(reversed(list(net.parameters()))), lr=.1)
    ia, ib = parameter_identity(net, a), parameter_identity(net, b)
    assert ia["adapter"] == ib["adapter"] and ia["groups"] != ib["groups"]


@pytest.mark.parametrize("draws", [1, 7, 19])
def test_private_generator_checkpoint_continuation(tmp_path, draws):
    from fizgig.families.train import _save_state, _load_state
    from safetensors.torch import save_file, load_file
    class Net(torch.nn.Linear):
        def save(self, path, dtype):
            save_file({k: v.detach().to(dtype).contiguous() for k, v in self.state_dict().items()}, path)
        def load_trainable(self, path):
            self.load_state_dict(load_file(path))
            return 1
    net = Net(4, 4)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    gen = torch.Generator().manual_seed(42)
    for _ in range(draws):
        loss = net(torch.randn(2, 4, generator=gen)).square().mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
    path = _save_state(str(tmp_path), "test", net, opt, epoch=1, global_step=draws,
                       arch_id="test", training_generator=gen)
    expected = torch.randn(4, 4, generator=gen)
    other = Net(4, 4)
    other_opt = torch.optim.AdamW(other.parameters(), lr=.001)
    _, _, meta = _load_state(path, other, other_opt, "cpu", "test")
    restored = torch.Generator().manual_seed(43)
    restored.set_state(meta["_training_generator_state"])
    actual = torch.randn(4, 4, generator=restored)
    assert torch.equal(expected, actual)
    for model, optimizer, inp in ((net, opt, expected), (other, other_opt, actual)):
        model(inp).square().mean().backward()
        optimizer.step()
    for p, q in zip(net.parameters(), other.parameters()):
        assert torch.equal(p, q)


def test_ring_uncertain_transfer_fails_closed():
    from fizgig.krea2.offloading import LoRAStreamOffloader
    off = LoRAStreamOffloader.__new__(LoRAStreamOffloader)
    off.epoch_ring_poisoned = False
    off.stream_idx = [0, 1]
    off.in_slot = [0]
    off.ring_flat = [torch.zeros(8, dtype=torch.uint8)]
    off.cpu_flat = {1: torch.ones(8, dtype=torch.uint8)}
    off.cpu_master = {0: []}
    off.ring_param = [[]]
    off.free_event = [None]
    off._bind = lambda *args: None
    def broken(key, dst, src, event):
        dst.copy_(src)
        raise RuntimeError("injected DMA error")
    off.copier = SimpleNamespace(submit=broken)
    with pytest.raises(RuntimeError, match="injected DMA error"):
        off._load(1, 0)
    assert off.epoch_ring_poisoned and off.in_slot == [None]
    with pytest.raises(StateRestorationError, match="ownership uncertain"):
        off._load(0, 0)
    with pytest.raises(StateRestorationError, match="ownership uncertain"):
        off.fence_epoch_ring()


@pytest.mark.parametrize("shape", [(7,), (5, 9), (2, 3, 7)])
@pytest.mark.parametrize("beta1", [None, .9])
def test_adafactor_state_layout(shape, beta1):
    from transformers.optimization import Adafactor
    from fizgig.training.state_safety import validate_optimizer_layout
    p = torch.nn.Parameter(torch.ones(shape))
    opt = Adafactor([p], lr=.01, relative_step=False, scale_parameter=False, beta1=beta1)
    p.grad = torch.ones_like(p)
    opt.step()
    sd = opt.state_dict()
    validate_optimizer_layout(opt, sd)
    opt.load_state_dict(sd)
    key = "exp_avg_sq_row" if len(shape) >= 2 else "exp_avg_sq"
    sd["state"][0][key] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Adafactor state shape"):
        validate_optimizer_layout(opt, sd)


@pytest.mark.parametrize("name", ["AdamW8bit", "PagedAdamW8bit", "AdEMAMix8bit",
                                  "PagedAdEMAMix8bit", "Lion8bit"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_bnb_schema_cpu(name, dtype):
    # Layout fixtures from the pinned backend, not CUDA optimizer execution.
    from fizgig.training.state_safety import _validate_bnb_layout
    p = torch.nn.Parameter(torch.zeros(32, 129))
    entry = {"step": 0}
    for j in range(1, 2 if name == "Lion8bit" else 3):
        prefix = (2,) if "AdEMAMix" in name and j == 1 else ()
        entry[f"state{j}"] = torch.zeros((*prefix, *p.shape), dtype=dtype)
        if dtype == torch.uint8:
            entry[f"qmap{j}"] = torch.zeros(256)
            entry[f"absmax{j}"] = torch.ones((*prefix, (p.numel()+255)//256))
    _validate_bnb_layout(name, {0: p}, {0: entry}, 256)
    if dtype == torch.uint8:
        entry["absmax1"] = entry["absmax1"][..., :-1]
        with pytest.raises(RuntimeError, match="block count"):
            _validate_bnb_layout(name, {0: p}, {0: entry}, 256)
    else:
        entry["state1"] = torch.zeros(2)
        with pytest.raises(RuntimeError, match="shape/dtype"):
            _validate_bnb_layout(name, {0: p}, {0: entry}, 256)


def test_global_rng_weights_only_roundtrip(tmp_path):
    import random
    import numpy as np
    from fizgig.training.state_safety import capture_global_rng, restore_global_rng
    original = capture_global_rng()
    try:
        random.seed(42)
        np.random.seed(43)
        torch.manual_seed(44)
        saved = capture_global_rng()
        expected = (random.random(), np.random.rand(4), torch.rand(4))
        path = tmp_path / "rng.pt"
        torch.save(saved, path)
        restore_global_rng(torch.load(path, weights_only=True))
        actual = (random.random(), np.random.rand(4), torch.rand(4))
        assert actual[0] == expected[0]
        assert np.array_equal(actual[1], expected[1])
        assert torch.equal(actual[2], expected[2])
    finally:
        restore_global_rng(original)


@pytest.mark.parametrize("kind", ["constant", "constant_with_warmup", "linear", "cosine",
                                  "cosine_with_restarts", "polynomial"])
@pytest.mark.parametrize("count", [2, 4, 7])
def test_scheduler_next_update_resume(kind, count):
    from fizgig.families.train import _step_scheduler
    from fizgig.training.state_safety import resume_scheduler_steps
    p = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.SGD([p], lr=.01, momentum=.9)
    sched = _step_scheduler(opt, kind, 3, 12, cycles=2, power=2)
    for _ in range(count):
        p.grad = torch.ones_like(p)
        opt.step()
        sched.step()
    q = torch.nn.Parameter(p.detach().clone())
    other = torch.optim.SGD([q], lr=.01, momentum=.9)
    import copy
    other.load_state_dict(copy.deepcopy(opt.state_dict()))
    restored = _step_scheduler(other, kind, 3, 12, cycles=2, power=2)
    n = resume_scheduler_steps({"scheduler_steps": sched.last_epoch, "gradient_accumulation_steps": 3},
        start_epoch=1, global_step=11, updates_per_epoch=4, accum=3, mid=None, same_batch=True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(n):
            restored.step()
    assert restored.last_epoch == sched.last_epoch
    assert other.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
    for param, optimizer, schedule in ((p, opt, sched), (q, other, restored)):
        param.grad = torch.ones_like(param)
        optimizer.step()
        schedule.step()
    assert torch.equal(p, q)
    assert other.param_groups[0]["lr"] == opt.param_groups[0]["lr"]


def test_scheduler_changed_accum_ignores_saved_old_position():
    from fizgig.training.state_safety import resume_scheduler_steps
    assert resume_scheduler_steps({"gradient_accumulation_steps": 2, "scheduler_steps": 19},
        start_epoch=2, global_step=25, updates_per_epoch=4, accum=3,
        mid={"steps": 5, "scheduler_steps": 19}, same_batch=True) == 10

def test_selective_anchor_checkpoint_payload_roundtrip(tmp_path):
    from fizgig.families.train import _save_state, _load_state
    from safetensors.torch import save_file, load_file

    class Net(torch.nn.Linear):
        def save(self, path, dtype):
            save_file({k: v.detach().to(dtype).contiguous() for k, v in self.state_dict().items()}, path)
        def load_trainable(self, path):
            self.load_state_dict(load_file(path))
            return 1

    net = Net(4, 4)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    anchors = {"0": torch.arange(16, dtype=torch.float32)}
    state = {"version": 2, "anchors": anchors, "optimizer_steps": 3}
    path = _save_state(str(tmp_path), "selector", net, opt, epoch=1, global_step=3,
                       arch_id="test", extra={"selective_global_replay": state})
    with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["selective_global_replay"] == {"version": 2, "optimizer_steps": 3}
    assert "anchors" in state
    other = Net(4, 4)
    other_opt = torch.optim.AdamW(other.parameters(), lr=.001)
    _, _, loaded = _load_state(path, other, other_opt, "cpu", "test")
    assert torch.equal(loaded["selective_global_replay"]["anchors"]["0"], anchors["0"])



@pytest.mark.parametrize("mid_epoch", [False, True])
def test_refined_int4_sealed_checkpoint_roundtrip(tmp_path, mid_epoch):
    """Ordinary trainer disk state preserves the selected base and next update on CPU."""
    from fizgig.families.train import _save_state, _load_state
    from fizgig.krea2.refined_int4_archive import (
        qualification_recipe, require_resume_base, resolve_saved_base,
    )
    from safetensors.torch import save_file, load_file

    class Net(torch.nn.Linear):
        def save(self, path, dtype):
            save_file({k: v.detach().to(dtype).contiguous()
                       for k, v in self.state_dict().items()}, path)
        def load_trainable(self, path):
            self.load_state_dict(load_file(path))
            return 1

    base = qualification_recipe(
        family="krea2", precision="refined_int4", archive_path="locked.safetensors",
        global_replay=True, selective=False, optimizer="muon_me", swap=26,
        auto_batch=False, auto_reclaim=False)
    resolved = {"precision": "refined_int4", "swap": 26,
                "requested_precision": "refined_int4", "requested_swap": 26}
    # Generic optimizer state fixture, not a packed CUDA or optimizer qualification.
    net = Net(4, 4)
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.9)
    def update(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(2, 4)).square().mean().backward()
        optimizer.step()
    update(net, opt)
    extra = {"refined_int4_base": base, "resolved_krea2_base": resolved}
    if mid_epoch:
        extra["mid_epoch"] = {"steps": 1}
    path = _save_state(str(tmp_path), "refined", net, opt, epoch=1,
                       global_step=3, arch_id="test-refined-int4", extra=extra,
                       folder_epoch=2 if mid_epoch else None)
    with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
        header = json.load(f)
    assert resolve_saved_base("auto", -1, header["resolved_krea2_base"]) == ("refined_int4", 26)
    require_resume_base(header["refined_int4_base"], base)
    with pytest.raises(ValueError, match="saved Krea2 precision"):
        resolve_saved_base("int8", 26, header["resolved_krea2_base"])
    with pytest.raises(RuntimeError, match="base identity differs"):
        require_resume_base(header["refined_int4_base"], None)
    with pytest.raises(RuntimeError, match="base identity differs"):
        require_resume_base(header["refined_int4_base"], dict(base, archive_sha256="0"*64))
    other = Net(4, 4)
    other_opt = torch.optim.SGD(other.parameters(), lr=.01, momentum=.9)
    epoch, step, meta = _load_state(path, other, other_opt, "cpu", "test-refined-int4")
    assert (epoch, step) == (1, 3)
    assert meta["refined_int4_base"] == base and meta["resolved_krea2_base"] == resolved
    assert meta.get("mid_epoch") == extra.get("mid_epoch")
    for p, q in zip(net.parameters(), other.parameters()):
        assert torch.equal(p, q)
    update(net, opt)
    update(other, other_opt)
    for p, q in zip(net.parameters(), other.parameters()):
        assert torch.equal(p, q)


def test_history_shared_directory_inventory_preserves_resume_validation(tmp_path, monkeypatch):
    import time
    from fizgig.families import launch
    from fizgig.web import server

    for name in ("first", "second"):
        dst = str(tmp_path / (name + "-000001-state"))
        with staged_state(dst) as stage:
            write_state(stage, 1)
    first = str(tmp_path / "first-000001-state")
    os.replace(first, first + ".previous")
    (tmp_path / "first-000002-state").mkdir()  # incomplete newer state is not resumable
    (tmp_path / "first-000003.safetensors").touch()
    names = os.listdir(tmp_path)
    assert launch.latest_state(str(tmp_path), "first", entries=names) == launch.latest_state(str(tmp_path), "first")
    assert launch.latest_state(str(tmp_path), "first", entries=names) == first + ".previous"
    assert launch.latest_state(str(tmp_path), "first", time.time() + 100, entries=names) == ""
    assert launch.latest_ft_checkpoint(str(tmp_path), "first", entries=names) == launch.latest_ft_checkpoint(str(tmp_path), "first")

    monkeypatch.setattr(server, "get_family", lambda _: SimpleNamespace(finetune=False))
    real_listdir = os.listdir
    scans = []
    def listdir(folder):
        if os.fspath(folder) == str(tmp_path):
            scans.append(folder)
        return real_listdir(folder)
    monkeypatch.setattr(os, "listdir", listdir)
    def rec(name):
        return dict(source="web", result="finished", family="krea2", lora=name,
                    output_dir=str(tmp_path), values={"MAX_TRAIN_EPOCHS": "3"})
    listings = {}
    assert server._continue_point(rec("first"), directory_entries=listings)["path"] == first + ".previous"
    assert server._continue_point(rec("second"), directory_entries=listings)["done"] == 1
    assert len(scans) == 1
    # The action itself must ignore the preview snapshot and see newly saved state.
    dst = str(tmp_path / "first-000003-state")
    with staged_state(dst) as stage:
        write_state(stage, 3)
    assert server._continue_point(rec("first"))["path"] == dst


def test_history_image_loss_owner_stat_once_and_missing_log(tmp_path, monkeypatch):
    import time
    from fizgig.web import image_loss

    log = tmp_path / image_loss.LOG
    log.parent.mkdir()
    log.write_text("")
    now = time.time()
    os.utime(log, (now, now))
    runs = [dict(id=str(i), output_dir=str(tmp_path), started_at=now - 200 + i)
            for i in range(200)]
    runs += [dict(id="future", output_dir=str(tmp_path), started_at=now + 100),
             dict(id="missing", output_dir=str(tmp_path / "missing"), started_at=now)]
    real_stat = os.stat
    paths = []
    def counted(path, *a, **k):
        if os.fspath(path) == str(log):
            paths.append(path)
        return real_stat(path, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(os, "stat", counted)
        assert image_loss.owner_runs(runs) == {"199": True}
    assert len(paths) == 1
    log.unlink()
    assert image_loss.owner_runs(runs) == {}
