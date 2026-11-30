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
    for name in ("lora.safetensors", "optimizer.pt"):
        with open(os.path.join(path, name), "wb") as f:
            f.write(b"test payload")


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
    entry = {}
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
