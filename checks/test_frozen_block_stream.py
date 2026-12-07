import copy
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from fizgig.training.frozen_block_stream import FrozenBlockStream


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        self.gradient_checkpointing = True

    def inner(self, x, *, gain=1.):
        return x + self.linear(x).tanh() * gain

    def forward(self, x, *, gain=1.):
        if self.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(self.inner, x, gain=gain, use_reentrant=False)
        return self.inner(x, gain=gain)


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 2, bias=False)
        self.b = nn.Linear(2, base.out_features, bias=False)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(8) for _ in range(5)])
        self.requires_grad_(False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x, gain=.7)
        return x


def attach(model):
    for block in model.blocks:
        block.linear = Adapter(block.linear)


@pytest.mark.parametrize("outer_gc", [False, True])
def test_two_live_forward_graphs_and_adapter_gradients(outer_gc):
    torch.manual_seed(7)
    reference = Model()
    streamed = copy.deepcopy(reference)
    stream = FrozenBlockStream(streamed, streamed.blocks, 3, "cpu")
    before = {k: v.clone() for k,v in streamed.state_dict().items()}
    torch.manual_seed(4)
    attach(reference)
    torch.manual_seed(4)
    attach(streamed)
    assert set(reference.state_dict()) == set(streamed.state_dict())
    masters = [(m, m.weight, m.weight.clone()) for m in stream.modules]
    for model in (reference, streamed):
        for block in model.blocks:
            block.gradient_checkpointing = outer_gc
    def run(model):
        xs = [torch.randn(n,8, generator=torch.Generator().manual_seed(n)).requires_grad_() for n in (1,4)]
        ys = [model(x) for x in xs]
        sum(y.square().mean() for y in ys).backward()
        return ys, [x.grad for x in xs], {k:p.grad for k,p in model.named_parameters() if p.requires_grad}
    a, b = run(reference), run(streamed)
    for x,y in zip(a[0]+a[1]+list(a[2].values()), b[0]+b[1]+list(b[2].values())):
        torch.testing.assert_close(x,y, rtol=1e-5, atol=1e-6)
    for m,w,value in masters:
        assert m.weight is w and m.weight.device.type == "cpu"
        torch.testing.assert_close(w,value)
    stream.forward_only = True
    with torch.no_grad():
        torch.testing.assert_close(streamed(torch.ones(2,8)), reference(torch.ones(2,8)))
    stream.place("cpu")
    stream.forward_only = False
    assert all(m.weight is w for m,w,_ in masters)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))])
def test_device_placement_and_repeated_updates(device):
    torch.manual_seed(2)
    reference = Model()
    streamed = copy.deepcopy(reference)
    stream = FrozenBlockStream(streamed, streamed.blocks, 2, device)
    reference.to(device)
    torch.manual_seed(5)
    attach(reference)
    torch.manual_seed(5)
    attach(streamed)
    # Move adapters and resident tensors without moving master weights.
    reference.to(device)
    stream.place(device)
    opts = [torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.01) for m in (reference,streamed)]
    for step in range(3):
        x = torch.randn(4,8, generator=torch.Generator().manual_seed(step)).to(device)
        a,b = reference(x),streamed(x)
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        for y,opt in zip((a,b),opts):
            opt.zero_grad()
            y.square().mean().backward()
            opt.step()
    assert all(m.weight.device.type=="cpu" and m.weight.grad is None for m in stream.modules)


def test_failure_restores_master_and_native_checkpoint_flag():
    model = Model()
    def fail(x, **kw):
        raise ValueError("test failure")
    block=model.blocks[-1]
    block.forward=fail
    stream=FrozenBlockStream(model,model.blocks,1,"cpu")
    masters=[(m,m.weight) for m in stream.modules]
    with pytest.raises(ValueError,match="test failure"):
        model(torch.ones(1,8))
    assert block.gradient_checkpointing is True
    assert all(m.weight is w for m,w in masters)
