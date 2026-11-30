"""Reduced actual Krea2 replay compatibility gate, not full trainer qualification."""
import copy
import io
import pytest
import torch
from fizgig.krea2.driver import Krea2Driver
from fizgig.training.optimizers import create_optimizer
from fizgig.training.muon_me import MuonME
from test_krea2_global_replay import _selective_tiny_dit


def setup():
    torch.manual_seed(71)
    dit, net = _selective_tiny_dit(layers=2)
    dit.requires_grad_(False)
    for layer in net.wrapped.values():
        layer.adapters.requires_grad_(True)
    return dit


def params(dit):
    return [p for p in dit.parameters() if p.requires_grad]


def opt(dit, name, budget=None):
    args = "adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5"
    if budget is not None:
        args += f" chunk_memory_mib={budget}"
    return create_optimizer(name, params(dit), .00045, args)[0]


def update(dit, optimizer, step):
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay"})
    assert driver.global_replay and not driver.selective_global_replay
    rng = torch.Generator().manual_seed(100+step)
    latents = torch.randn(1,2,4,4,generator=rng)
    cond = {"hidden_states":torch.randn(1,3,1,16,generator=rng),
            "attention_mask":torch.tensor([[True,True,True]])}
    optimizer.zero_grad(set_to_none=True)
    loss, info = driver.training_loss(dit, latents, cond, rng)
    assert info["block_local_phase"] == "global_replay"
    assert torch.isfinite(loss)
    driver.backward_training_loss()
    ps = params(dit)
    assert ps and all(p.ndim == 2 and p.dtype == torch.float32 and
                      p.grad is not None and torch.isfinite(p.grad).all() for p in ps)
    assert all(p.grad is None for p in dit.parameters() if not p.requires_grad)
    torch.nn.utils.clip_grad_norm_(ps,1.0,error_if_nonfinite=True)
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in ps)
    assert all(optimizer.state[p]["momentum_buffer"].dtype == torch.float32 for p in ps)
    return loss.detach().clone()


def test_unbounded_me_replay_matches_batched_muon():
    a = setup()
    b = copy.deepcopy(a)
    oa, ob = opt(a,"muon"),opt(b,"muon_me",0)
    assert isinstance(ob,MuonME)
    frozen = {n:p.detach().clone() for n,p in a.named_parameters() if not p.requires_grad}
    for step in range(4):
        assert torch.equal(update(a,oa,step),update(b,ob,step))
        for p,q in zip(params(a),params(b)):
            assert torch.equal(p,q)
            assert torch.equal(oa.state[p]["momentum_buffer"],ob.state[q]["momentum_buffer"])
    for model in (a,b):
        assert all(torch.equal(p,frozen[n]) for n,p in model.named_parameters() if not p.requires_grad)


@pytest.mark.parametrize("budget",[0,0.001,128])
def test_me_replay_same_budget_disk_continuation(budget):
    a = setup()
    oa = opt(a,"muon_me",budget)
    for step in range(2):
        update(a,oa,step)
    stream=io.BytesIO()
    torch.save({"model":a.state_dict(),"optimizer":oa.state_dict()},stream)
    stream.seek(0)
    saved=torch.load(stream,weights_only=True,map_location="cpu")
    b=setup()
    b.load_state_dict(saved["model"],strict=True)
    ob=opt(b,"muon_me",budget)
    ob.load_state_dict(saved["optimizer"])
    for step in range(2,5):
        assert torch.equal(update(a,oa,step),update(b,ob,step))
        for p,q in zip(params(a),params(b)):
            assert torch.equal(p,q)
            assert torch.equal(oa.state[p]["momentum_buffer"],ob.state[q]["momentum_buffer"])
