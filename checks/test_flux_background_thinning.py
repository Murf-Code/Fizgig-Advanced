"""Klein/Flux 3 kept-token regressions, adapted from upstream Fizgig 2e774a17."""
import copy

import pytest
import torch

from fizgig.families.registry import get
from fizgig.families.driver import weighted_loss
from fizgig.families.thinning import select_tokens


def gen():
    return torch.Generator().manual_seed(42)


@pytest.fixture(params=["klein", "flux3"])
def setup(request, monkeypatch):
    torch.manual_seed(0)
    key = request.param
    if key == "klein":
        from fizgig.klein import driver as D
        from fizgig.klein.model import Flux2Params, KleinDiT
        monkeypatch.setattr(D, "DTYPE", torch.float32)
        model = KleinDiT(Flux2Params(in_channels=16, context_in_dim=24, hidden_size=64,
                         num_heads=4, depth=1, depth_single_blocks=2, axes_dim=[4,4,4,4]), attn_mode="torch")
        cond = {"ctx_vec": torch.randn(1,5,24)}
        channels = 16
    else:
        from fizgig.flux3 import model as M
        for k,v in (("HIDDEN",64),("HEADS",4),("DEPTH",1),("DEPTH_SINGLE",2),("AXES_DIM",(4,4,4,4))):
            monkeypatch.setattr(M,k,v)
        monkeypatch.setitem(M.IN_CHANNELS,"text",24)
        model = M.Flux3DiT()
        cond = {"tokens": torch.randn(1,5,24)}
        channels = 128
    desc = get(key)
    x = torch.randn(1,channels,16,16,generator=gen())
    raw = torch.zeros(1,1,16,16)
    raw[...,2:4,2:4]=1
    raw[...,12,12]=.05
    return desc,model.float().eval(),x,cond,raw


def ac(desc):
    return torch.autocast("cpu",dtype=torch.bfloat16,enabled=desc.key=="flux3")


def forward(desc,drv,model,state,cond,keep=None):
    if desc.key=="klein":
        out=drv._forward(model,state["xt"],state["t"],cond,keep=keep)
        return out.flatten(2).transpose(1,2) if keep is None else out
    return drv._forward(model,state["xt"],state["t"],cond,*state["hw"],keep=keep).unsqueeze(0)


def test_full_forward_parity_and_kept_rows(setup):
    desc,model,x,cond,raw=setup
    drv=desc.load_driver()
    state=drv.noise_latents(x,gen())
    with torch.no_grad(),ac(desc):
        full=forward(desc,drv,model,state,cond)
        rows=forward(desc,drv,model,state,cond,torch.arange(256))
        assert torch.equal(full,rows)
        subset=forward(desc,drv,model,state,cond,torch.tensor([0,17,255]))
        assert subset.shape==(1,3,x.shape[1])


def test_weighted_loss_and_rng(setup):
    desc,model,x,cond,raw=setup
    drv=desc.load_driver()
    drv.set_options({"background_kept":".25"})
    mask=raw.clamp_min(.1)
    g=gen()
    state=drv.noise_latents(x,g)
    keep,total=select_tokens(raw,1,5,g,.25)
    assert keep is not None and keep.numel()<total and 12*16+12 in keep.tolist()
    actual=gen()
    with ac(desc):
        loss,info=drv.training_loss(model,x,cond,actual,loss_mask=mask,thinning_mask=raw)
        pred=forward(desc,drv,model,state,cond,keep).float()
        if desc.key=="klein":
            target=((state["xt"]-x)/state["t"].view(-1,1,1,1)).flatten(2).transpose(1,2)
        else:
            target=drv.map_target(x,state).unsqueeze(0)
        expected=weighted_loss((pred-target[:,keep]).square().mean(-1),mask.flatten(1)[:,keep])
    assert torch.allclose(loss,expected,atol=2e-5)
    assert torch.equal(g.get_state(),actual.get_state())
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.parameters())


@pytest.mark.parametrize("case",["unmasked","uniform","validation"])
def test_full_paths_unchanged(setup,case):
    desc,model,x,cond,raw=setup
    mask=None if case=="unmasked" else torch.ones_like(raw) if case=="uniform" else raw
    a,b=desc.load_driver(),desc.load_driver()
    a.set_options({"background_kept":".25"})
    g1,g2=gen(),gen()
    with torch.set_grad_enabled(case!="validation"),ac(desc):
        l1,i1=a.training_loss(model,x,cond,g1,loss_mask=mask)
        l2,i2=b.training_loss(model,x,cond,g2,loss_mask=mask)
    assert torch.equal(l1,l2) and i1==i2 and torch.equal(g1.get_state(),g2.get_state())


def test_prior_and_batch_guard(setup,monkeypatch):
    desc,model,x,cond,raw=setup
    drv=desc.load_driver()
    drv.set_options({"background_kept":".25"})
    assert any(o.key.endswith("_BACKGROUND_KEPT") for o in desc.options)
    seen=[]
    orig=drv._forward
    def record(*args,**kw):
        seen.append(kw["keep"].clone())
        return orig(*args,**kw)
    monkeypatch.setattr(drv,"_forward",record)
    class Prior:
        weight=.25
        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()
    with ac(desc):
        loss,_=drv.training_loss(model,x,cond,gen(),loss_mask=raw.clamp_min(.1),thinning_mask=raw,prior=Prior())
        assert loss.isfinite() and len(seen)==2 and torch.equal(*seen)
        batch=drv.stack_conds([cond])
        loss,info=drv.training_loss_batch(model,x,batch,gen(),loss_mask=raw)
        assert info["per"].shape==(1,) and torch.equal(info["per"].mean(),loss)
        # The same diffusion draws and per-image weighted objectives as two
        # independent forwards, with original coverage (before loss flooring).
        model_batch = model
        xs = torch.cat((x, x.flip(-1)), dim=0)
        masks = torch.cat((raw, raw.flip(-1)), dim=0)
        weights = masks.clamp_min(.3)
        a, b = gen(), gen()
        expected = torch.stack([drv.training_loss(model_batch, xs[i:i+1], cond, a,
                                                   loss_mask=weights[i:i+1], thinning_mask=masks[i:i+1])[0]
                                for i in range(2)])
        actual, details = drv.training_loss_batch(model_batch, xs, {"items": [cond, cond]}, b,
                                                  loss_mask=weights, thinning_mask=masks)
        assert details["per"].shape == (2,) and len(details["ts"]) == 2
        assert torch.equal(a.get_state(), b.get_state())
        torch.testing.assert_close(details["per"], expected, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(actual, expected.mean(), rtol=2e-3, atol=2e-3)
        params = tuple(p for p in model_batch.parameters() if p.requires_grad)
        coeff = expected.new_tensor([.25, .75])
        ga = torch.autograd.grad((expected * coeff).sum(), params, allow_unused=True)
        gb = torch.autograd.grad((details["per"] * coeff).sum(), params, allow_unused=True)
        assert any(g is not None and g.abs().sum() > 0 for g in ga)
        for left, right in zip(ga, gb):
            assert (left is None) == (right is None)
            if left is not None:
                torch.testing.assert_close(left, right, rtol=2e-2, atol=2e-3)
        with pytest.raises(ValueError, match="masks must match"):
            drv.training_loss_batch(model_batch, xs, {"items": [cond, cond]}, gen(), loss_mask=raw)
