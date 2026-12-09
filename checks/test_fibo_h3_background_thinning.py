"""Fibo 2 and H3 Image kept-patch tests (upstream 84f59b53 and 30cfef43)."""
import pytest
import torch

from fizgig.families.registry import get
from fizgig.families.driver import weighted_loss
from fizgig.families.thinning import select_tokens


def gen():
    return torch.Generator().manual_seed(42)


@pytest.fixture(params=["fibo2", "minimax_image"])
def setup(request, monkeypatch):
    torch.manual_seed(0)
    key = request.param
    desc = get(key)
    drv = desc.load_driver()
    drv.set_options({})
    if key == "fibo2":
        from fizgig.fibo2.model import Fibo2DiT
        dit = Fibo2DiT(dim=64, n_layers=2, n_refiner_layers=1, n_heads=4, cap_feat_dim=24,
                       injection_layer_ids=(0,1), perceiver_num_layers=1, min_num_gist_tokens=4,
                       max_num_gist_tokens=8, gist_step=2, gist_min_text_len=2, gist_max_text_len=12,
                       axes_dims=(4,6,6), axes_lens=(64,32,32)).float().eval()
        for p in dit.parameters():
            if p.dim()>1 and float(p.abs().sum())==0:
                torch.nn.init.normal_(p,std=.05)
        cond={"tokens":torch.randn(1,1,3,6,24),"mask":torch.ones(1,1,6,dtype=torch.bool)}
        channels=32
    else:
        from fizgig.minimax_image import driver as D
        from fizgig.minimax.model import MiniMaxH3Config, MiniMaxH3DiT
        monkeypatch.setattr(D,"DTYPE",torch.float32)
        dit=MiniMaxH3DiT(MiniMaxH3Config(hidden_size=128,num_layers=2,token_refiner_num_layers=1,
                    num_attention_heads=1,attention_head_dim=128,ffn_hidden_size=128,text_dim=24,
                    time_embed_hidden_size=64,time_embed_dim=32)).float().eval()
        dit.pack_audio_rows=False
        cond={"hidden_states":torch.randn(1,5,24)}
        channels=24
    x=torch.randn(1,channels,32,32,generator=gen())
    raw=torch.zeros(1,1,32,32)
    raw[...,4:6,4:6]=1
    raw[...,24:26,24:26]=.05
    return desc,drv,dit,x,cond,raw


def rows(x):
    if x.ndim==5:
        x=x[:,:,0]
    _,c,h,w=x.shape
    return x[0].reshape(c,h//2,2,w//2,2).permute(1,3,0,2,4).reshape(-1,c,4)


def forward(desc,drv,dit,state,cond,keep=None):
    if desc.key=="fibo2":
        pred=drv.predict(dit,state,cond,keep=keep)
    else:
        pred=drv._forward(dit,state["x"],state["t"],cond,keep=keep)
    return rows(pred) if keep is None else pred.reshape(-1,32 if desc.key=="fibo2" else 24,4)


def test_all_patch_rows_and_kept_shape(setup):
    desc,drv,dit,x,cond,raw=setup
    state=drv.noise_latents(x,gen())
    with torch.no_grad():
        a=forward(desc,drv,dit,state,cond)
        b=forward(desc,drv,dit,state,cond,torch.arange(256))
        assert torch.allclose(a,b,atol=1e-5)
        small=forward(desc,drv,dit,state,cond,torch.tensor([0,17,255]))
        assert small.shape==(3,x.shape[1],4)


def test_weighted_loss_rng_and_backward(setup):
    desc,drv,dit,x,cond,raw=setup
    drv.set_options({"background_kept":".25"})
    g=gen()
    state=drv.noise_latents(x,g)
    if desc.key=="fibo2":
        target=state["noise"]-x
        text=0
    else:
        target=drv.map_target(x,state)
        text=5
    keep,total=select_tokens(raw,2,text,g,.25)
    assert keep is not None and keep.numel()<total and 12*16+12 in keep.tolist()
    mask=raw.clamp_min(.1)
    actual=gen()
    loss,info=drv.training_loss(dit,x,cond,actual,loss_mask=mask,thinning_mask=raw)
    pred=forward(desc,drv,dit,state,cond,keep).float()
    expected=weighted_loss((pred-rows(target)[keep]).square().mean(1).reshape(1,-1),
                           rows(mask)[keep][:,0].reshape(1,-1))
    assert torch.allclose(loss,expected,atol=2e-5)
    assert torch.equal(actual.get_state(),g.get_state())
    assert info["t"]==state["t"]
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
               for p in dit.parameters())


@pytest.mark.parametrize("case",["unmasked","uniform","validation"])
def test_full_paths_match(setup,case):
    desc,drv,dit,x,cond,raw=setup
    off=desc.load_driver()
    off.set_options({})
    drv.set_options({"background_kept":".25"})
    mask=None if case=="unmasked" else torch.ones_like(raw) if case=="uniform" else raw
    g1,g2=gen(),gen()
    with torch.set_grad_enabled(case!="validation"):
        a,ai=drv.training_loss(dit,x,cond,g1,loss_mask=mask)
        b,bi=off.training_loss(dit,x,cond,g2,loss_mask=mask)
    assert torch.equal(a,b) and ai==bi and torch.equal(g1.get_state(),g2.get_state())


def test_prior_and_batch_guard(setup,monkeypatch):
    desc,drv,dit,x,cond,raw=setup
    drv.set_options({"background_kept":".25"})
    assert any(o.key.endswith("_BACKGROUND_KEPT") for o in desc.options)
    kept=[]
    def record(m,args,kw):
        kept.append(kw["token_keep"].clone())
    hook=dit.register_forward_pre_hook(record,with_kwargs=True)
    class Prior:
        weight=.25
        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()
    loss,_=drv.training_loss(dit,x,cond,gen(),loss_mask=raw.clamp_min(.1),thinning_mask=raw,prior=Prior())
    hook.remove()
    assert loss.isfinite() and len(kept)==2 and torch.equal(*kept)
    batch=cond if desc.key=="fibo2" else drv.stack_conds([cond])
    loss,info=drv.training_loss_batch(dit,x,batch,gen(),loss_mask=raw)
    assert info["per"].shape==(1,) and torch.equal(info["per"].mean(),loss)
    # The same diffusion draws and per-image weighted objectives as two
    # independent forwards, with original coverage (before loss flooring).
    model_batch = dit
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
