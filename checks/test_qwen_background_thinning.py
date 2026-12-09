"""Qwen Image 2.1 kept-target coverage, adapted from upstream Fizgig 5fe6cb1c."""
import copy
import pytest
import torch

from fizgig.families.registry import get
from fizgig.families.driver import weighted_loss
from fizgig.families.thinning import select_tokens
from fizgig.qwen_image21.model import QwenImage21DiT
from fizgig.qwen_image21 import sampling as S


def gen():
    return torch.Generator().manual_seed(42)


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return QwenImage21DiT(num_layers=2, attention_head_dim=16, num_attention_heads=2,
                           context_in_dim=24, axes_dims_rope=(4, 6, 6)).bfloat16().eval()


def data():
    g = gen()
    x = torch.randn(1, 64, 16, 16, generator=g)
    cond = {"hidden_states": torch.randn(1, 5, 24, generator=g)}
    raw = torch.zeros(1, 1, 16, 16)
    raw[..., 2:4, 2:4] = 1
    raw[..., 12, 12] = .05
    return x, cond, raw


def test_full_rows_and_original_rotary_positions(tiny):
    x, cond, raw = data()
    packed = S.pack(x).bfloat16()
    enc, im, em = S.model_inputs(cond["hidden_states"][0], 256, x.device)
    t = torch.tensor([.4], dtype=torch.bfloat16)
    with torch.no_grad():
        baseline = tiny(packed, enc.bfloat16(), t, [[(1,16,16)]], im, em)
        full = tiny(packed, enc.bfloat16(), t, [[(1,16,16)]], im, em, token_keep=torch.arange(256))
        assert torch.equal(baseline, full)
        captured = []
        hook = tiny.transformer_blocks[0].register_forward_pre_hook(lambda m,a: captured.append(a[2].clone()))
        tiny(packed, enc.bfloat16(), t, [[(1,16,16)]], im, em)
        keep = torch.tensor([0, 5, 255])
        out = tiny(packed, enc.bfloat16(), t, [[(1,16,16)]], im, em, token_keep=keep)
        hook.remove()
        assert out.shape[1] == 8
        assert torch.equal(captured[1], captured[0][torch.cat((torch.arange(5), 5 + keep))])


def test_weighted_loss_gradient_and_rng(tiny):
    drv = get("qwen_image21").load_driver()
    drv.set_options({"background_kept": ".25"})
    x, cond, raw = data()
    mask = raw.clamp_min(.1)
    g = gen()
    x0 = S.pack(x)
    noise = torch.randn(x0.shape, generator=g)
    t = drv._sample_t(256, g, 0., 1., drv.timestep_spread)
    keep, total = select_tokens(raw, 1, 5, g, .25)
    assert keep is not None and keep.numel() < total and 12*16+12 in keep.tolist()
    enc, im, em = S.model_inputs(cond["hidden_states"][0], 256, x.device)
    actual = gen()
    loss, info = drv.training_loss(tiny, x, cond, actual, loss_mask=mask, thinning_mask=raw)
    pred = tiny(((1-t)*x0+t*noise).bfloat16(), enc.bfloat16(), torch.tensor([t],dtype=torch.bfloat16),
                [[(1,16,16)]], im, em, token_keep=keep)[:, -keep.numel():].float()
    expected = weighted_loss((pred-(noise-x0)[:,keep]).square().mean(-1), S.pack(mask).mean(-1)[:,keep])
    assert torch.equal(loss, expected) and info["t"] == t
    assert torch.equal(g.get_state(), actual.get_state())
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in tiny.parameters())


@pytest.mark.parametrize("case", ["unmasked","uniform","validation"])
def test_noop_paths_match(tiny, case):
    x, cond, raw = data()
    mask = None if case=="unmasked" else torch.ones_like(raw) if case=="uniform" else raw
    on, off = get("qwen_image21").load_driver(), get("qwen_image21").load_driver()
    on.set_options({"background_kept":".25"})
    a,b=gen(),gen()
    with torch.set_grad_enabled(case!="validation"):
        l1,i1=on.training_loss(tiny,x,cond,a,loss_mask=mask)
        l2,i2=off.training_loss(tiny,x,cond,b,loss_mask=mask)
    assert torch.equal(l1,l2) and i1==i2 and torch.equal(a.get_state(),b.get_state())


def test_prior_and_checkpoint_reuse_selected_grid(tiny):
    tiny.train()
    other=copy.deepcopy(tiny)
    other.gradient_checkpointing=True
    drv=get("qwen_image21").load_driver()
    drv.set_options({"background_kept":".25"})
    x,cond,raw=data()
    class Prior:
        weight=.25
        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()
    def run(model):
        kept=[]
        def hook(m,a,kw):
            kept.append(kw["token_keep"].clone())
        handle=model.register_forward_pre_hook(hook,with_kwargs=True)
        g=gen()
        loss,_=drv.training_loss(model,x,cond,g,loss_mask=raw.clamp_min(.1),thinning_mask=raw,prior=Prior())
        state=g.get_state().clone()
        loss.backward()
        handle.remove()
        assert len(kept)==2 and torch.equal(*kept) and torch.equal(state,g.get_state())
        return loss.detach(),[p.grad for p in model.parameters() if p.grad is not None]
    a,ga=run(tiny)
    b,gb=run(other)
    assert torch.equal(a,b)
    assert len(ga)==len(gb) and all(torch.allclose(x,y,atol=1e-5) for x,y in zip(ga,gb))


def test_batch_guard_and_single_picture_reporting(tiny):
    desc=get("qwen_image21")
    assert any(o.key=="QWEN_BACKGROUND_KEPT" for o in desc.options)
    drv=desc.load_driver()
    drv.set_options({"background_kept":".25"})
    x,cond,raw=data()
    batch=drv.stack_conds([cond])
    loss,info=drv.training_loss_batch(tiny,x,batch,gen(),loss_mask=raw)
    assert info["per"].shape==(1,) and torch.equal(info["per"].mean(),loss)
    # The same diffusion draws and per-image weighted objectives as two
    # independent forwards, with original coverage (before loss flooring).
    model_batch = tiny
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
