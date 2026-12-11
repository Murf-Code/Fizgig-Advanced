"""Anima kept-patch integration, adapted from upstream Fizgig 0efa1408."""
import copy

import pytest
import torch

from fizgig.anima import driver as D
from fizgig.anima.model import Anima
from fizgig.families.driver import weighted_loss
from fizgig.families.registry import get
from fizgig.families.thinning import select_tokens


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    torch.manual_seed(0)
    dit = Anima(**{**D.DIT_CONFIG, "max_img_h": 64, "max_img_w": 64, "max_frames": 4,
                   "model_channels": 64, "crossattn_emb_channels": 24, "adaln_lora_dim": 16,
                   "num_blocks": 2, "num_heads": 4, "use_llm_adapter": False}).float().eval()
    for prm in dit.parameters():
        if prm.dim() > 1 and float(prm.abs().sum()) == 0:
            torch.nn.init.normal_(prm, std=.05)
    ctx = torch.randn(1, 7, 24)
    monkeypatch.setattr(D.AnimaDriver, "_context", staticmethod(lambda dit, cond, device: ctx.to(device)))
    return dit, ctx


def gen():
    return torch.Generator().manual_seed(42)


def data():
    x = torch.randn(1, 16, 32, 32, generator=gen())
    raw = torch.zeros(1, 1, 32, 32)
    raw[..., 4:6, 4:6] = 1
    raw[..., 24:26, 24:26] = .05
    return x, raw


def test_all_patch_rows_match_and_original_positions_survive(tiny):
    dit, ctx = tiny
    x = torch.randn(1, 16, 1, 16, 16, generator=gen())
    t = torch.tensor([[.4]])
    pad = torch.zeros(1, 1, 16, 16)
    with torch.no_grad():
        full = dit.forward_mini_train_dit(x, t, ctx, padding_mask=pad)
        rows = dit.forward_mini_train_dit(x, t, ctx, padding_mask=pad, token_keep=torch.arange(64))
        assert torch.allclose(D.AnimaDriver._rows(full, 2), rows.reshape(64, 4, 16), atol=1e-5)
        _, rope, _ = dit.prepare_embedded_sequence(x, padding_mask=pad)
        keep = torch.tensor([0, 5, 63])
        captured = []
        def record(m, args, kw):
            captured.append(kw["rope_emb_L_1_1_D"].clone())
        hook = dit.blocks[0].register_forward_pre_hook(record, with_kwargs=True)
        result = dit.forward_mini_train_dit(x, t, ctx, padding_mask=pad, token_keep=keep)
        hook.remove()
        assert result.shape == (3, 64)
        assert torch.equal(captured[0], rope[keep])


@pytest.mark.parametrize("key", ["anima", "anima_29b"])
def test_thinned_weighted_loss_rng_and_gradient(tiny, key):
    dit, ctx = tiny
    drv = get(key).load_driver()
    drv.set_options({"background_kept": ".25"})
    x, raw = data()
    mask = raw.clamp_min(.1)
    g = gen()
    state = drv.noise_latents(x, g)
    target = drv.map_target(x, state)
    keep, total = select_tokens(raw, 2, 0, g, .25)
    assert keep is not None and keep.numel() < total and 12 * 16 + 12 in keep.tolist()
    actual = gen()
    loss, info = drv.training_loss(dit, x, {}, actual, loss_mask=mask, thinning_mask=raw)
    rows = dit.forward_mini_train_dit(state["xt"], state["t"][:, None], ctx,
                                      padding_mask=torch.zeros_like(raw), token_keep=keep)
    tgt = drv._rows(target, 2)[keep]
    w = drv._rows(mask[:, :, None], 2)[keep][..., 0].reshape(1, -1)
    expected = weighted_loss((rows.reshape_as(tgt) - tgt).square().mean(-1).reshape(1, -1), w)
    assert torch.allclose(loss, expected, atol=1e-5)
    assert torch.equal(actual.get_state(), g.get_state())
    assert info["t"] == float(state["t"].mean())
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in dit.parameters())


@pytest.mark.parametrize("case", ["unmasked", "uniform", "validation"])
def test_noop_paths_match(tiny, case):
    dit, _ = tiny
    x, raw = data()
    mask = None if case == "unmasked" else torch.ones_like(raw) if case == "uniform" else raw
    on, off = get("anima").load_driver(), get("anima").load_driver()
    on.set_options({"background_kept": ".25"})
    g1, g2 = gen(), gen()
    with torch.set_grad_enabled(case != "validation"):
        a, ai = on.training_loss(dit, x, {}, g1, loss_mask=mask)
        b, bi = off.training_loss(dit, x, {}, g2, loss_mask=mask)
    assert torch.equal(a, b) and ai == bi and torch.equal(g1.get_state(), g2.get_state())


def test_prior_and_checkpoint_use_same_grid(tiny):
    dit, _ = tiny
    dit.train()
    other = copy.deepcopy(dit)
    other.enable_gradient_checkpointing()
    drv = get("anima").load_driver()
    drv.set_options({"background_kept": ".25"})
    x, raw = data()

    class Prior:
        weight = .25

        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()

    def run(model):
        kept = []
        original = model.forward_mini_train_dit
        def forward(*args, **kw):
            kept.append(kw["token_keep"].clone())
            return original(*args, **kw)
        model.forward_mini_train_dit = forward
        g = gen()
        loss, _ = drv.training_loss(model, x, {}, g, loss_mask=raw.clamp_min(.1),
                                     thinning_mask=raw, prior=Prior())
        state = g.get_state().clone()
        loss.backward()
        assert len(kept) == 2 and torch.equal(*kept)
        assert torch.equal(state, g.get_state())
        return loss.detach(), [p.grad for p in model.parameters() if p.grad is not None]
    a, ga = run(dit)
    b, gb = run(other)
    assert torch.allclose(a, b, atol=1e-6)
    assert len(ga) == len(gb) and all(torch.allclose(x, y, atol=1e-6) for x, y in zip(ga, gb))


def test_both_training_options_and_batch_guard(tiny):
    dit, _ = tiny
    x, raw = data()
    for key in ("anima", "anima_29b"):
        desc = get(key)
        assert any(o.key == "ANIMA_BACKGROUND_KEPT" for o in desc.options)
        drv = desc.load_driver()
        drv.set_options({"background_kept": ".25"})
        loss, info = drv.training_loss_batch(dit, x, {"items": [{}]}, gen(), loss_mask=raw)
        assert info["per"].shape == (1,) and torch.equal(info["per"].mean(), loss)
        # The same diffusion draws and per-image weighted objectives as two
        # independent forwards, with original coverage (before loss flooring).
        model_batch = dit
        xs = torch.cat((x, x.flip(-1)), dim=0)
        masks = torch.cat((raw, raw.flip(-1)), dim=0)
        weights = masks.clamp_min(.3)
        a, b = gen(), gen()
        expected = torch.stack([drv.training_loss(model_batch, xs[i:i+1], {}, a,
                                                   loss_mask=weights[i:i+1], thinning_mask=masks[i:i+1])[0]
                                for i in range(2)])
        actual, details = drv.training_loss_batch(model_batch, xs, {"items": [{}, {}]}, b,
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
            drv.training_loss_batch(model_batch, xs, {"items": [{}, {}]}, gen(), loss_mask=raw)
