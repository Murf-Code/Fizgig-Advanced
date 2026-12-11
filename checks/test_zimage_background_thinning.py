"""Z-Image Turbo and Base kept-patch coverage, adapted from upstream e97df996."""
import copy

import pytest
import torch

from fizgig.zimage import driver as D
from fizgig.zimage.model import ZImageTransformer2DModel
from fizgig.families.driver import weighted_loss
from fizgig.families.registry import get
from fizgig.families.thinning import select_tokens


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    torch.manual_seed(0)
    model = ZImageTransformer2DModel(in_channels=16, dim=64, n_layers=2, n_refiner_layers=1,
                                    n_heads=4, n_kv_heads=4, cap_feat_dim=24,
                                    axes_dims=(8, 4, 4), axes_lens=(64, 32, 32))
    for prm in model.parameters():
        torch.nn.init.normal_(prm, std=.05)
    return model.float().eval()


def gen():
    return torch.Generator().manual_seed(42)


def data():
    g = gen()
    x = torch.randn(1, 16, 32, 32, generator=g)
    cap = torch.randn(5, 24, generator=g)
    raw = torch.zeros(1, 1, 32, 32)
    raw[..., 4:6, 4:6] = 1
    raw[..., 24:26, 24:26] = .05
    return x, {"cap": cap}, raw


def test_full_patch_rows_and_original_rope_before_noise_refiner(tiny):
    g = gen()
    x = torch.randn(16, 1, 16, 20, generator=g)
    cap = torch.randn(5, 24, generator=g)
    t = torch.tensor([.4])
    keep = torch.tensor([0, 5, 79])
    with torch.no_grad():
        full = tiny([x], t, [cap])[0]
        rows = tiny([x], t, [cap], token_keep=torch.arange(80))
        assert torch.allclose(D.ZImageDriver._rows(full.transpose(0, 1)), rows.reshape(80, 4, 16), atol=1e-5)
        _, _, _, positions, _, _, _, _ = tiny.patchify_and_embed([x], [cap], 2, 1)
        captured = []
        def hook(m, args):
            captured.append((args[0].shape[1], args[2].clone()))
        handle = tiny.noise_refiner[0].register_forward_pre_hook(hook)
        rows = tiny([x], t, [cap], token_keep=keep)
        handle.remove()
        assert rows.shape == (3, 64)
        count, rope = captured[0]
        assert count == 32
        expected = tiny.rope_embedder(positions[0][keep])
        assert torch.equal(rope[0, :3], expected)


@pytest.mark.parametrize("key", ["zimage", "zimage_base"])
def test_weighted_loss_velocity_sign_rng_and_gradient(tiny, key):
    drv = get(key).load_driver()
    drv.set_options({"background_kept": ".25"})
    x, cond, raw = data()
    mask = raw.clamp_min(.1)
    g = gen()
    sig = drv._sample_sigma(1, g, 0., 1., drv.timestep_spread)
    noise = torch.randn(x.shape, generator=g)
    xt = (1 - sig.view(1, 1, 1, 1)) * x + sig.view(1, 1, 1, 1) * noise
    keep, total = select_tokens(raw, 2, 0, g, .25)
    assert keep is not None and keep.numel() < total and 12 * 16 + 12 in keep.tolist()
    actual = gen()
    loss, info = drv.training_loss(tiny, x, cond, actual, loss_mask=mask, thinning_mask=raw)
    rows = tiny([xt[0].unsqueeze(1)], 1 - sig, [cond["cap"]], token_keep=keep)
    target = drv._rows(noise - x)[keep]
    weights = drv._rows(mask)[keep][..., 0].reshape(1, -1)
    expected = weighted_loss((-rows.reshape_as(target) - target).square().mean(-1).reshape(1, -1), weights)
    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.equal(actual.get_state(), g.get_state())
    assert info["t"] == float(sig.mean())
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in tiny.parameters())


@pytest.mark.parametrize("case", ["unmasked", "uniform", "validation"])
def test_full_paths_unchanged(tiny, case):
    x, cond, raw = data()
    mask = None if case == "unmasked" else torch.ones_like(raw) if case == "uniform" else raw
    on, off = get("zimage").load_driver(), get("zimage").load_driver()
    on.set_options({"background_kept": ".25"})
    a, b = gen(), gen()
    with torch.set_grad_enabled(case != "validation"):
        l1, i1 = on.training_loss(tiny, x, cond, a, loss_mask=mask)
        l2, i2 = off.training_loss(tiny, x, cond, b, loss_mask=mask)
    assert torch.equal(l1, l2) and i1 == i2 and torch.equal(a.get_state(), b.get_state())


def test_prior_checkpoint_recompute_same_grid(tiny):
    tiny.train()
    other = copy.deepcopy(tiny)
    other.gradient_checkpointing = True
    drv = get("zimage").load_driver()
    drv.set_options({"background_kept": ".25"})
    x, cond, raw = data()

    class Prior:
        weight = .25

        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()

    def run(model):
        kept = []
        def hook(m, args, kw):
            kept.append(kw["token_keep"].clone())
        handle = model.register_forward_pre_hook(hook, with_kwargs=True)
        g = gen()
        loss, _ = drv.training_loss(model, x, cond, g, loss_mask=raw.clamp_min(.1),
                                    thinning_mask=raw, prior=Prior())
        state = g.get_state().clone()
        loss.backward()
        handle.remove()
        assert len(kept) == 2 and torch.equal(*kept)
        assert torch.equal(state, g.get_state())
        return loss.detach(), [p.grad for p in model.parameters() if p.grad is not None]
    a, ga = run(tiny)
    b, gb = run(other)
    assert torch.allclose(a, b, atol=1e-6)
    assert len(ga) == len(gb) and all(torch.allclose(x, y, atol=1e-6) for x, y in zip(ga, gb))


def test_batch_guard_and_both_family_options(tiny):
    x, cond, raw = data()
    for key in ("zimage", "zimage_base"):
        desc = get(key)
        assert any(o.key == "ZIMAGE_BACKGROUND_KEPT" for o in desc.options)
        drv = desc.load_driver()
        drv.set_options({"background_kept": ".25"})
        loss, info = drv.training_loss_batch(tiny, x, {"items": [cond]}, gen(), loss_mask=raw)
        assert info["per"].shape == (1,) and torch.equal(info["per"].mean(), loss)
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
        with pytest.raises(ValueError, match="plain caption"):
            drv.training_loss(tiny, x, {**cond, "mask": torch.ones(5)}, gen(), loss_mask=raw)
