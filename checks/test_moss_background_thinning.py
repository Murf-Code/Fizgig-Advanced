"""MOSS kept-token regression coverage, based on upstream Fizgig 6366cd07 (Apache-2.0).

Use Advanced's original-coverage selector, unchanged diffusion RNG and full validation.
"""
import copy

import pytest
import torch

from fizgig.families.driver import weighted_loss
from fizgig.families.thinning import select_tokens
from fizgig.moss_image.driver import MOSSImageDriver
from fizgig.moss_image.model import MOSSImageDiT


def gen(seed=42):
    return torch.Generator().manual_seed(seed)


def tiny():
    torch.manual_seed(0)
    return MOSSImageDiT(dim=64, ffn_dim=96, num_heads=4, num_layers=2,
                        text_dim=24, freq_dim=32, latent_channels=8).float().eval()


def data():
    g = gen()
    lat = torch.randn(1, 8, 16, 16, generator=g)
    cond = {"hidden_states": torch.randn(1, 5, 24, generator=g)}
    raw = torch.zeros(1, 1, 16, 16)
    raw[..., 3:5, 3:5] = 1
    raw[..., 12, 12] = .05
    return lat, cond, raw


def test_full_token_forward_parity_and_original_positions():
    dit = tiny()
    lat, cond, _ = data()
    text = cond["hidden_states"]
    t = torch.tensor([400.])
    with torch.no_grad():
        full = dit(lat, t, text)
        kept = dit(lat, t, text, token_keep=torch.arange(256))
        assert torch.allclose(full.flatten(2).transpose(1, 2), kept, atol=1e-5)
        captured = []
        hook = dit.layers[0].register_forward_pre_hook(lambda m, args: captured.append(args[1].clone()))
        subset = torch.tensor([3, 71, 200])
        pred = dit(lat, t, text, token_keep=subset)
        hook.remove()
        assert pred.shape == (1, 3, 8)
        original = dit.rope(16, 16, 5, lat.device)
        assert torch.equal(captured[0], torch.cat((original[:, subset], original[:, 256:]), dim=1))


def test_thinned_loss_gradient_and_rng():
    dit = tiny()
    drv = MOSSImageDriver()
    drv.set_options({"background_kept": ".25"})
    lat, cond, raw = data()
    weighted = raw.clamp_min(.1)
    g = gen()
    noise = torch.randn(lat.shape, generator=g)
    t = drv._sample_t(g, 0., 1., drv._t_mu())
    keep, total = select_tokens(raw, 1, 5, g, .25)
    assert keep is not None and keep.numel() < total
    assert 12 * 16 + 12 in keep.tolist()
    actual = gen()
    loss, info = drv.training_loss(dit, lat, cond, actual, loss_mask=weighted, thinning_mask=raw)
    assert torch.equal(g.get_state(), actual.get_state())
    assert info["t"] == t
    pred = drv._forward(dit, (1 - t) * lat + t * noise, t, cond, keep)
    target = (noise - lat).flatten(2).transpose(1, 2)[:, keep]
    expected = weighted_loss((pred - target).square().mean(-1), weighted.flatten(1)[:, keep])
    assert torch.equal(loss, expected)
    loss.backward()
    assert dit.video_embedder.weight.grad is not None
    assert torch.isfinite(dit.video_embedder.weight.grad).all()


@pytest.mark.parametrize("case", ["off", "unmasked", "uniform", "validation"])
def test_unchanged_full_paths(case):
    dit = tiny()
    lat, cond, raw = data()
    drv, reference = MOSSImageDriver(), MOSSImageDriver()
    drv.set_options({"background_kept": "1" if case == "off" else ".25"})
    mask = None if case == "unmasked" else torch.ones_like(raw) if case == "uniform" else raw
    g1, g2 = gen(), gen()
    with torch.set_grad_enabled(case != "validation"):
        a, ai = drv.training_loss(dit, lat, cond, g1, loss_mask=mask)
        b, bi = reference.training_loss(dit, lat, cond, g2, loss_mask=mask)
    assert torch.equal(a, b) and ai == bi and torch.equal(g1.get_state(), g2.get_state())


def test_prior_and_checkpoint_backward_keep_one_grid():
    plain = tiny().train()
    checkpointed = copy.deepcopy(plain)
    checkpointed.enable_gradient_checkpointing()
    drv = MOSSImageDriver()
    drv.set_options({"background_kept": ".25"})
    lat, cond, raw = data()

    class Prior:
        weight = .25

        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()

    def run(model):
        seen = []
        def record(m, args, kw):
            seen.append(kw["token_keep"].clone())
        hook = model.register_forward_pre_hook(record, with_kwargs=True)
        g = gen()
        loss, _ = drv.training_loss(model, lat, cond, g, loss_mask=raw.clamp_min(.1),
                                     thinning_mask=raw, prior=Prior())
        state = g.get_state().clone()
        loss.backward()
        hook.remove()
        assert len(seen) == 2 and torch.equal(seen[0], seen[1])
        assert torch.equal(state, g.get_state())
        return loss.detach(), model.video_embedder.weight.grad

    loss, grad = run(plain)
    other, other_grad = run(checkpointed)
    assert torch.allclose(loss, other, atol=1e-6)
    assert torch.allclose(grad, other_grad, atol=1e-6)


def test_single_picture_batch_loss_and_invalid_batch():
    drv = MOSSImageDriver()
    drv.set_options({"background_kept": ".25"})
    lat, cond, raw = data()
    loss, info = drv.training_loss_batch(tiny(), lat, {"items": [cond]}, gen(), loss_mask=raw)
    assert info["per"].shape == (1,) and torch.equal(loss, info["per"].mean())
    # The same diffusion draws and per-image weighted objectives as two
    # independent forwards, with original coverage (before loss flooring).
    model_batch = tiny()
    xs = torch.cat((lat, lat.flip(-1)), dim=0)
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

def test_training_form_and_launch(tmp_path):
    from PIL import Image
    from fizgig.families import form, launch
    from fizgig.families.registry import get

    desc = get("moss_image")
    Image.new("RGB", (32, 32)).save(tmp_path / "subject.png")
    (tmp_path / "subject.txt").write_text("a subject", encoding="utf-8")
    key = "MOSS_BACKGROUND_KEPT"
    vals = {**form.DEFAULTS, "MASKED_TRAINING": True, "BATCH_SIZE": "1", key: "Quarter"}
    st = form.inputs(desc, vals, models={}, python="python", repo_dir=".",
                     image_folder=str(tmp_path), cache_root=str(tmp_path / "cache"),
                     samples_dir=str(tmp_path / "sample"))
    assert key not in form.state(desc, vals, str(tmp_path))["hidden"]
    assert launch.background_thinning_problem(desc, st) == ""
    args, _ = launch.option_tokens(desc, st)
    assert "background_kept=0.25" in args
    assert launch.background_thinning_problem(desc, {**st, "BATCH_SIZE": "2"}) == ""
    assert "fixed batch size" in launch.background_thinning_problem(desc, {**st, "BATCH_SIZE": "Auto"})
    args, _ = launch.option_tokens(desc, {**st, "MASKED_TRAINING": False})
    assert not any(a.startswith("background_kept=") for a in args)
    assert key in form.state(desc, {**vals, "MASKED_TRAINING": False}, str(tmp_path))["hidden"]
