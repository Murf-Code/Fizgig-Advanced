"""Opt-in Standard Krea 2 training on a real tiny transformer and its token grid."""
import pytest
import torch

from fizgig.families.driver import weighted_loss
from fizgig.families.thinning import parse_background_kept, select_tokens
from fizgig.krea2 import sampling
from fizgig.krea2.driver import DTYPE, Krea2Driver
from test_krea2_global_replay import _tiny_dit


def gen(seed=42):
    return torch.Generator().manual_seed(seed)


def data():
    g = gen()
    latent = torch.randn(1, 2, 24, 40, generator=g)
    cond = {"hidden_states": torch.randn(1, 5, 1, 16, generator=g),
            "attention_mask": torch.tensor([[True, True, False, True, False]])}
    mask = torch.full((1, 1, 24, 40), .2)
    mask[..., 10:12, 16:18] = 1
    mask[..., 14:16, 22:24] = .25  # genuinely soft foreground must survive too
    return latent, cond, mask


def test_picker_preserves_soft_subject_and_ring_and_resume_rng():
    _, _, mask = data()
    g = gen()
    original = g.get_state().clone()
    global_rng = torch.random.get_rng_state().clone()
    keep, total = select_tokens(mask, 2, 16, g, .25)
    assert total == 12 * 20 and 0 < keep.numel() < total
    assert torch.equal(keep, keep.unique(sorted=True))
    assert keep.min() >= 0 and keep.max() < total
    for cy, cx in ((5, 8), (7, 11)):
        assert {y * 20 + x for y in range(cy-2, cy+3) for x in range(cx-2, cx+3)} <= set(keep.tolist())
    assert torch.equal(g.get_state(), original)
    assert torch.equal(torch.random.get_rng_state(), global_rng)
    resumed = gen(0)
    resumed.set_state(original)
    same, _ = select_tokens(mask, 2, 16, resumed, .25)
    assert torch.equal(same, keep) and torch.equal(resumed.get_state(), g.get_state())
    torch.randn((1, 2, 24, 40), generator=g)  # the next step's normal diffusion draws
    torch.randn(1, generator=g)
    next_keep, _ = select_tokens(mask, 2, 16, g, .25)
    assert next_keep.numel() == keep.numel() and not torch.equal(next_keep, keep)


def test_real_dit_keeps_original_rope_rows_and_the_weighted_target():
    latent, cond, mask = data()
    dit = _tiny_dit(patch=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "standard", "background_kept": "0.25"})
    exact_g = gen()
    noise = torch.randn(latent.shape, generator=exact_g)
    t = driver._sample_t(240, exact_g, 0.0, 1.0, driver.timestep_spread)
    text, text_mask = driver._text(cond, latent.device)
    keep, _ = select_tokens(mask, dit.config.patch, text.shape[1], exact_g, .25)
    positions = []
    hook = dit.register_forward_pre_hook(lambda _, args, kw: positions.append(kw), with_kwargs=True)
    actual_g = gen()
    loss, info = driver.training_loss(dit, latent, cond, actual_g, loss_mask=mask)
    hook.remove()
    assert torch.equal(actual_g.get_state(), exact_g.get_state())
    assert info["t"] == float(t.mean())
    assert len(positions) == 1
    got = positions[0]
    latent_b, noise_b, tb = latent.to(DTYPE), noise.to(DTYPE), t.to(DTYPE).view(1, 1, 1, 1)
    noised = (1.0 - tb) * latent_b + tb * noise_b
    full_img, full_pos, full_mask = sampling.prepare(noised, text.shape[1], 2, text_mask)
    joint = torch.cat((keep, torch.arange(full_img.shape[1], full_pos.shape[1])))
    assert torch.equal(got["img"], full_img.index_select(1, keep))
    assert torch.equal(got["pos"], full_pos.index_select(1, joint))
    assert torch.equal(got["mask"], full_mask.index_select(1, joint))
    assert torch.equal(got["context"], text)
    with torch.autocast("cpu", dtype=DTYPE):
        pred = dit(**got)
    target = sampling.patchify_block(noise_b - latent_b, 2)[0].index_select(1, keep)
    weights = sampling.patchify_block(mask, 2)[0].mean(dim=-1).index_select(1, keep)
    manual = weighted_loss((pred.float() - target.float()).square().mean(-1), weights)
    assert torch.equal(loss, manual)
    loss.backward()
    assert all(block.mlp.gate.weight.grad.isfinite().all() for block in dit.blocks)


@pytest.mark.parametrize("kind", ["unmasked", "full", "uniform", "validation"])
def test_baseline_and_opt_in_noops_are_bit_exact(kind):
    latent, cond, mask = data()
    if kind == "unmasked":
        mask = None
    elif kind == "full":
        mask.fill_(1)
    elif kind == "uniform":
        mask.fill_(.25)
    model = _tiny_dit(patch=2)
    on, default = Krea2Driver(), Krea2Driver()
    on.set_options({"background_kept": 0})
    g1, g2 = gen(), gen()
    with torch.set_grad_enabled(kind != "validation"):
        found, found_info = on.training_loss(model, latent, cond, g1, loss_mask=mask)
        full, full_info = default.training_loss(model, latent, cond, g2, loss_mask=mask)
    assert torch.equal(found, full) and found_info == full_info
    assert torch.equal(g1.get_state(), g2.get_state())


def test_masked_prior_reuses_the_same_grid_and_single_batch_reports_per_image():
    latent, cond, mask = data()
    driver, model = Krea2Driver(), _tiny_dit(patch=2)
    driver.set_options({"background_kept": .25})
    coords, states = [], []
    hook = model.register_forward_pre_hook(
        lambda _, args, kw: (coords.append(kw["pos"].clone()), states.append(torch.is_grad_enabled())) and None,
        with_kwargs=True,
    )

    class Prior:
        weight = .25

        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()

    loss, _ = driver.training_loss(model, latent, cond, gen(), loss_mask=mask, prior=Prior())
    assert loss.isfinite()
    assert len(coords) == 2 and states == [False, True]
    assert torch.equal(coords[0], coords[1]) and coords[0].shape[1] < 240
    hook.remove()
    batch_mean, info = driver.training_loss_batch(model, latent, cond, gen(), loss_mask=mask)
    assert info["per"].shape == (1,) and torch.equal(info["per"].mean(), batch_mean)


@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_standard_checkpoint_backward_does_not_resample_tokens(execution):
    import copy

    latent, cond, mask = data()
    baseline = _tiny_dit(patch=2).train()
    checkpointed = copy.deepcopy(baseline)
    checkpointed.enable_gradient_checkpointing()
    driver = Krea2Driver()
    from fizgig.training.execution_precision import ExecutionPolicy
    driver.configure_execution(ExecutionPolicy(execution, execution))
    driver.set_options({"background_kept": .25})
    def step(model):
        g = gen()
        loss, _ = driver.training_loss(model, latent, cond, g, loss_mask=mask)
        after_forward = g.get_state().clone()
        loss.backward()
        assert torch.equal(after_forward, g.get_state())
        return loss.detach(), [block.mlp.gate.weight.grad for block in model.blocks]

    reference, ref_grad = step(baseline)
    actual, gradients = step(checkpointed)
    assert torch.equal(reference, actual)
    assert all(torch.equal(a, b) for a, b in zip(gradients, ref_grad))


def test_original_mask_protects_faint_foreground_below_the_loss_floor():
    latent, cond, _ = data()
    raw = torch.zeros((1, 1, 24, 40))
    raw[..., 4:6, 6:8] = 1
    raw[..., 18:20, 32:34] = .05
    weighted = raw.clamp_min(.1)
    model, driver = _tiny_dit(patch=2), Krea2Driver()
    driver.set_options({"background_kept": 0})
    coordinates = []
    hook = model.register_forward_pre_hook(
        lambda _, args, kw: coordinates.append(kw["pos"][0].tolist()), with_kwargs=True)
    kept_loss, _ = driver.training_loss(model, latent, cond, gen(), loss_mask=weighted, thinning_mask=raw)
    full_loss_support, _ = driver.training_loss(model, latent, cond, gen(), loss_mask=weighted)
    hook.remove()
    assert kept_loss.isfinite() and full_loss_support.isfinite()
    assert [0, 9, 16] in coordinates[0] and [0, 9, 16] not in coordinates[1]


def test_unsupported_options_throw_instead_of_silently_running_full():
    driver = Krea2Driver()
    for invalid in ("nan", "infinity", -0.1, 1.2, True):
        with pytest.raises(ValueError, match="0 to 1"):
            parse_background_kept(invalid)
    driver.set_options({"background_kept": .25})
    latent, cond, mask = data()
    with pytest.raises(ValueError, match="masks must match"):
        driver.training_loss_batch(_tiny_dit(patch=2), latent.expand(2, -1, -1, -1), cond, gen(), loss_mask=mask)
    with pytest.raises(ValueError, match="unpaired"):
        driver.training_loss(None, latent, cond, gen(), diff_ref=latent, loss_mask=mask)


@pytest.mark.parametrize("method", ["global_replay", "selective_global_replay", "selective_global_replay_h2d"])
@pytest.mark.parametrize("use_prior", [False, True])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_thinned_replay_matches_standard_loss_and_gradients(method, use_prior, execution):
    import copy
    torch.manual_seed(7)
    latent, cond, raw = data()
    mask = raw.clamp_min(.3)
    standard = _tiny_dit(patch=2)
    model = copy.deepcopy(standard)
    direct, replay = Krea2Driver(), Krea2Driver()
    from fizgig.training.execution_precision import ExecutionPolicy
    direct.configure_execution(ExecutionPolicy(execution, execution))
    replay.configure_execution(ExecutionPolicy(execution, execution))
    direct.set_options({"background_kept": .25})
    replay.set_options({"background_kept": .25, "training_method": method})

    class Prior:
        weight = .25

        @staticmethod
        @torch.no_grad()
        def base(fn):
            return fn()

    prior = Prior() if use_prior else None
    a, b = gen(), gen()
    expected, _ = direct.training_loss(standard, latent, cond, a, loss_mask=mask,
                                       thinning_mask=raw, prior=prior)
    actual, info = replay.training_loss(model, latent, cond, b, loss_mask=mask,
                                        thinning_mask=raw, prior=prior)
    state = replay._pending_block_local
    assert info["block_local"] and state["imglen"] < 240
    assert state["target"].shape[1] == state["mask_weight"].shape[1] == state["imglen"]
    assert state["block_inputs"][0].device.type == "cpu"
    assert torch.equal(a.get_state(), b.get_state())
    torch.testing.assert_close(actual, expected.detach(), rtol=2e-3, atol=2e-3)
    expected.backward()
    replay.backward_training_loss()
    assert replay._pending_block_local is None
    for actual_block, expected_block in zip(model.blocks, standard.blocks):
        torch.testing.assert_close(actual_block.mlp.gate.weight.grad,
                                   expected_block.mlp.gate.weight.grad, rtol=2e-2, atol=2e-3)
    with torch.no_grad():
        full, _ = replay.training_loss(model, latent, cond, gen(), loss_mask=mask)
        baseline, _ = direct.training_loss(model, latent, cond, gen(), loss_mask=mask)
    assert torch.equal(full, baseline)


def test_equalize_per_picture_keeps_original_tokens():
    from fizgig.families.thinning import equalize_token_counts, gather_tokens
    keep = equalize_token_counts([torch.tensor([2, 5]), torch.tensor([1, 3, 6])], 8, "cpu")
    assert keep.tolist() == [[0, 2, 5], [1, 3, 6]]
    grid = torch.arange(16).reshape(2, 8)
    assert gather_tokens(grid, keep).tolist() == [[0, 2, 5], [9, 11, 14]]
    assert equalize_token_counts([torch.tensor([1]), None], 8, "cpu") is None


@pytest.mark.parametrize("method", ["standard", "global_replay", "selective_global_replay"])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_thinned_batch_matches_standard_batch_objective(method, execution):
    import copy
    torch.manual_seed(7)
    latent, cond, raw = data()
    latents = torch.cat((latent, latent.flip(-1)))
    masks = torch.cat((raw, raw.flip(-1)))
    conds = {k: torch.cat((v, v)) for k, v in cond.items()}
    direct_model = _tiny_dit(patch=2)
    model = copy.deepcopy(direct_model)
    direct, driver = Krea2Driver(), Krea2Driver()
    from fizgig.training.execution_precision import ExecutionPolicy
    direct.configure_execution(ExecutionPolicy(execution, execution))
    driver.configure_execution(ExecutionPolicy(execution, execution))
    direct.set_options({"background_kept": .25})
    driver.set_options({"background_kept": .25, "training_method": method})
    a, b = gen(), gen()
    loss, info = direct.training_loss_batch(direct_model, latents, conds, a,
                                           loss_mask=masks.clamp_min(.3), thinning_mask=masks)
    actual, details = driver.training_loss_batch(model, latents, conds, b,
                                                  loss_mask=masks.clamp_min(.3), thinning_mask=masks)
    assert torch.equal(a.get_state(), b.get_state())
    assert details["per"].shape == (2,)
    torch.testing.assert_close(details["per"], info["per"].detach(), rtol=2e-3, atol=2e-3)
    coeff = torch.tensor([.25, .75])
    (info["per"] * coeff).sum().backward()
    if driver.global_replay:
        assert driver._pending_block_local["imglen"] < 240
        driver.backward_training_loss(coefficients=coeff)
    else:
        (details["per"] * coeff).sum().backward()
    for actual_block, expected_block in zip(model.blocks, direct_model.blocks):
        torch.testing.assert_close(actual_block.mlp.gate.weight.grad,
                                   expected_block.mlp.gate.weight.grad, rtol=2e-2, atol=2e-3)
