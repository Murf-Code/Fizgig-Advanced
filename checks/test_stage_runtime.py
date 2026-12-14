from copy import deepcopy
import pytest
from fizgig.krea2.stage_runtime import validate_future, estimate_remaining

FIRST = dict(mp=1., epochs=3, optimizer="Inherit")
SECOND = dict(mp=.5, epochs=2, optimizer="Inherit")
THIRD = dict(mp=.25, epochs=3, optimizer="Muon-ME", lr=.00045, args="")
OLD = [FIRST, SECOND, THIRD]
VIEWS = {"whole-0.5", "whole-0.25"}


def test_live_edits_preserve_started_stage_and_clock():
    new = [FIRST, dict(SECOND, epochs=1), dict(THIRD, epochs=4)]
    assert validate_future(OLD, new, completed=2, available=VIEWS) == new
    with pytest.raises(ValueError, match="started stage"):
        validate_future(OLD, new, completed=4, available=VIEWS)
    with pytest.raises(ValueError, match="started stage"):
        validate_future(OLD, new, completed=3, mid_epoch=True, available=VIEWS)
    with pytest.raises(ValueError, match="total epoch"):
        validate_future(OLD, [FIRST, SECOND, dict(THIRD, epochs=4)], completed=2, available=VIEWS)
    assert OLD == [FIRST, SECOND, THIRD]


def test_uncached_resolution_and_crop_rejected():
    new = [FIRST, dict(SECOND, mp=.75), THIRD]
    with pytest.raises(ValueError, match="not cached"):
        validate_future(OLD, new, completed=1, available=VIEWS)
    with pytest.raises(ValueError, match="detail crops"):
        validate_future(OLD, OLD, completed=1, available=VIEWS, crops=True)


def test_measured_timing_never_fabricates_unknown_grid():
    a = dict(mp=1, optimizer="muon_me", lr=.00045, epochs=4, swap=26)
    b = dict(a, mp=.25, epochs=2)
    samples = [dict(a, seconds=10), dict(a, seconds=12), dict(a, seconds=100)]
    result = estimate_remaining([a,b], samples, completed=2)
    assert result["stages"][0] == dict(epochs=2, samples=3, seconds=24)
    assert result["stages"][1]["seconds"] is None and result["seconds"] is None
    result = estimate_remaining([a,b], samples + [dict(b, seconds=5)], completed=2)
    assert result["seconds"] == 34
    assert estimate_remaining([a], [dict(a, seconds=10, swap=25)])["seconds"] is None


def test_rank_handoff_freezes_sampled_ema_not_raw():
    import torch
    from fizgig.krea2.stage_runtime import freeze_ema_factors, concat_native_factors
    torch.manual_seed(9)
    targets = {"layer": ("down", "up", "alpha")}
    raw = {"down": torch.randn(32, 64), "up": torch.randn(48, 32),
           "alpha": torch.tensor(16.)}
    # Deliberately different raw and EMA, and use the saved parameter order.
    avg_a = torch.randn_like(raw["down"]) * .1
    avg_b = torch.randn_like(raw["up"]) * .1
    identity = {"adapter": [["layer.1.weight", [48, 32]], ["layer.0.weight", [32, 64]]]}
    state = {"shadow": [avg_b, avg_a]}
    frozen = freeze_ema_factors(raw, state, identity, targets)
    residual = {"down": torch.randn(8, 64), "up": torch.zeros(48, 8),
                "alpha": torch.tensor(32.)}
    combined = concat_native_factors([frozen, residual], targets.values())
    assert combined["down"].shape == (40, 64)
    torch.testing.assert_close(combined["up"] @ combined["down"], .5 * avg_b @ avg_a)
    assert not torch.allclose(frozen["down"], raw["down"])
    assert frozen["alpha"] == raw["alpha"]
    with pytest.raises(ValueError, match="identity"):
        freeze_ema_factors(raw, state, {"adapter": []}, targets)
    with pytest.raises(ValueError, match="layout"):
        freeze_ema_factors(raw, {"shadow": [avg_a, avg_b]}, identity, targets)


def test_schedule_free_handoff_matches_native_eval_and_parameter_order():
    import torch
    from fizgig.training.prodigy_plus import ProdigyPlusScheduleFree
    from fizgig.krea2.stage_runtime import schedule_free_eval_parameters, freeze_schedule_free_factors
    torch.manual_seed(12)
    a = torch.nn.Parameter(torch.randn(4, 12))
    b = torch.nn.Parameter(torch.randn(10, 4))
    opt = ProdigyPlusScheduleFree([b, a], lr=1.0)
    # Distinct raw train and z coordinates, independent of optimizer convergence.
    opt.state[b]["z"] = b.detach().clone() + .25
    opt.state[a]["z"] = a.detach().clone() - .5
    raw = {"layer.0.weight": a.detach().clone(), "layer.1.weight": b.detach().clone()}
    identity = {"groups": [[["layer.1.weight", [10, 4]], ["layer.0.weight", [4, 12]]]]}
    state = opt.state_dict()
    predicted = schedule_free_eval_parameters(raw, state, identity)
    opt.eval()
    torch.testing.assert_close(predicted["layer.0.weight"], a)
    torch.testing.assert_close(predicted["layer.1.weight"], b)
    native = {"a": raw["layer.0.weight"], "b": raw["layer.1.weight"], "alpha": torch.tensor(2.)}
    frozen = freeze_schedule_free_factors(native, state, identity, {"layer": ("a", "b", "alpha")})
    torch.testing.assert_close(frozen["a"], a)
    torch.testing.assert_close(frozen["b"], b)
    assert frozen["alpha"] == 2.
    assert not torch.equal(native["a"], a)
    with pytest.raises(ValueError, match="identity"):
        schedule_free_eval_parameters(raw, state, {"groups": [[["layer.0.weight", [10, 4]], ["layer.1.weight", [4, 12]]]]})


def test_repeated_rank_handoffs_and_composite_preview_strength(tmp_path):
    import torch
    from types import SimpleNamespace
    from safetensors import safe_open
    from fizgig.families.lora import FamilyLoRA, TRAINABLE
    from fizgig.families.registry import FAMILIES
    from fizgig.krea2.stage_runtime import FROZEN_ADAPTER

    torch.manual_seed(37)
    driver = SimpleNamespace(description=FAMILIES["zimage"],
                             lora_target_names=lambda model: ["layer"])
    base = torch.nn.Linear(12, 10, bias=False)
    original = base.weight.detach().clone()
    def fresh(rank, alpha):
        model = torch.nn.Module()
        model.layer = torch.nn.Linear(12, 10, bias=False)
        with torch.no_grad():
            model.layer.weight.copy_(original)
        net = FamilyLoRA(model, driver)
        net.add_trainable(rank, alpha)
        return model, net

    x = torch.randn(5, 12)
    first, a = fresh(8, 4)
    with torch.no_grad():
        a.wrapped["layer"].adapters[TRAINABLE][1].weight.normal_(std=.1)
    before = first.layer(x).detach()
    second, b = fresh(2, 6)
    b.attach_stage_frozen([a.state_dict(torch.float32)])
    torch.testing.assert_close(second.layer(x), before, rtol=.02, atol=.005)
    with torch.no_grad():
        b.wrapped["layer"].adapters[TRAINABLE][1].weight.normal_(std=.1)
    before = second.layer(x).detach()
    third, c = fresh(4, 2)
    c.attach_stage_frozen([b.stage_frozen_state, b.state_dict(torch.float32)])
    torch.testing.assert_close(third.layer(x), before, rtol=.02, atol=.005)
    assert c.wrapped["layer"].adapters[FROZEN_ADAPTER][0].weight.shape[0] == 10
    assert a.export_rank_alpha() == (8, 4)
    assert b.export_rank_alpha() == (10, 10)
    assert c.export_rank_alpha() == (14, 14)
    c.set_preview_multiplier(0.)
    torch.testing.assert_close(third.layer(x), base(x))
    c.set_preview_multiplier(.5)
    torch.testing.assert_close(third.layer(x), base(x) + .5*(before-base(x)), rtol=.02, atol=.005)
    c.set_preview_multiplier(1.)
    torch.testing.assert_close(third.layer(x), before, rtol=.02, atol=.005)
    assert all(not p.requires_grad for p in c.wrapped["layer"].adapters[FROZEN_ADAPTER].parameters())
    path = str(tmp_path / "combined.safetensors")
    c.save(path, {"ss_network_dim": "4", "ss_network_alpha": "2"})
    with safe_open(path, framework="pt") as f:
        assert f.metadata()["ss_network_dim"] == "14"
        assert f.metadata()["ss_network_alpha"] == "14"
        assert f.get_tensor(c._keys("layer")[0]).shape == (14, 12)
    # Emulate the helper worker allocating the job's combined rank and
    # loading the exported inference file into a normal single adapter.
    helper_model, helper = fresh(*c.export_rank_alpha())
    assert helper.load_trainable(path) == 1
    torch.testing.assert_close(helper_model.layer(x), third.layer(x), rtol=.025, atol=.008)
    helper.set_trainable_multiplier(.5)
    c.set_preview_multiplier(.5)
    torch.testing.assert_close(helper_model.layer(x), third.layer(x), rtol=.025, atol=.008)


def test_puresoap_rotated_moment_cannot_explode_on_empty_variance_axis():
    import torch
    from fizgig.training.soap import SOAP
    # A QR refresh can rotate the mean into an axis whose old diagonal
    # variance was zero. This state is finite and structurally valid.
    lr = .00025
    p = torch.nn.Parameter(torch.zeros((2, 2)))
    opt = SOAP([p], lr=lr, max_precond_dim=2, weight_decay=0.,
               precondition_frequency=10)
    opt.enable_puresoap()
    p.grad = torch.ones_like(p)
    opt.step()
    state = opt.state[p]
    state["step"] = 10
    state["Q"] = [torch.eye(2), torch.eye(2)]
    state["exp_avg"].copy_(torch.tensor([[.24, -.18], [0., 0.]]))
    state["exp_avg_sq"].copy_(torch.tensor([[.2, 0.], [0., 0.]]))
    p.grad.zero_()
    before = p.detach().clone()
    opt.step()
    update = p.detach() - before
    assert torch.isfinite(update).all()
    assert abs(float(update[0, 1])) > 0.
    assert float(update.abs().max()) <= lr * 1.00001


def test_puresoap_bound_preserves_consistent_moment_update():
    import torch
    from fizgig.training.soap import SOAP
    torch.manual_seed(19)
    p = torch.nn.Parameter(torch.randn(3, 5))
    q = torch.nn.Parameter(p.detach().clone())
    kw = dict(lr=.00025, max_precond_dim=5, precondition_frequency=100,
              weight_decay=.01)
    safe, native = SOAP([p], **kw), SOAP([q], **kw)
    safe.enable_puresoap()
    # No QR refresh during this trajectory. The mathematical bound
    # already holds, so the safeguard should be inactive.
    for i in range(25):
        g = torch.randn_like(p)
        p.grad, q.grad = g.clone(), g.clone()
        safe.step()
        native.step()
        torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_finite_adapter_health_detects_catastrophic_delta_and_preserves_cancellation(dtype):
    import torch
    from fizgig.training.numerical_safety import NumericalError, require_healthy_adapter
    dtype = getattr(torch, dtype)
    a = torch.full((8, 16), 20., dtype=dtype)
    b = torch.full((12, 8), 20., dtype=dtype)
    def check():
        require_healthy_adapter([("a", a), ("b", b)], "test step",
                                pairs=[("block.attn.wv", "a", "b", a, b, 1.)])
    with pytest.raises(NumericalError, match="effective LoRA delta block.attn.wv"):
        check()
    # Large factor norms alone are not proof of an excessive effective delta.
    b[:, 4:] = -20.
    check()
    b[0, 0] = 2048.
    with pytest.raises(NumericalError, match="adapter factor b"):
        check()
    b[0, 0] = float("nan")
    with pytest.raises(NumericalError, match="adapter factor b"):
        check()


def test_adapter_health_normal_zero_initialized_residual():
    import torch
    from fizgig.training.numerical_safety import require_healthy_adapter
    a = torch.randn(8, 2560) * .02
    b = torch.zeros(1536, 8)
    require_healthy_adapter([("a", a), ("b", b)], "fresh residual",
                            pairs=[("block.0", "a", "b", a, b, 4.)])


@pytest.mark.parametrize("mode", ["permutation", "overlap"])
@pytest.mark.parametrize("shape,cap", [((12, 4), 1), ((12, 4), 4), ((4, 12), 4), ((12, 4), 12)])
def test_puresoap_centered_refresh_and_resume(mode, shape, cap):
    import torch
    from fizgig.training.soap import SOAP
    torch.manual_seed(71)
    p = torch.nn.Parameter(torch.zeros(shape))
    kw = dict(lr=.00025, max_precond_dim=cap, precondition_frequency=3, weight_decay=0.)
    opt = SOAP([p], **kw)
    opt.enable_puresoap(transport=mode, skip_roundtrip=True, telemetry=True)
    base = torch.randn(shape)
    for i in range(11):
        p.grad = base.clone() if i % 4 else torch.zeros_like(p)
        opt.step()
        st = opt.state[p]
        if st["step"]:
            mass = 1. - .95 ** st["step"]
            floor = st["exp_avg"].square() / mass
            # Raw V remains nonnegative and consistent to rounding tolerance.
            assert torch.all(st["exp_avg_sq"] >= 0.)
            assert torch.all(st["exp_avg_sq"] + 2e-6 * (floor + 1e-8) >= floor)
            assert torch.isfinite(p).all()
    assert opt.last_transport_stats["coordinates"] == p.numel()
    q = torch.nn.Parameter(p.detach().clone())
    restored = SOAP([q], **kw)
    restored.enable_puresoap()
    restored.load_state_dict(deepcopy(opt.state_dict()))
    assert restored.puresoap_policy() == ((mode, True),)
    for i in range(7):
        g = torch.randn_like(p)
        p.grad, q.grad = g.clone(), g.clone()
        opt.step()
        restored.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(opt.state[p][key], restored.state[q][key], rtol=0, atol=0)


def test_puresoap_legacy_resume_keeps_guard_policy():
    import torch
    from fizgig.training.soap import SOAP
    p = torch.nn.Parameter(torch.zeros(4, 8))
    opt = SOAP([p], max_precond_dim=8)
    opt.enable_puresoap()
    p.grad = torch.ones_like(p)
    opt.step()
    state = deepcopy(opt.state_dict())
    for g in state["param_groups"]:
        del g["puresoap_transport"]
        del g["puresoap_skip_roundtrip"]
    new = SOAP([p], max_precond_dim=8)
    new.enable_puresoap(transport="permutation", skip_roundtrip=True)
    new.load_state_dict(state)
    assert new.puresoap_policy() == (("guard", False),)


@pytest.mark.parametrize("mode", ["permutation", "overlap"])
def test_puresoap_refresh_preserves_second_moment_energy(mode):
    import torch
    from fizgig.training.soap import SOAP
    torch.manual_seed(23)
    p = torch.nn.Parameter(torch.zeros(5, 3))
    opt = SOAP([p], max_precond_dim=5, precondition_frequency=1)
    opt.enable_puresoap(transport=mode, skip_roundtrip=True)
    p.grad = torch.randn_like(p)
    opt.step()
    s = opt.state[p]
    s["step"] = 4
    mass = 1. - .95 ** 4
    s["exp_avg"].normal_()
    s["exp_avg_sq"].copy_(s["exp_avg"].square() / mass + torch.rand_like(p))
    energy = s["exp_avg_sq"].sum().clone()
    mean = opt.project_back(s["exp_avg"], s)
    opt.update_preconditioner(torch.randn_like(p), s, max_precond_dim=5,
                             transport=mode, skip_roundtrip=True, beta=.95)
    torch.testing.assert_close(s["exp_avg_sq"].sum(), energy, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(opt.project_back(s["exp_avg"], s), mean, rtol=1e-5, atol=1e-6)
    assert torch.all(s["exp_avg_sq"] >= s["exp_avg"].square() / mass - 1e-5)


def test_puresoap_no_roundtrip_keeps_mean_in_fixed_basis():
    import torch
    from fizgig.training.soap import SOAP
    p = torch.nn.Parameter(torch.zeros(5, 3))
    opt = SOAP([p], max_precond_dim=5, precondition_frequency=100)
    opt.enable_puresoap(transport="permutation", skip_roundtrip=True)
    p.grad = torch.randn_like(p)
    opt.step()
    s = opt.state[p]
    s["step"] = 1
    s["exp_avg"].normal_()
    before = s["exp_avg"].clone()
    opt.update_preconditioner(torch.randn_like(p), s, max_precond_dim=5,
                             transport="permutation", skip_roundtrip=True, beta=.95)
    assert torch.equal(s["exp_avg"], before)


@pytest.mark.parametrize("mode", ["permutation", "overlap"])
def test_puresoap_bf16_resume_preserves_fp32_history(mode):
    import torch
    from fizgig.training.soap import SOAP
    torch.manual_seed(91)
    p = torch.nn.Parameter(torch.randn(8, 12).bfloat16())
    kw = dict(lr=.00025, max_precond_dim=12, precondition_frequency=2)
    opt = SOAP([p], **kw)
    opt.enable_puresoap(transport=mode, skip_roundtrip=True)
    for i in range(4):
        p.grad = torch.randn_like(p)
        opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = SOAP([q], **kw)
    resumed.enable_puresoap()
    resumed.load_state_dict(deepcopy(opt.state_dict()))
    assert resumed.puresoap_policy() == ((mode, True),)
    for i in range(5):
        g = torch.randn_like(p)
        p.grad, q.grad = g.clone(), g.clone()
        opt.step()
        resumed.step()
        assert torch.equal(p, q)
        for key in ("exp_avg", "exp_avg_sq"):
            assert resumed.state[q][key].dtype == torch.float32
            assert torch.equal(opt.state[p][key], resumed.state[q][key])


@pytest.mark.parametrize("cap", [1, 512, 1024, 1536, 2048, 2560, 3072])
def test_puresoap_transport_factory_retains_supported_caps(cap, monkeypatch):
    import torch
    from fizgig.training.optimizers import create_optimizer
    monkeypatch.setenv("FIZGIG_PURESOAP_TRANSPORT", "permutation")
    monkeypatch.setenv("FIZGIG_PURESOAP_SKIP_ROUNDTRIP", "1")
    monkeypatch.setenv("FIZGIG_PURESOAP_TELEMETRY", "0")
    p = torch.nn.Parameter(torch.zeros(4, 8))
    opt, _ = create_optimizer("puresoap", [p], .00025, f"max_precond_dim={cap}")
    assert opt.puresoap_policy() == (("permutation", True),)
    assert opt.param_groups[0]["max_precond_dim"] == cap
    p.grad = torch.ones_like(p)
    opt.step()
    for _ in range(11):
        opt.step()
    assert torch.isfinite(p).all()



def test_live_stage_add_and_remove_preserve_started_recipe_and_clock():
    added = [FIRST, dict(SECOND, epochs=1), dict(SECOND, epochs=1), THIRD]
    assert validate_future(OLD, added, completed=2, available=None) == added
    removed = [FIRST, dict(SECOND, epochs=5)]
    assert validate_future(OLD, removed, completed=2, available=VIEWS) == removed
    with pytest.raises(ValueError, match="started stage"):
        validate_future(OLD, removed, completed=4, available=VIEWS)
    with pytest.raises(ValueError, match="total epoch"):
        validate_future(OLD, [FIRST, SECOND], completed=2, available=VIEWS)
    with pytest.raises(ValueError, match="not cached"):
        validate_future(OLD, [FIRST, dict(SECOND, mp=.75, epochs=1), dict(SECOND, epochs=1), THIRD],
                        completed=2, available=VIEWS)
