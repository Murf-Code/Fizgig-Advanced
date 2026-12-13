"""Krea 2 FP16 miniature real-graph feature checks. No full fine-tuning or GPU claims."""
import copy

import pytest
import torch

from fizgig.families.lora import FamilyLoRA, LoKR
from fizgig.families.registry import get
from fizgig.training.execution_precision import ExecutionPolicy, LossScaleTransaction
from fizgig.training.optimizers import create_optimizer, polora_pairs
from test_krea2_global_replay import _tiny_dit, _polora_lora_dit, _replay_inputs


def driver():
    d = get("krea2").load_driver()
    d.configure_execution(ExecutionPolicy("fp16", "fp16"))
    return d


@pytest.mark.parametrize("kind", ["lora", "lokr"])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_standard_native_adapter_save_reload_resume_and_preview(tmp_path, kind, checkpointed):
    torch.manual_seed(91)
    base = _tiny_dit(patch=2).requires_grad_(False)
    before = copy.deepcopy(base)
    d = driver()
    model = copy.deepcopy(base)
    if checkpointed:
        model.train()
        model.enable_gradient_checkpointing()
    net = FamilyLoRA(model, d)
    net.add_trainable(4, 4, blocks={"block_0", "block_1"}, kind=kind, factor=4)
    ps = net.parameters()
    assert ps and all(p.dtype == torch.float32 for p in ps)
    opt = torch.optim.AdamW(ps, lr=.001)
    tx = LossScaleTransaction("cpu", init_scale=16.)
    x, cond = _replay_inputs()

    def update(model, net, d, opt, tx, seed):
        opt.zero_grad(set_to_none=True)
        loss, _ = d.training_loss(model, x, cond, torch.Generator().manual_seed(seed))
        assert torch.isfinite(loss)
        tx.scale_loss(loss).backward()
        assert tx.prepare(opt)
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert grads and all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in grads)
        opt.step()
        tx.finish()

    update(model, net, d, opt, tx, 11)
    update(model, net, d, opt, tx, 12)
    state = tmp_path / "state.safetensors"
    export = tmp_path / "export.safetensors"
    net.save_training_state(str(state))
    net.save(str(export))
    d2 = driver()
    restored = copy.deepcopy(before)
    if checkpointed:
        restored.train()
        restored.enable_gradient_checkpointing()
    net2 = FamilyLoRA(restored, d2)
    net2.add_trainable(4, 4, blocks={"block_0", "block_1"}, kind=kind, factor=4)
    assert net2.load_trainable(str(state), strict=True, native_split=True) > 0
    opt2 = torch.optim.AdamW(net2.parameters(), lr=.001)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    tx2 = LossScaleTransaction("cpu")
    tx2.load_state_dict(tx.state_dict())
    update(model, net, d, opt, tx, 13)
    update(restored, net2, d2, opt2, tx2, 13)
    assert all(torch.equal(a, b) for a, b in zip(net.parameters(), net2.parameters()))
    assert tx.state_dict() == tx2.state_dict()
    assert tx.committed_updates == 3

    # Exported inference format is loaded as an actual frozen adapter.
    render = copy.deepcopy(before).eval()
    inference = FamilyLoRA(render, d2)
    assert inference.add_file(str(export), "preview") > 0
    with torch.no_grad():
        out = d2.generate(render, cond, 32, 32, steps=2, seed=7,
                          cfg=1., noise=x)
        guided = d2.generate(render, cond, 32, 32, steps=2, seed=7,
                             cfg=3., neg_cond={**cond, "hidden_states": -cond["hidden_states"]}, noise=x)
    assert out.shape == guided.shape == (1, 2, 1, 4, 4)
    assert out.dtype == guided.dtype == torch.float16
    assert torch.isfinite(out).all() and torch.isfinite(guided).all()
    assert not torch.equal(out.squeeze(2), x.half())


def test_lokr_factor_gradients_do_not_overflow_before_master_cast():
    module = LoKR(16, 16, factor=4)
    with torch.no_grad():
        module.lokr_w1.fill_(1)
        module.lokr_w2.zero_()
    x = torch.full((32, 16), 100., dtype=torch.float16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.float16):
        y = module(x)
    (y.float().sum() * 100).backward()
    assert module.lokr_w2.grad.dtype == torch.float32
    assert module.lokr_w2.grad.min() > torch.finfo(torch.float16).max
    assert torch.isfinite(module.lokr_w2.grad).all()
    assert torch.equal(module.lokr_w2.grad, torch.full_like(module.lokr_w2, 5120000.))


@pytest.mark.parametrize("scale", [0., 1e-8, 1., 1e6])
def test_turing_newton_schulz_no_bf16_dependency(monkeypatch, scale):
    from fizgig.training import muon, muon_me
    monkeypatch.setattr(muon, "_native_bf16_ns", lambda device: False)
    x = torch.randn(3, 16, 4, generator=torch.Generator().manual_seed(13)) * scale
    coeff = (muon.DEFAULT_A, muon.DEFAULT_B, muon.DEFAULT_C)
    a = muon._zeropower_batched(x, coeff, 5, muon.EPS)
    b = muon_me.ns(x, coeff, 5, muon.EPS)
    c = torch.stack([muon._zeropower_via_newtonschulz(v, coeff, 5, muon.EPS) for v in x])
    assert a.dtype == b.dtype == c.dtype == torch.float16
    assert torch.isfinite(a).all() and torch.isfinite(c).all()
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(a, c, rtol=.025, atol=.006)
    if scale:
        assert a.abs().max() > 0


# The CPU suite deliberately avoids pretending paged/native bitsandbytes
# and GPU-only ME dispatch can be qualified by CPU fallback.
@pytest.mark.parametrize("kind,args,lr", [
    ("adamw", "", .001), ("adamw_me", "", .001),
    ("muon", "", .00045), ("muon_me", "chunk_memory_mib=.01", .00045),
    ("polora", "compile=False", .02), ("polaris_me", "compile=False chunk_memory_mib=.01", .02),
    ("lora_tsd", "", .005), ("lora_tsd", "research_r13=compact", .005),
    ("came", "", .00045), ("adafactor", "", .00045),
    ("soap", "", .00025), ("puresoap", "", .00025),
    ("automagic3", "", 1e-6), ("automagic4", "", 1e-6), ("prodigy", "", 1.0),
    ("prodigyplus", "", 1.0),
])
@pytest.mark.parametrize("method", ["standard", "global_replay"])
def test_fp16_real_krea_optimizer_updates(kind, args, lr, method, monkeypatch):
    from fizgig.training import muon
    from fizgig.training.optimizer_metadata import PAIR_OPTIMIZERS
    monkeypatch.setattr(muon, "_native_bf16_ns", lambda device: False)
    torch.manual_seed(123)
    dit, net = _polora_lora_dit(layers=2)
    d = driver()
    d.set_options({"training_method": method})
    pairs = polora_pairs(net)
    ps = [p for pair in pairs for p in pair]
    opt, label = create_optimizer(kind, pairs if kind in PAIR_OPTIMIZERS else ps, lr, args)
    assert "fallback" not in label.lower()
    tx = LossScaleTransaction("cpu", init_scale=16.)
    x, cond = _replay_inputs()
    before = [p.detach().clone() for p in ps]
    for seed in (11, 12, 13):
        opt.zero_grad(set_to_none=True)
        loss, _ = d.training_loss(dit, x, cond, torch.Generator().manual_seed(seed))
        if d.global_replay:
            d.backward_training_loss(tx.replay_scale(loss))
        else:
            tx.scale_loss(loss).backward()
        assert tx.prepare(opt)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps)
        opt.step()
        tx.finish()
        assert all(torch.isfinite(p).all() for p in ps)
    assert tx.committed_updates == 3
    assert any(not torch.equal(p, old) for p, old in zip(ps, before))


@pytest.mark.parametrize("blockwise", [False, True])
def test_native_krea_fp8_projection_preserves_small_scales(blockwise):
    from fizgig.krea2.fp8_optimization_utils import apply_fp8_monkey_patch
    from fizgig.krea2.utils import _make_krea2_comfy_fp8_split_hook

    model = torch.nn.Sequential(torch.nn.Linear(4, 2, bias=False))
    weights = torch.full((2, 4), 448.).to(torch.float8_e4m3fn)
    scale = torch.full((2, 2, 1) if blockwise else (2,), 1e-9, dtype=torch.float32)
    hook = _make_krea2_comfy_fp8_split_hook(torch.float16, expected={"0.weight"})
    keys, values = hook("0.weight_scale", scale)
    assert keys == ["0.scale_weight"] and values[0].dtype == torch.float32
    state = {"0.weight": weights, keys[0]: values[0]}
    apply_fp8_monkey_patch(model, state, compute_dtype=torch.float16)
    model.requires_grad_(False)
    model.load_state_dict(state, assign=True)
    assert model[0].weight.dtype == torch.float8_e4m3fn
    assert model[0].scale_weight.dtype == torch.float32
    x = torch.full((3, 4), 100., dtype=torch.float16, requires_grad=True)
    expected = (weights.float() * 1e-9).half()
    y = model(x)
    assert torch.equal(y, torch.nn.functional.linear(x, expected))
    assert (y > 0).all() and y.dtype == torch.float16
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(y) @ expected)


@pytest.mark.parametrize("mode", ["prompt_slider", "image_pair_slider", "dop", "masked_prior"])
def test_fp16_krea2_specialized_backward_paths(mode):
    from fizgig.families.train import _prompt_slider_step, _dop_step, _MaskPrior
    from fizgig.families.lora import TRAINABLE
    torch.manual_seed(112)
    d = driver()
    model = _tiny_dit(patch=2).requires_grad_(False).train()
    model.enable_gradient_checkpointing()
    net = FamilyLoRA(model, d)
    net.add_trainable(4, 4, blocks={"block_0", "block_1"})
    for w in net.wrapped.values():
        if TRAINABLE in w.adapters:
            torch.nn.init.normal_(w.adapters[TRAINABLE][1].weight, std=.02)
    d._loss_scale_transaction = tx = LossScaleTransaction("cpu", init_scale=16.)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    x, cond = _replay_inputs()
    gen = torch.Generator().manual_seed(47)
    before = [p.detach().clone() for p in net.parameters()]
    mask = torch.ones(1, 1, 4, 4)
    mask[..., :2] = .1
    if mode == "prompt_slider":
        enc = [cond, {**cond, "hidden_states": -cond["hidden_states"]},
               {**cond, "hidden_states": cond["hidden_states"] * .5}]
        loss, _, anchor = _prompt_slider_step(d, model, net, x, enc, gen, guidance=3.,
                                              min_t=.1, max_t=.9, anchor=enc[2])
        assert anchor is not None and anchor >= 0
    elif mode == "image_pair_slider":
        loss = 0.
        try:
            for m, a, b in ((1., x, x.flip(-1)), (-1., x.flip(-1), x)):
                net.set_trainable_multiplier(m)
                pole, _ = d.training_loss(model, a, cond, gen, diff_ref=b, diff_weight=.5, loss_mask=mask)
                d.backward_loss(.5 * pole)
                loss += .5 * float(pole.detach())
        finally:
            net.set_trainable_multiplier(1.)
    elif mode == "dop":
        loss = _dop_step(d, model, net, x, cond, gen, weight=1., min_t=.1, max_t=.9, accum=1)
    else:
        prior = _MaskPrior(d, model, net, .7, False)
        value, _ = d.training_loss(model, x, cond, gen, loss_mask=mask, prior=prior)
        d.backward_loss(value)
        loss = float(value.detach())
    assert torch.isfinite(torch.tensor(loss))
    assert tx.prepare(opt)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    opt.step()
    tx.finish()
    assert any(not torch.equal(p, old) for p, old in zip(net.parameters(), before))
    assert all(net.wrapped[name].scales[TRAINABLE] == scale
               for name, scale in net._trainable_scale.items())
