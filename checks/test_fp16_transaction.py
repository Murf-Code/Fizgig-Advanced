"""CPU tests of the shared FP16 precision and optimizer transaction contract."""
import copy
import pytest
import torch

from fizgig.families.driver import FamilyDriver
from fizgig.training.execution_precision import ExecutionPolicy, LossScaleTransaction


def test_driver_policy_is_local_and_explicit():
    a, b = FamilyDriver(), FamilyDriver()
    assert a.compute_dtype == b.compute_dtype == torch.bfloat16
    with pytest.raises(RuntimeError, match="not been adapted"):
        a.configure_execution(ExecutionPolicy("fp16", "fp16"))
    class Adapted(FamilyDriver):
        fp16_reference = True
    c = Adapted()
    c.configure_execution(ExecutionPolicy("fp16", "fp16"))
    assert c.compute_dtype == torch.float16 and a.compute_dtype == torch.bfloat16
    with pytest.raises(RuntimeError, match="live driver"):
        c.configure_execution(ExecutionPolicy("bf16", "bf16"))


def _params():
    gen = torch.Generator().manual_seed(19)
    return [torch.nn.Parameter(torch.randn(4, 8, generator=gen) * .1),
            torch.nn.Parameter(torch.randn(8, 4, generator=gen) * .1)]


def _loss(params, seed):
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(seed))
    # Explicit low-precision forward, FP32 loss and master weights.
    y = (x.half() @ params[0].half().t()) @ params[1].half().t()
    return y.float().square().mean()


def _step(tx, optimizer, params, seeds, *, overflow=False):
    optimizer.zero_grad(set_to_none=True)
    for seed in seeds:
        tx.scale_loss(_loss(params, seed) / len(seeds)).backward()
    if overflow:
        params[-1].grad[0, 0] = float("inf")
    if not tx.prepare(optimizer):
        return False
    torch.nn.utils.clip_grad_norm_(params, .1)
    optimizer.step()
    tx.finish()
    return True


@pytest.mark.parametrize("kind,args,paired", [
    ("adamw", "", False), ("adamw_me", "", False),
    ("muon", "", False), ("muon_me", "chunk_memory_mib=.01", False),
    ("polora", "compile=False", True), ("polaris_me", "compile=False chunk_memory_mib=.01", True),
    ("lora_tsd", "research_r13=compact", True), ("came", "", False),
    ("adafactor", "", False), ("puresoap", "", False),
])
def test_actual_optimizer_overflow_accumulation_and_resume(kind, args, paired):
    from fizgig.training.optimizers import create_optimizer
    params = _params()
    def make(ps):
        return create_optimizer(kind, [tuple(ps)] if paired else ps, .00045, args)[0]
    opt = make(params)
    tx = LossScaleTransaction("cpu", init_scale=128., growth_interval=2)
    assert _step(tx, opt, params, [1, 2])
    before = [p.detach().clone() for p in params]
    scale = tx.scaler.get_scale()
    state = copy.deepcopy(opt.state_dict())
    assert not _step(tx, opt, params, [3], overflow=True)
    assert tx.scaler.get_scale() == scale / 2
    assert all(torch.equal(p, q) and p.grad is None for p, q in zip(params, before))
    def compare(a, b):
        if torch.is_tensor(a):
            assert torch.equal(a, b)
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                compare(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                compare(x, y)
        else:
            assert a == b
    compare(state, opt.state_dict())
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opt2 = make(resumed)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    tx2 = LossScaleTransaction("cpu", init_scale=1., growth_interval=2)
    tx2.load_state_dict(tx.state_dict())
    for seeds in ([4], [5, 6], [7, 8, 9]):
        assert _step(tx, opt, params, seeds)
        assert _step(tx2, opt2, resumed, seeds)
    assert all(torch.equal(p, q) for p, q in zip(params, resumed))
    assert tx.state_dict() == tx2.state_dict()
    assert tx.committed_updates == tx2.committed_updates == 4
    assert tx.overflow_updates == tx2.overflow_updates == 1
    compare(opt.state_dict(), opt2.state_dict())


def test_manual_replay_scaling_matches_ordinary_and_partial_window():
    a, b = _params(), _params()
    oa, ob = torch.optim.SGD(a, lr=.1), torch.optim.SGD(b, lr=.1)
    ta, tb = LossScaleTransaction("cpu", init_scale=128), LossScaleTransaction("cpu", init_scale=128)
    for seed in [1, 2, 3]:
        la, lb = _loss(a, seed), _loss(b, seed)
        ta.scale_loss(la/3).backward()
        (lb * (tb.replay_scale(lb) / 3)).backward()
    assert ta.prepare(oa) and tb.prepare(ob)
    for p, q in zip(a, b):
        assert torch.equal(p.grad, q.grad)
    oa.step(); ob.step(); ta.finish(); tb.finish()
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_checkpoint_guard_and_double_unscale():
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=.1)
    tx = LossScaleTransaction("cpu", init_scale=16.)
    tx.scale_loss(p.sum()).backward()
    with pytest.raises(RuntimeError, match="unsettled"):
        tx.state_dict()
    assert tx.prepare(opt)
    with pytest.raises(RuntimeError):
        tx.prepare(opt)
    opt.step()
    tx.finish()
    assert tx.state_dict()["scale"] == 16.


@pytest.mark.parametrize("on_cpu", [False, True])
def test_overflow_leaves_ema_and_scheduler_at_last_committed_update(on_cpu):
    from fizgig.training.ema import EMAWeights
    params = _params()
    network = torch.nn.ParameterList(params)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9)
    ema = EMAWeights(network, decay=.98, on_cpu=on_cpu)
    tx = LossScaleTransaction("cpu", init_scale=32.)
    try:
        assert _step(tx, optimizer, params, [1])
        scheduler.step()
        ema.update()
        before = copy.deepcopy(ema.state_dict())
        before_scheduler = copy.deepcopy(scheduler.state_dict())
        # Reference caller contract: only committed updates advance EMA/scheduler.
        if _step(tx, optimizer, params, [2], overflow=True):
            scheduler.step()
            ema.update()
        assert ema.n == before["n"]
        assert all(torch.equal(a, b) for a, b in zip(ema.shadow, before["shadow"]))
        assert scheduler.state_dict() == before_scheduler
        assert _step(tx, optimizer, params, [3])
        scheduler.step()
        ema.update()
        assert ema.n == before["n"] + 1
        assert scheduler.last_epoch == before_scheduler["last_epoch"] + 1
    finally:
        ema.close()


def test_fp16_preference_contract():
    from fizgig.execution_preferences import PIN_KEY, pin_execution, require_live_execution
    assert pin_execution({PIN_KEY: "fp16"}, "auto")[PIN_KEY] == "auto"
    assert pin_execution({}, "fp16", previous={PIN_KEY: "bf16"})[PIN_KEY] == "bf16"
    assert pin_execution({}, "fp16", resume=True)[PIN_KEY] == "bf16"
    assert require_live_execution("auto") == "auto"
    with pytest.raises(RuntimeError, match="qualification"):
        require_live_execution("fp16")


@pytest.mark.parametrize("kind", ["sdxl", "zimage", "zimage_base"])
def test_family_reference_policy(kind):
    from fizgig.families.registry import get
    drv = get(kind).load_driver()
    drv.configure_execution(ExecutionPolicy("fp16", "fp16"))
    assert drv.compute_dtype == torch.float16
    assert drv.execution_dtype(torch.bfloat16) == torch.float16
    drv.enable_loss_scaling("cpu")
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=.1)
    drv.backward_loss(p.sum())
    tx = drv._loss_scale_transaction
    assert tx.prepare(opt)
    assert torch.equal(p.grad, torch.ones(2))
    opt.step()
    tx.finish()


def test_fp16_fp8_dequant_reference():
    from fizgig.modules.fp8 import _FP8DequantLinear, _dequant_fp8_weight
    w = torch.tensor([[1., -2., 3., 4.], [2., 1., -1., .5]]).to(torch.float8_e4m3fn)
    for scale in (torch.tensor(.25, dtype=torch.bfloat16),
                  torch.tensor([[[.25], [.5]], [[.5], [.25]]], dtype=torch.bfloat16)):
        got = _dequant_fp8_weight(w, scale, "cpu", torch.float16)
        ref = (w.float() * scale.float()).half() if scale.ndim < 3 else (
            w.float().reshape(2, 2, 2) * scale.float()).reshape(2, 4).half()
        assert torch.equal(got, ref)
        x = torch.ones(3, 4, dtype=torch.float16, requires_grad=True)
        y = _FP8DequantLinear.apply(x, w, scale)
        assert torch.equal(y, torch.nn.functional.linear(x, ref))
        y.sum().backward()
        assert torch.equal(x.grad, torch.ones_like(y) @ ref)


def test_fp16_nf4_source_preserves_fp16():
    from fizgig.modules.nf4 import _dequantize_source_weight
    m = torch.nn.Linear(4, 2, bias=False, dtype=torch.float16)
    with torch.no_grad():
        m.weight.fill_(1.0009765625)
    assert torch.equal(_dequantize_source_weight(m, torch.float16), m.weight)
    assert not torch.equal(_dequantize_source_weight(m).half(), m.weight)


def test_live_update_closure_skips_overflow_before_optimizer_ema_and_scheduler():
    import ast
    import logging
    from pathlib import Path
    from types import SimpleNamespace
    from fizgig.training.numerical_safety import checked_clip_grad_norm
    from fizgig.training.optimizers import owns_its_rate
    path = Path(__file__).resolve().parents[1] / "src/fizgig/families/train.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == "_train_family")
    update = next(x for x in fn.body if isinstance(x, ast.FunctionDef) and x.name == "_update")
    factory = ast.parse("def factory(pending):\n    _window_images = 0\n    return _update, lambda: pending\n")
    factory.body[0].body.insert(0, update)
    ast.fix_missing_locations(factory)
    p = torch.nn.Parameter(torch.ones(2))
    params = [p]
    optimizer = torch.optim.SGD(params, lr=.1, momentum=.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9)
    class Driver(FamilyDriver):
        fp16_reference = True
    driver = Driver()
    driver.configure_execution(ExecutionPolicy("fp16", "fp16"))
    driver.enable_loss_scaling("cpu")
    driver.backward_loss(p.sum() / 4)
    p.grad[0] = float("inf")
    events = []
    ns = dict(sf_weights=None, _batched_krea=False, _image_accum=False, ftr=None, slider=False,
              accum=4, params=params, lr_acc=[1.], global_step=1, optimizer=optimizer,
              checked_clip_grad_norm=checked_clip_grad_norm, max_grad_norm=0., owns_its_rate=owns_its_rate,
              _polora=False, driver=driver, selective_global_replay=False, vesper_candidate=False,
              selective_compensation=False, logger=logging.getLogger(__name__),
              require_finite_tensors=lambda *a: None, scheduler=scheduler, catching=[False], share_now=[None],
              ema=SimpleNamespace(update=lambda: events.append("ema")))
    optimizer.register_step_pre_hook(lambda *_: events.append("step"))
    exec(compile(factory, str(path), "exec"), ns)
    flush, remaining = ns["factory"](1)
    before = scheduler.last_epoch
    assert flush() is False and remaining() == 0
    assert not events and not optimizer.state and scheduler.last_epoch == before
    assert p.grad is None and torch.equal(p, torch.ones(2))
    driver.backward_loss(p.sum() / 4)
    ns["lr_acc"].append(1.)
    flush, remaining = ns["factory"](1)
    assert flush() is True and remaining() == 0
    assert events == ["step", "ema"] and scheduler.last_epoch == before + 1


def test_sdxl_fp16_forward_conditioning_and_gradients():
    from fizgig.sdxl.driver import SDXLDriver
    class MiniUNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, dtype=torch.float16)
        def forward(self, x, t, encoder_hidden_states, added_cond_kwargs, return_dict):
            assert x.dtype == encoder_hidden_states.dtype == torch.float16
            assert all(v.dtype == torch.float16 for v in added_cond_kwargs.values())
            return (self.proj(x),)
    driver = SDXLDriver()
    driver.configure_execution(ExecutionPolicy("fp16", "fp16"))
    model = MiniUNet()
    cond = {"hidden_states": torch.ones(1, 2, 4), "pooled": torch.ones(1, 4)}
    y = driver._unet(model, torch.ones(1, 2, 4), torch.tensor([3]), cond, 64, 64)
    y.float().square().mean().backward()
    assert y.dtype == torch.float16 and torch.isfinite(model.proj.weight.grad).all()


def test_zimage_fp16_miniature_training_graph():
    from fizgig.zimage.driver import ZImageDriver
    from fizgig.zimage.model import ZImageTransformer2DModel
    torch.manual_seed(7)
    model = ZImageTransformer2DModel(in_channels=16, dim=64, n_layers=1, n_refiner_layers=1,
             n_heads=4, n_kv_heads=4, cap_feat_dim=24, axes_dims=(8,4,4), axes_lens=(64,32,32))
    for p in model.parameters():
        torch.nn.init.normal_(p, std=.025)
    # FP32 master parameters; autocast supplies actual low precision compute.
    driver = ZImageDriver()
    driver.configure_execution(ExecutionPolicy("fp16", "fp16"))
    driver.enable_loss_scaling("cpu")
    x = torch.randn(1,16,8,8)
    cond = {"cap": torch.randn(5,24)}
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    tx = driver._loss_scale_transaction
    initial = [p.detach().clone() for p in model.parameters()]
    # An overflow at a large initial scale is legitimate. Verify recovery
    # without parameter mutation or an optimizer update during rejected steps.
    for attempt in range(16):
        with torch.autocast("cpu", dtype=torch.float16):
            loss, _ = driver.training_loss(model, x, cond, torch.Generator().manual_seed(12))
        assert torch.isfinite(loss)
        driver.backward_loss(loss)
        if tx.prepare(opt):
            assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            opt.step()
            tx.finish()
            break
        assert not opt.state
        assert all(torch.equal(p, q) for p, q in zip(model.parameters(), initial))
    else:
        pytest.fail("FP16 Z-Image did not recover after dynamic scaling backoff")


def test_old_scaler_state_and_invalid_transaction_counters():
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=.1)
    tx = LossScaleTransaction("cpu", init_scale=16.)
    tx.scale_loss(p.sum()).backward()
    assert tx.prepare(opt)
    opt.step()
    tx.finish()
    saved = tx.state_dict()
    assert saved["committed_updates"] == 1 and saved["overflow_updates"] == 0
    legacy = {k: v for k, v in saved.items() if k not in ("committed_updates", "overflow_updates")}
    restored = LossScaleTransaction("cpu")
    restored.load_state_dict(legacy)
    assert restored.scaler.get_scale() == 16.
    assert restored.committed_updates == restored.overflow_updates == 0
    with pytest.raises(ValueError, match="counters"):
        restored.load_state_dict({**saved, "committed_updates": -1})
