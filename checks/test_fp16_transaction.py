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
