from unittest.mock import patch
import pytest
import torch
from fizgig.training.epoch_safety import TransactionalEMA, restore_all


@pytest.mark.parametrize("fail", [1, 2, 3, 4])
def test_ema_partial_entry_rollback(fail):
    net = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.Linear(4,2))
    ema = TransactionalEMA(net, .98)
    raw = [p.detach().clone() for p in ema.params]
    ema.shadow = [p.detach().clone()+1 for p in ema.params]
    copy = torch.Tensor.copy_
    calls = [0]
    def injected(p, *args, **kwargs):
        calls[0] += 1
        if calls[0] == fail:
            raise RuntimeError("injected entry failure")
        return copy(p, *args, **kwargs)
    with patch.object(torch.Tensor, "copy_", injected):
        with pytest.raises(RuntimeError, match="injected entry failure"):
            ema.swap_in()
    ema.assert_raw()
    assert all(torch.equal(p, b) for p,b in zip(ema.params, raw))


def test_nesting_and_restoration_failure():
    net = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.Linear(4,2))
    ema = TransactionalEMA(net, .98)
    ema.swap_in()
    with pytest.raises(RuntimeError):
        ema.swap_in()
    ema.swap_out()
    ema.assert_raw()
    ema.swap_in()
    copy = torch.Tensor.copy_
    calls = [0]
    def injected(p, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("injected restore failure")
        return copy(p, *args, **kwargs)
    with patch.object(torch.Tensor, "copy_", injected):
        with pytest.raises(RuntimeError, match="boundary restoration failed"):
            ema.swap_out()
    assert calls[0] == 4 and ema.poisoned
    with pytest.raises(RuntimeError):
        ema.update()


def test_cleanup_attempts_all():
    calls = []
    def fail():
        calls.append(1)
        raise ValueError("injected")
    with pytest.raises(RuntimeError):
        restore_all([("first", fail), ("second", lambda: calls.append(2))])
    assert calls == [1,2]


def test_ring_uncertain_transfer_fails_closed():
    from fizgig.krea2.offloading import LoRAStreamOffloader
    # Exercise actual load path with a copy that writes bytes then raises.
    from types import SimpleNamespace
    off = LoRAStreamOffloader.__new__(LoRAStreamOffloader)
    off.strict_epoch_safety = True
    off.epoch_ring_poisoned = False
    off.stream_idx = [0,1]
    off.in_slot = [0]
    off.ring_flat = [torch.zeros(8, dtype=torch.uint8)]
    off.cpu_flat = {1: torch.ones(8, dtype=torch.uint8)}
    off.cpu_master = {0: []}
    off.ring_param = [[]]
    off.free_event = [None]
    off._bind = lambda *args: None
    def broken(key, dst, src, event):
        dst.copy_(src)
        raise RuntimeError("injected DMA error")
    off.copier = SimpleNamespace(submit=broken)
    with pytest.raises(RuntimeError, match="injected DMA error"):
        off._load(1,0)
    assert off.epoch_ring_poisoned and off.in_slot == [None]
    with pytest.raises(RuntimeError, match="ownership uncertain"):
        off._load(0,0)
    with pytest.raises(RuntimeError, match="ownership uncertain"):
        off.fence_epoch_ring()
