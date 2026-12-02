"""Fail-closed restoration helpers for trainer preview and epoch boundaries."""
import logging
import torch
from .ema import EMAWeights

log = logging.getLogger(__name__)


class RestorationError(RuntimeError):
    """Training state is uncertain: never treat this as a skippable preview failure."""


def guarded_transition(name, action):
    """An operation without a returned rollback token may have partially mutated state."""
    try:
        return action()
    except Exception as exc:
        raise RestorationError("uncertain boundary transition: "+name) from exc


def restore_all(actions):
    """Attempt every independent cleanup; never suppress a failed restoration."""
    errors = []
    for name, action in actions:
        try:
            action()
        except BaseException as exc:
            log.exception("[boundary] restoration failed: %s", name)
            errors.append((name, exc))
    if errors:
        raise RestorationError("boundary restoration failed: " + ", ".join(n for n, _ in errors)) from errors[0][1]


class TransactionalEMA(EMAWeights):
    """Keep FP32 update arithmetic; make swaps non-nestable and fail closed."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.poisoned = False

    def assert_raw(self):
        if self.poisoned or self._backup is not None:
            raise RestorationError("EMA training weights are not verified raw")

    @torch.no_grad()
    def update(self):
        self.assert_raw()
        super().update()

    @torch.no_grad()
    def swap_in(self):
        self.assert_raw()
        self._backup = [p.detach().to("cpu", copy=True) for p in self.params]
        try:
            for p, shadow in zip(self.params, self.shadow):
                p.copy_(shadow)
        except BaseException:
            self.swap_out()
            raise

    @torch.no_grad()
    def swap_out(self):
        if self.poisoned or self._backup is None:
            raise RestorationError("EMA restoration without an active valid transaction")
        def restore(p, backup):
            p.copy_(backup)
            if not torch.equal(p.detach().cpu(), backup):
                raise RuntimeError("EMA raw-weight verification failed")
        try:
            restore_all([(f"EMA parameter {i}", lambda p=p, b=b: restore(p, b))
                         for i, (p, b) in enumerate(zip(self.params, self._backup))])
        except BaseException:
            self.poisoned = True
            raise
        self._backup = None


def optimizer_tensor_state(optimizer):
    """Walk nested SOAP state and PoLoRA's actual stacked pair state, without copying."""
    def walk(owner, path, value):
        if torch.is_tensor(value):
            yield owner, path, value
        elif isinstance(value, dict):
            for k, v in value.items():
                yield from walk(owner, path + (k,), v)
        elif isinstance(value, (list, tuple)):
            for j, v in enumerate(value):
                yield from walk(owner, path + (j,), v)
    for p, state in optimizer.state.items():
        yield from walk(p, (), state)
    if optimizer.__class__.__name__ == 'Polora':
        for j, state in optimizer.pair_state.items():
            yield from walk(optimizer.pairs[j][0], ('pair_state', j), state)


def optimizer_stamp(optimizer):
    """Object identity/version/device/dtype of actual tensor state; no tensor copies."""
    return tuple((id(p), key, id(v), v._version, str(v.device), str(v.dtype), tuple(v.shape))
                 for p, key, v in optimizer_tensor_state(optimizer))


def verify_boundary(dit, net, optimizer, ema, vae, device, training, *, park_vae=True, ring_backing=None):
    ema.assert_raw()
    params = list(net.parameters())
    if {id(p) for p in params} != {id(p) for g in optimizer.param_groups for p in g['params']}:
        raise RuntimeError("boundary optimizer parameter identity mismatch")
    if [id(p) for p in params] != [id(p) for p in ema.params]:
        raise RuntimeError("boundary EMA parameter identity mismatch")
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if any(p.device != device or p.dtype != torch.float32 for p in params):
        raise RuntimeError("boundary parameter device/precision mismatch")
    for p, key, v in optimizer_tensor_state(optimizer):
        diagnostic = (optimizer.__class__.__name__ == 'CompactSOAP'
                      and key == ('refresh_repaired_count',) and v.ndim == 0 and v.dtype == torch.int64)
        diagnostic = diagnostic or (getattr(optimizer, '_research_r13', None) in ('reference','compact')
                      and key in (('tsd_inv_v',), ('tsd_inv_vf',)) and v.ndim == 0 and v.dtype == torch.float64)
        if v.device != p.device or (v.dtype != torch.float32 and not diagnostic):
            raise RuntimeError("boundary optimizer state device/precision mismatch: " + str(key))
    if any(s.device != p.device or s.dtype != torch.float32 for p, s in zip(params, ema.shadow)):
        raise RuntimeError("boundary EMA device/precision mismatch")
    if dit.training != training:
        raise RuntimeError("boundary model training mode mismatch")
    expected_vae = torch.device('cpu') if park_vae else device
    if vae is not None and any(t.device != expected_vae for t in (*vae.parameters(), *vae.buffers())):
        raise RuntimeError("boundary VAE residency mismatch")
    for name in ('speed_lora', 'preview_look'):
        if net.has(name):
            if net._frozen[name]['on'] or any(p.device.type != 'cpu' for w in net.wrapped.values()
                    if name in w.adapters for p in w.adapters[name].parameters()):
                raise RuntimeError("boundary preview adapter not parked/disabled: " + name)
    off = dit.offloader
    off.fence_epoch_ring()
    if ring_backing is not None and tuple((id(x), x.data_ptr()) for x in off.ring_flat) != ring_backing:
        raise RuntimeError("boundary H2D backing identity changed")
    if off.forward_only or len(set(off.in_slot)) != off.B or any(i not in off.stream_idx for i in off.in_slot):
        raise RuntimeError("boundary H2D ring ownership/mode mismatch")
    for i in off.stream_idx:
        masters = off.cpu_master[i]
        if any(p.device.type != 'cpu' for p in masters):
            raise RuntimeError("boundary H2D CPU master moved")
        expected = off.ring_param[off.in_slot.index(i)] if i in off.in_slot else masters
        modules = off._modules(i)
        if len(modules) != len(expected) or any(m.weight is not p for m, p in zip(modules, expected)):
            raise RuntimeError("boundary H2D binding mismatch")
