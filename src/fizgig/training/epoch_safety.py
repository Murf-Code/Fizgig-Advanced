"""Research-only epoch-boundary safety for the ordinary Krea2 FP32 queue."""
import logging
import torch
from .ema import EMAWeights

log = logging.getLogger(__name__)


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
        raise RuntimeError("boundary restoration failed: " + ", ".join(n for n, _ in errors)) from errors[0][1]


class TransactionalEMA(EMAWeights):
    """Keep FP32 update arithmetic; make swaps non-nestable and fail closed."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.poisoned = False

    def assert_raw(self):
        if self.poisoned or self._backup is not None:
            raise RuntimeError("EMA training weights are not verified raw")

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
            raise RuntimeError("EMA restoration without an active valid transaction")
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


def optimizer_stamp(optimizer):
    """Object identity/version/device/dtype of ordinary tensor state; no tensor copies."""
    return tuple((id(p), key, id(v), v._version, str(v.device), str(v.dtype), tuple(v.shape))
                 for p, state in optimizer.state.items() for key, v in state.items() if torch.is_tensor(v))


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
    if any(v.device != p.device or v.dtype != torch.float32 for p, st in optimizer.state.items()
           for v in st.values() if torch.is_tensor(v)):
        raise RuntimeError("boundary optimizer state device/precision mismatch")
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
