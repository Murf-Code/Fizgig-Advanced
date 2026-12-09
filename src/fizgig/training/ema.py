"""Exponential moving average of a trainable adapter — shared by the MiniMax H3 and Krea 2
trainers. Checkpoints and previews are saved from the average; training always runs on the
raw weights (swap_in / swap_out bracket a save or a preview).

Measured on MiniMax H3 (9 Sep 2026, 4-way A/B, 50 epochs, same seed): decay 0.98 sat five
likeness points above EMA-off on the late epochs with half the epoch-to-epoch spread; 0.99
smoothed without lifting the level; 0.995 lagged the run and finished below off."""
from concurrent.futures import ThreadPoolExecutor

import torch


class EMAWeights:
    """Exponential moving average of the trainable adapter — the smooth center of a rough
    trajectory.

    High static LRs take big Adam strides that zigzag around the good solution; the raw
    weights at any single step are one corner of the zigzag, and that roughness reads as
    distortion in samples. The EMA is the running average of the path, so what gets SAVED
    (and previewed) is the center the strides orbit — the standard diffusion-training cure
    for exactly this. Training itself always runs on the raw weights: swap_in/swap_out
    bracket saves and previews only.

    Decay ramps in as min(decay, (1+n)/(10+n)) so the first steps track the weights closely
    instead of anchoring to the zero init. Shadow is fp32 (the adapter is small)."""

    def __init__(self, network, decay: float, ramp: int = 10, *, on_cpu: bool = False):
        self.decay = float(decay)
        self.ramp = int(ramp)        # decay ramps in as min(decay, (1+n)/(ramp+n)); 10 = the default
        self.n = 0
        self.params = [p for p in network.parameters() if p.requires_grad]
        # Inspired by upstream Fizgig #422 (531004f2). This first Advanced
        # implementation uses pinned snapshots and a completion event on the
        # training stream. The CPU worker never reads a pending device transfer.
        self.on_cpu = bool(on_cpu)
        self._job = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fizgig-ema") if self.on_cpu else None
        self._shadow = ([p.detach().to(device="cpu", dtype=torch.float32, copy=True)
                         for p in self.params] if self.on_cpu else
                        [p.detach().clone().float() for p in self.params])
        self._backup = None

    def sync(self):
        """Join the single pending average; retain any error so later reads fail closed."""
        if self._job is not None:
            self._job.result()
            self._job = None

    @property
    def shadow(self):
        # Shared training and VRAM reclaim also read this public list directly.
        self.sync()
        return self._shadow

    @shadow.setter
    def shadow(self, value):
        self.sync()
        self._shadow = value

    def close(self):
        """Drain pending work and release the optional worker."""
        try:
            self.sync()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None

    @staticmethod
    @torch.no_grad()
    def _average(shadows, snapshots, decay):
        for s, p in zip(shadows, snapshots):
            s.mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)

    @torch.no_grad()
    def _snapshots(self):
        """Independent snapshots, with CUDA copies ordered on the current training stream.

        The next optimizer update on that stream cannot race these reads. Only
        one batch can be outstanding: update(), swap_in() and close() join it.
        CPU-only training uses ordinary independent copies.
        """
        snapshots = [torch.empty_like(p, device="cpu", pin_memory=True) if p.is_cuda
                     else p.detach().to(device="cpu", copy=True) for p in self.params]
        streams = {}
        try:
            for p, snap in zip(self.params, snapshots):
                if p.is_cuda:
                    stream = torch.cuda.current_stream(p.device)
                    streams[p.device] = stream
                    snap.copy_(p.detach(), non_blocking=True)
                    p.detach().record_stream(stream)
            events = []
            for stream in streams.values():
                event = torch.cuda.Event()
                event.record(stream)
                events.append(event)
            return snapshots, events
        except BaseException:
            # Drain any copies already submitted before dropping their buffers.
            for stream in streams.values():
                stream.synchronize()
            raise

    def _average_after_copy(self, snapshots, events, decay):
        for event in events:
            event.synchronize()
        self._average(self._shadow, snapshots, decay)

    @torch.no_grad()
    def update(self):
        self.sync()
        if self.on_cpu and self._pool is None:
            raise RuntimeError("CPU EMA has been closed")
        n = self.n + 1
        d = min(self.decay, (1 + n) / (self.ramp + n))
        if self.on_cpu:
            snapshots, events = self._snapshots()
            try:
                self._job = self._pool.submit(self._average_after_copy, snapshots, events, d)
            except BaseException:
                for event in events:
                    event.synchronize()
                raise
        else:
            self._average(self._shadow, self.params, d)
        self.n = n

    @torch.no_grad()
    def swap_in(self):
        """Put the averaged weights into the live network (for a save or a preview).

        The raw-weight backup lives on CPU: swap_in brackets previews, and a clip preview
        is exactly when GPU headroom is scarcest — a GPU-resident backup (~0.6 GB at LoKR
        factor 8) was part of what tipped 32 GB cards back into the Windows VRAM spill."""
        self.sync()
        self._backup = [p.detach().to("cpu", copy=True) for p in self.params]
        for s, p in zip(self.shadow, self.params):
            p.data.copy_(s.to(p.device, p.dtype))

    @torch.no_grad()
    def swap_out(self):
        """Restore the raw training weights. Must always pair with swap_in."""
        for b, p in zip(self._backup, self.params):
            p.data.copy_(b.to(p.device, p.dtype))
        self._backup = None

    @torch.no_grad()
    def reset_from_raw(self):
        """Initialize newly enabled EMA from loaded raw factors without a second shadow list."""
        if self._backup is not None or getattr(self, "poisoned", False):
            raise RuntimeError("cannot reset EMA while raw state is uncertain")
        for shadow, param in zip(self.shadow, self.params):
            shadow.copy_(param.detach())
        self.n = 0

    def state_dict(self):
        shadows = self.shadow
        return {"n": self.n, "decay": self.decay, "ramp": self.ramp,
                "shadow": [s.detach().to("cpu", copy=True) if self.on_cpu else s.detach().cpu()
                           for s in shadows]}

    def load_state_dict(self, sd):
        self.sync()
        if self._backup is not None or getattr(self, "poisoned", False):
            raise RuntimeError("cannot load EMA while raw state is uncertain")
        n = int(sd["n"])
        if n < 0:
            raise ValueError("EMA update count must be nonnegative")
        incoming, shadows = sd["shadow"], self._shadow
        if len(incoming) != len(shadows):
            raise ValueError(f"EMA state has {len(incoming)} tensors, network has "
                             f"{len(shadows)} — different run configuration?")
        # Validate the entire checkpoint before writing anything. In particular,
        # copy_ accepts broadcastable shapes, which are not valid adapter states.
        # No second full shadow allocation is needed for this preflight.
        for i, (t, s) in enumerate(zip(incoming, shadows)):
            if (not isinstance(t, torch.Tensor) or t.shape != s.shape
                    or not t.is_floating_point() or t.layout != torch.strided
                    or t.device.type == "meta"):
                raise ValueError(f"EMA state tensor {i} is incompatible with the network")
        with torch.no_grad():
            for t, s in zip(incoming, shadows):
                s.copy_(t)
        self.n = n
