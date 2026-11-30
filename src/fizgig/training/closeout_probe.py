"""Research-only sampled optimizer instrumentation; no production defaults."""
import hashlib
import importlib
import math
from pathlib import Path
import time

_R13 = {
    'reference': ('lora_tsd_r13_reference', '866e024c19baf91c75dd1e50cefdb84d325fb1599f761b23637bfd40ab7d961c'),
    'compact': ('lora_tsd_r13_compact', '7cfe16e9ec3915813c9b16fed2a75e1d0629b066b42a62f4d4bdd0c670e2fe3c'),
}

def check_r13_sources():
    for name, expected in _R13.values():
        path = Path(__file__).with_name(name + '.py')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Install the exact recovered Round 13 files with install_tsd_r13.py before queueing closeout.')

def load_r13(mode):
    if mode == 'legacy':
        # Exact historical source from Selective compensation pilot.
        path = Path(__file__).with_name('lora_tsd_legacy.py')
        data = path.read_bytes().replace(b'\r\n', b'\n')
        digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if digest != '481f974d24df96354130683beda7c0e86daa4937':
            raise ValueError('Historical TSD source hash mismatch.')
        return importlib.import_module('fizgig.training.lora_tsd_legacy').LoRATSD
    if mode not in _R13:
        raise ValueError('Unknown Round 13 research variant.')
    check_r13_sources()
    return importlib.import_module('fizgig.training.' + _R13[mode][0]).LoRATSD

def payload(value):
    import torch
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(payload(v) for v in value.values())
    if isinstance(value, (tuple,list)):
        return sum(payload(v) for v in value)
    return 0

class CloseoutProbe:
    def __init__(self, optimizer, device):
        import torch
        self.torch, self.opt, self.device = torch, optimizer, device
        self.counts = dict(whole=0, indexed=0, views=0, pairs=0, max_batch=0, prepasses=0, legacy_steps=0)
        self.samples = []
        self.peaks = (0,0)
        self.sampled = False
        self.cache_bytes = 0
        mode = getattr(optimizer, '_research_r13', None)
        self.legacy = mode == 'legacy'
        self.tsd = mode in ('reference','compact')
        if self.tsd:
            if not optimizer.clips_internally:
                raise ValueError('Round 13 closeout requires internal tangent clipping.')
            original = optimizer._tangent_clip_prepass
            def traced():
                cache = original()
                self.counts['prepasses'] += 1
                self.counts['pairs'] += len(cache)
                if self.sampled:
                    self.cache_bytes = payload(cache)
                return cache
            optimizer._tangent_clip_prepass = traced
        elif not self.legacy:
            optimizer._closeout_counts = self.counts

    def raw_peaks(self):
        c = self.torch.cuda
        return (c.max_memory_allocated(self.device), c.max_memory_reserved(self.device))

    def training_peaks(self):
        return tuple(max(a,b) for a,b in zip(self.peaks,self.raw_peaks()))

    def epoch_reset(self):
        self.peaks = (0,0)
        self.samples = []

    def before(self, update):
        self.sampled = update <= 3 or update % 8 == 0
        if not self.sampled:
            return
        c = self.torch.cuda
        c.synchronize(self.device)
        self.peaks = self.training_peaks()
        self.base = c.memory_allocated(self.device)
        self.cache_bytes = 0
        c.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()

    def after(self, update):
        if self.legacy:
            self.counts['legacy_steps'] += 1
        if not self.sampled:
            return
        c = self.torch.cuda
        c.synchronize(self.device)
        ms = (time.perf_counter() - self.started) * 1000
        alloc, reserved = self.raw_peaks()
        row = dict(update=update, ms=ms, start_allocated_bytes=self.base,
                   peak_allocated_bytes=alloc, peak_reserved_bytes=reserved,
                   extra_allocated_bytes=max(0,alloc-self.base))
        self.peaks = self.training_peaks()
        if self.tsd:
            ratio = float(self.opt.last_tangent_clip_ratio)
            norm = float(self.opt.last_tangent_norm)
            if not self.cache_bytes or not math.isfinite(ratio) or not 0 <= ratio <= 1 or not math.isfinite(norm):
                raise RuntimeError('Invalid TSD internal clipping evidence.')
            row.update(cache_payload_bytes=self.cache_bytes, clip_ratio=ratio, tangent_norm=norm)
        self.samples.append(row)
        self.sampled = False

    def evidence(self):
        return dict(counts=dict(self.counts), samples=list(self.samples))
