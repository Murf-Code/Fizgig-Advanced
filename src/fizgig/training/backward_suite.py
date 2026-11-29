"""Round 8 isolated backward experiments. No optimizer integration."""
from contextlib import contextmanager
from pathlib import Path
import json
import math
import torch
import torch.nn.functional as F

FEATURES = ('dequant', 'grad-offload', 'rmsnorm', 'lora-temp', 'swiglu')
SUITE_NAMES = tuple('suite-'+x for x in ('control', 'repeat', *FEATURES, 'combined', 'swap16', 'followup16', 'swap15'))
FOLLOWUP_FEATURES = ('dequant', 'grad-offload', 'rmsnorm', 'swiglu')
PERFORMANCE_FEATURES = ('dequant', 'rmsnorm', 'swiglu')
UPDATE_CASES = {'r9-control18': (18, ()), 'r9-repeat18': (18, ()),
                'r9-perf-fp32-18': (18, PERFORMANCE_FEATURES),
                'r9-perf-bf16-18': (18, PERFORMANCE_FEATURES),
                'r9-perf-bf16-16': (16, PERFORMANCE_FEATURES)}
QUALITY_CASES = {'r9b-control21': (21, ()), 'r9b-repeat21': (21, ()),
                 'r9b-clear21': (21, ()), 'r9b-clear-perf21': (21, PERFORMANCE_FEATURES)}
EARLY_CLEAR_CASES = {'r9b-clear21', 'r9b-clear-perf21'}
UPDATE_CASES.update(QUALITY_CASES)
from fizgig.web.memory_benchmark import ALL_FULL_QUALITY_NAMES as FULL_QUALITY_CASES, HIGHRES_CASES



def choose_full_quality(case, output_dir, park_vae=None):
    if case not in FULL_QUALITY_CASES:
        raise ValueError('invalid full-quality arm')
    runs = {r['case']: r for r in json.loads((Path(output_dir).parent/'matrix-geometry-report.json').read_text(encoding='utf-8'))['runs']}
    if case in HIGHRES_CASES:
        from fizgig.web.memory_benchmark import highres_gate, quality_control, verify_full_quality
        if type(park_vae) is not bool or runs.get(case, {}).get('settings', {}).get('__geometry_park_vae') is not park_vae:
            raise RuntimeError('ROUND9Q GATE: unmatched VAE residency setting; requeue v3')
        if runs.get(case, {}).get("settings", {}).get("__geometry_full_validation") is True or "cuda-boundary-check" in runs:
            from fizgig.web.full_validation import prerequisite
            problem = prerequisite(runs, case)
            if problem:
                raise RuntimeError("ROUND9Q GATE: "+problem)
        problem = highres_gate(case, runs)
        if problem:
            raise RuntimeError('ROUND9Q GATE: '+problem)
        control = quality_control(case)
        if control and (runs.get(control, {}).get('status') != 'finished'
                        or verify_full_quality(control, runs[control])):
            raise RuntimeError('ROUND9Q GATE: matched high-resolution control did not pass evidence checks')
        from fizgig.web.memory_benchmark import quality_combined
        return PERFORMANCE_FEATURES if quality_combined(case) else ()
    for name in QUALITY_CASES:
        run = runs[name]
        if run.get('status') != 'finished' or (run.get('feasibility') or {}).get('updates') != 20:
            raise RuntimeError('ROUND9Q GATE: incomplete short arm '+name)
    from fizgig.web.memory_benchmark import verify_common_gradient, verify_full_quality
    problem = verify_common_gradient(runs['r9b-repeat21'])
    if problem:
        raise RuntimeError('ROUND9Q GATE: '+problem)
    if case == 'r9q-combined21':
        control = runs['r9q-control21']
        if control.get('status') != 'finished' or verify_full_quality('r9q-control21',control):
            raise RuntimeError('ROUND9Q GATE: full control did not pass evidence checks')
    return PERFORMANCE_FEATURES if case == 'r9q-combined21' else ()



def forward_gradient_inventory(optimizer, params, pending, enabled):
    def payload():
        return sum(p.grad.numel()*p.grad.element_size() for p in params if p.grad is not None)
    before = payload()
    if enabled and pending == 0:
        optimizer.zero_grad(set_to_none=True)
    after = payload()
    if enabled and pending == 0 and after:
        raise RuntimeError('Round 9B early gradient clear incomplete')
    return dict(before=before, after=after, pending=pending, early_clear=enabled)



def choose_updates(case, output_dir, swap):
    expected, features = UPDATE_CASES[case]
    if int(swap) != expected:
        raise ValueError('Round 9 swap mismatch')
    if case in ('r9-control18','r9b-control21'):
        return features
    runs = {r['case']: r for r in json.loads((Path(output_dir).parent/'matrix-geometry-report.json').read_text(encoding='utf-8'))['runs']}
    def complete(name):
        r = runs[name]
        if (r.get('status') != 'finished' or (r.get('feasibility') or {}).get('updates',0) != 20
            or len(r.get('pair_steps', [])) != 20 or len(r.get('pair_complete', [])) != 1):
            raise RuntimeError('ROUND9 GATE: incomplete matched arm '+name)
        return r
    if case in QUALITY_CASES:
        complete('r9b-control21')
        if case != 'r9b-repeat21':
            complete('r9b-repeat21')
        return features
    complete('r9-control18')
    if case != 'r9-repeat18':
        complete('r9-repeat18')
    if case == 'r9-perf-bf16-16':
        prior = complete('r9-perf-bf16-18')
        perf = prior.get('performance', {})
        if (perf.get('vram_source') != 'nvml_device_used' or not perf.get('vram_total_gb')
            or not perf.get('vram_peak_gb') or perf['vram_total_gb']-perf['vram_peak_gb'] < 1.1):
            raise RuntimeError('ROUND9 GATE: 16 swaps needs 1.1 GiB sampled headroom at 18')
        if any(row.get('pressure_after',{}).get(k,0) for row in prior.get('memory_phases',[]) for k in ('num_alloc_retries','num_ooms')):
            raise RuntimeError('ROUND9 GATE: allocator pressure at 18 swaps')
    return features


def dequant(w, scale, dtype):
    if w.dtype != torch.int8 or dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError('suite requires INT8 source and floating compute dtype')
    return w.to(dtype).mul_(scale.reshape(-1, 1).to(dtype))


class RecomputeRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, eps):
        ctx.save_for_backward(x, scale)
        ctx.eps = eps
        return F.rms_norm(x.float(), (x.shape[-1],), eps=eps, weight=scale.float()+1.).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, scale = ctx.saved_tensors
        with torch.enable_grad():
            v = x.detach().requires_grad_(True)
            y = F.rms_norm(v.float(), (v.shape[-1],), eps=ctx.eps, weight=scale.float()+1.).to(v.dtype)
            dx, = torch.autograd.grad(y, v, g)
        return dx, None, None


class SwiProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        return F.silu(gate).mul_(up)

    @staticmethod
    def backward(ctx, g):
        gate, up = ctx.saved_tensors
        return torch.ops.aten.silu_backward(g * up, gate), g * F.silu(gate)


def lora_forward(ctx, x, wd, wu, scale):
    xd = F.linear(x, wd.to(x.dtype))
    out = F.linear(xd, wu.to(x.dtype)).mul_(scale)
    ctx.save_for_backward(x, xd, wd, wu)
    ctx.scale = scale
    return out


@contextmanager
def research_ops(features):
    # Research diagnostics only; restore even on failure.
    from fizgig.modules.int8_train import _Int8FrozenLinear
    from fizgig.families.lora import _LoraLowp
    from fizgig.krea2.model import RMSNorm, SwiGLU
    originals = []
    def patch(cls, name, value):
        originals.append((cls, name, cls.__dict__[name]))
        setattr(cls, name, value)
    try:
        if 'dequant' in features:
            original = _Int8FrozenLinear.backward
            def backward(ctx, grad_out):
                w, scale, rot, _ = ctx.saved_tensors
                if rot is not None:
                    return original(ctx, grad_out)
                g = grad_out.reshape(-1, grad_out.shape[-1])
                bias = g.sum(dim=0).to(grad_out.dtype) if ctx.needs_bias_grad else None
                dx = g @ dequant(w, scale, grad_out.dtype)
                return dx.reshape(*ctx.orig_shape), None, None, bias, None, None
            patch(_Int8FrozenLinear, 'backward', staticmethod(backward))
        if 'rmsnorm' in features:
            original_rms = RMSNorm.forward
            def rms(self, x):
                if self.scale.requires_grad or not torch.is_grad_enabled() or not x.requires_grad:
                    return original_rms(self,x)
                return RecomputeRMS.apply(x,self.scale,self.eps)
            patch(RMSNorm,'forward',rms)
        if 'lora-temp' in features:
            patch(_LoraLowp,'forward',staticmethod(lora_forward))
        if 'swiglu' in features:
            def swiglu(self,x):
                return self.down(SwiProduct.apply(self.gate(x),self.up(x)))
            patch(SwiGLU,'forward',swiglu)
        yield
    finally:
        for cls,name,value in reversed(originals): setattr(cls,name,value)


class GradientStash:
    """One backward only; CPU FP32 copies, synchronous, no accumulation/update."""
    def __init__(self, params, enabled, cap=1024*2**20):
        self.params, self.enabled, self.cap = params, enabled, cap
        self.saved, self.handles, self.bytes = {}, [], 0
    def __enter__(self):
        if self.enabled:
            total = sum(p.numel()*p.element_size() for p in self.params)
            if total > self.cap or any(p.dtype != torch.float32 or p.grad is not None for p in self.params):
                raise RuntimeError('gradient stash requires fresh FP32 grads within host cap')
            try:
                for p in self.params: self.handles.append(p.register_post_accumulate_grad_hook(self._hook))
            except BaseException:
                self.__exit__(None,None,None)
                raise
        return self
    def _hook(self,p):
        if id(p) in self.saved or p.grad is None:
            raise RuntimeError('gradient stash expects one accumulation per parameter')
        g = p.grad.detach().to('cpu',copy=True)
        self.saved[id(p)] = g
        self.bytes += g.numel()*g.element_size()
        p.grad = None
    def __exit__(self,*args):
        for h in self.handles: h.remove()
        self.handles.clear()
    def read(self,p):
        if self.enabled: return self.saved.pop(id(p))
        if p.grad is None: raise RuntimeError('missing fixed gradient')
        return p.grad.detach().to('cpu',copy=True)
    def evidence(self):
        if self.enabled and (len(self.saved)!=len(self.params) or any(p.grad is not None for p in self.params)):
            raise RuntimeError('incomplete gradient stash')
        return dict(enabled=self.enabled,bytes=self.bytes,cap=self.cap,count=len(self.saved))


def pooled(row):
    ms=row['metrics'].values()
    r=sum(x['reference']**2 for x in ms)
    e=sum(x['error']**2 for x in ms)
    return math.sqrt(e/r) if r else (0. if e==0 else math.inf)


def passes(run, controls, *, require_saving=True):
    if run.get('status')!='finished' or len(run.get('fixed_trials',[]))!=4:
        return False,'incomplete arm'
    if len(controls)!=2 or any(c.get('status')!='finished' or len(c.get('fixed_trials',[]))!=4 for c in controls):
        return False,'incomplete controls'
    rows=run['fixed_trials']; refs=controls[0]['fixed_trials']
    for row,ref in zip(rows,refs):
        if not row.get('output_matches_reference') or any(row.get(k)!=ref.get(k) for k in ('input_sha256','factor_sha256','output_sha256')):
            return False,'prediction/input/factor mismatch'
        envelope=[pooled(r) for c in controls for r in c['fixed_trials'] if r['state']==row['state']]
        if pooled(row)>max(.005,2*max(envelope)):
            return False,'sampled gradient exceeds screening envelope'
    if require_saving:
        base=controls[0]['memory_phase_peaks_bytes']; actual=run['memory_phase_peaks_bytes']
        if max(base[p][0]-actual[p][0] for p in ('forward','backward'))<8*2**20:
            return False,'less than 8 MiB allocated-peak saving'
    return True,'screened only'


def choose(case, output_dir):
    if case in ('suite-control','suite-repeat'): return ()
    if case in tuple('suite-'+x for x in FEATURES): return (case[6:],)
    if case in ('suite-followup16','suite-swap15'):
        report=json.loads((Path(output_dir).parent/'matrix-geometry-report.json').read_text(encoding='utf-8'))
        runs={r['case']:r for r in report['runs']}
        controls=[runs[k] for k in ('suite-control','suite-repeat')]
        ok,reason=passes(controls[1],controls,require_saving=False)
        if not ok:
            raise RuntimeError('ROUND8B GATE: controls failed: '+reason)
        if case=='suite-swap15':
            prior=runs['suite-followup16']
            ok,reason=passes(prior,controls,require_saving=False)
            if not ok:
                raise RuntimeError('ROUND8B GATE: 16-swap repeat failed: '+reason)
            if tuple(prior['memory_config'][-1].get('suite_features',[]))!=FOLLOWUP_FEATURES or prior['memory_config'][-1].get('swap')!=16:
                raise RuntimeError('ROUND8B GATE: 16-swap configuration mismatch')
            perf=prior.get('performance',{})
            if perf.get('vram_source')!='nvml_device_used' or not perf.get('vram_total_gb') or not perf.get('vram_peak_gb') or perf['vram_total_gb']-perf['vram_peak_gb']<.65:
                raise RuntimeError('ROUND8B GATE: insufficient sampled headroom for 15 swaps (need 0.65 GiB)')
            if any(row.get('pressure_after',{}).get(k,0) for row in prior.get('memory_phases',[]) for k in ('num_alloc_retries','num_ooms')):
                raise RuntimeError('ROUND8B GATE: 16-swap repeat had allocator pressure')
        return FOLLOWUP_FEATURES
    if case not in ('suite-combined','suite-swap16'): raise ValueError('invalid suite case')
    report=json.loads((Path(output_dir).parent/'matrix-geometry-report.json').read_text(encoding='utf-8'))
    runs={r['case']:r for r in report['runs']}
    controls=[runs[k] for k in ('suite-control','suite-repeat')]
    selected=tuple(x for x in FEATURES if passes(runs['suite-'+x],controls)[0])
    if not selected: raise RuntimeError('ROUND8 GATE: no individually passing candidates')
    if case=='suite-swap16':
        combined=runs['suite-combined']
        ok,reason=passes(combined,controls)
        if not ok: raise RuntimeError('ROUND8 GATE: combined failed: '+reason)
        perf=combined.get('performance',{})
        if perf.get('vram_source')!='nvml_device_used' or not perf.get('vram_total_gb') or not perf.get('vram_peak_gb') or perf['vram_total_gb']-perf['vram_peak_gb']<1.1:
            raise RuntimeError('ROUND8 GATE: insufficient measured headroom for 16 swaps (need 1.1 GiB)')
        if tuple(combined['memory_config'][-1].get('suite_features',[]))!=selected:
            raise RuntimeError('ROUND8 GATE: combined feature mismatch')
    return selected
