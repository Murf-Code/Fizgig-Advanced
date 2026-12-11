"""Bounded, scoped representation profiling for isolated forward-only models.

Family code supplies sites and explicit token masks for each site. A profile
retains pooled vectors only, never full token sequences or ring pointers.
A large contrast is descriptive; causal interventions must qualify editability.
"""
from contextlib import contextmanager
import torch

from .solvers import _cpu64


@contextmanager
def capture_writes(sites, masks, *, max_summary_bytes=32*1024*1024, max_trailing_padding=0):
    """Capture pre-gate output writes for one batch-one forward.

    sites: {name: module}; masks: {name: {region: bool[1,L]}}.
    Regions can overlap by design (e.g. image and subject). Empty masks fail
    rather than silently using padding. Masks may be on CPU; pooling uses FP32.
    Return detached CPU means and RMS. Hooks are always removed.
    """
    if not sites or set(sites)!=set(masks) or len({id(v) for v in sites.values()})!=len(sites):
        raise ValueError("unique sites with explicit masks required")
    if not isinstance(max_summary_bytes,int) or max_summary_bytes<=0:
        raise ValueError("invalid summary budget")
    if not isinstance(max_trailing_padding,int) or max_trailing_padding<0:
        raise ValueError("invalid trailing padding allowance")
    clean={}
    for name,regions in masks.items():
        if not regions:
            raise ValueError("empty region map")
        clean[name]={}
        for region,mask in regions.items():
            if not torch.is_tensor(mask) or mask.dtype!=torch.bool or mask.ndim!=2 or mask.shape[0]!=1 or not mask.any():
                raise ValueError("nonempty batch-one boolean token mask required")
            clean[name][region]=mask.detach().cpu().clone()
    result={}
    handles=[]
    used=0
    def make_hook(name):
        def hook(_module,_args,out):
            nonlocal used
            if name in result:
                raise ValueError("profile site executed more than once")
            if not torch.is_tensor(out) or out.ndim!=3 or out.shape[0]!=1:
                raise ValueError("expected batch-one token writes")
            regions={}
            for region,mask in clean[name].items():
                padding=out.shape[1]-mask.shape[1]
                if not 0<=padding<=max_trailing_padding:
                    raise ValueError("token mask does not align with projection")
                if padding:
                    mask=torch.nn.functional.pad(mask,(0,padding),value=False)
                needed=out.shape[-1]*4+8
                if used+needed>max_summary_bytes:
                    raise MemoryError("pooled representation summary budget exceeded")
                # Process region sequentially, not a retained full activation bank.
                indices=mask[0].nonzero().flatten().to(out.device)
                total=torch.zeros(out.shape[-1],device=out.device,dtype=torch.float32)
                squares=total.new_zeros(())
                for idx in indices.split(128):
                    values=out.detach()[0].index_select(0,idx).float()
                    total+=values.sum(0)
                    squares+=values.square().sum()
                mean=(total/indices.numel()).cpu()
                rms=float((squares/(indices.numel()*out.shape[-1])).sqrt())
                if not torch.isfinite(mean).all() or not torch.isfinite(torch.tensor(rms)):
                    raise ValueError("nonfinite representation")
                regions[region]=dict(mean=mean,rms=rms,tokens=int(mask.sum()))
                used+=needed
            result[name]=regions
        return hook
    try:
        for name,module in sites.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        yield result
        if set(result)!=set(sites):
            raise ValueError("not every profile site executed")
    finally:
        for handle in handles:
            handle.remove()


def paired_interaction(target_on, target_sham, decoy_on, decoy_sham):
    """Matched-source/stratum differences, one row per independent matched group.

    Caller must average repeated draws within source and align target/decoy
    groups before calling. Returned per-group differences enable source-level
    resampling; do not treat token rows as independent subjects.
    """
    a,b,c,d=map(_cpu64,(target_on,target_sham,decoy_on,decoy_sham))
    if a.ndim!=2 or not a.numel() or any(x.shape!=a.shape for x in (b,c,d)):
        raise ValueError("expected aligned group-by-feature matrices")
    pairs=(a-b)-(c-d)
    mean=pairs.mean(0)
    norm=float(mean.norm())
    return dict(pairs=pairs,mean=mean,effect_norm=norm,
                direction=mean/norm if norm>0 else torch.zeros_like(mean))


def sign_permutation_null(pairs, *, draws=256, seed=42):
    """Matched-group sign-flip null; validity requires exchangeable group labels.

    Uses a fixed Monte Carlo budget, reports the finite-sample corrected tail
    probability. This is screening evidence, not a causal or identity test.
    """
    pairs=_cpu64(pairs)
    if pairs.ndim!=2 or not pairs.numel() or not isinstance(draws,int) or not 1<=draws<=4096:
        raise ValueError("invalid permutation panel")
    observed=float(pairs.mean(0).norm())
    g=torch.Generator().manual_seed(int(seed))
    exceed=0
    for _ in range(draws):
        signs=2*torch.randint(0,2,(pairs.shape[0],1),generator=g)-1
        exceed+=int(float((pairs*signs).mean(0).norm())>=observed)
    return dict(effect_norm=observed,tail_probability=(exceed+1)/(draws+1),draws=draws)
