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


def shortlist_interactions(discovery, development, discovery_ids, development_ids,
                           write_rms, *, max_sites=2, min_positive_fraction=2/3,
                           min_normalized_effect=1e-4):
    """Screen stable source-group contrasts before any causal interventions.

    Inputs are already matched on image/condition/timestep and source-averaged
    difference-of-differences matrices. Development nominates sites, so is
    not a final confirmation panel. The ranking is descriptive, not a
    multiplicity-corrected hypothesis test or proof of editability.
    """
    import math
    d_ids,v_ids=tuple(discovery_ids),tuple(development_ids)
    if (not d_ids or not v_ids or len(set(d_ids))!=len(d_ids)
            or len(set(v_ids))!=len(v_ids) or set(d_ids)&set(v_ids)):
        raise ValueError("distinct source groups across screening folds required")
    if not discovery or set(discovery)!=set(development) or set(discovery)!=set(write_rms):
        raise ValueError("aligned site inventories required")
    if (type(max_sites) is not int or not 1<=max_sites<=2
            or not math.isfinite(min_positive_fraction) or not 0<min_positive_fraction<=1
            or not math.isfinite(min_normalized_effect) or min_normalized_effect<=0):
        raise ValueError("invalid screening policy")
    rows=[]
    for name in sorted(discovery):
        d,v=_cpu64(discovery[name]),_cpu64(development[name])
        scale=float(write_rms[name])
        if (d.ndim!=2 or v.ndim!=2 or not d.shape[1]
                or d.shape!=(len(d_ids),v.shape[1]) or v.shape[0]!=len(v_ids)
                or not math.isfinite(scale) or scale<=0):
            raise ValueError("invalid matched site summaries")
        mean=d.mean(0)
        norm=float(mean.norm())
        direction=mean/norm if norm>0 else torch.zeros_like(mean)
        scores=v@direction
        held=float(scores.mean())/(scale*math.sqrt(d.shape[1]))
        positive=float((scores>0).double().mean())
        other=v.mean(0)
        angle=float(direction@other)/max(float(other.norm()),1e-30)
        rows.append(dict(site=name,direction=direction,development_score=held,
                         discovery_effect=norm/(scale*math.sqrt(d.shape[1])),
                         positive_fraction=positive,cosine=angle,
                         passed=held>=min_normalized_effect and positive>=min_positive_fraction))
    rows.sort(key=lambda r:(-r["development_score"],r["site"]))
    return [r for r in rows if r["passed"]][:max_sites],rows
