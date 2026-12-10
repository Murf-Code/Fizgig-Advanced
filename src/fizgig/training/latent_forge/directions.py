"""Discovery-only candidate direction strategies shared by model families."""
import math
import torch

from fizgig.training.lora_edit import LossGate, check_disjoint_sources
from .challenges import residual
from .controller import screen_candidates
from .solvers import combine_directions


@torch.no_grad()
def activation_directions(backend, name, base, discovery, *, count=8, max_stat_elements=2_000_000):
    """Rank-one basis from local activation energy (not a causal attribution).

    Input eigenvectors use uncentered A(x) second moments; output vectors use
    the SVD of per-source mean projection outputs. Only discovery sources are
    inspected. No mapping of final latent residual into hidden coordinates.
    All local rows, including context if present, contribute. One forward per
    source; retained statistics scale as rank^2 + sources*out, not out^2.
    """
    bank = tuple(discovery)
    if base.ndim != 2 or not bank or not isinstance(count,int) or not 1 <= count <= 32:
        raise ValueError("invalid activation basis request")
    if len({c.source_id for c in bank}) != len(bank):
        raise ValueError("distinct discovery sources required")
    out, rank = base.shape
    if rank*rank+len(bank)*out > max_stat_elements:
        raise MemoryError("activation statistics exceed budget")
    if count > min(out,len(bank))*rank:
        raise ValueError("insufficient activation basis dimensions")
    gram = torch.zeros(rank,rank,dtype=torch.float64)
    means = []
    for case in bank:
        q,y,_ = backend.projection_sample(name,base,case)
        q,y = q.reshape(-1,rank).double(),y.reshape(-1,out).double()
        if q.shape[0] != y.shape[0] or not q.shape[0] or not torch.isfinite(q).all() or not torch.isfinite(y).all():
            raise ValueError("invalid projection activations")
        gram.addmm_(q.T,q,alpha=1/q.shape[0])
        means.append(y.mean(0))
    eigen, v = torch.linalg.eigh(gram)
    _, singular, vh = torch.linalg.svd(torch.stack(means),full_matrices=False)
    # Include the leading uncentered input/output combinations first.
    # Zero-energy dimensions are not evidence; reject insufficient support.
    pairs = sorted(((float(eigen[j].clamp_min(0)*singular[i].square()),i,j)
                    for i in range(vh.shape[0]) for j in range(rank)),reverse=True)
    if not pairs or pairs[0][0] <= 0 or pairs[count-1][0] <= 1e-12*pairs[0][0]:
        raise ValueError("insufficient nonzero activation directions")
    return tuple(torch.outer(vh[i],v[:,j]).contiguous() for _,i,j in pairs[:count])


@torch.no_grad()
def random_line_cycle(base,directions,discovery,selection,confirmation,predict,*,
                      radius=8.,fractions=(1.,.5,.25),gate=LossGate()):
    """Scalar-loss search control: choose one signed direction on discovery.

    Same 2k+1 discovery forwards per case as directional least squares. Unlike
    Gauss-Newton, ignores individual residual components and cannot combine
    directions. Final screening and confirmation are shared.
    """
    banks=tuple(tuple(b) for b in (discovery,selection,confirmation))
    check_disjoint_sources(*([c.source_id for c in b] for b in banks))
    ds=tuple(directions)
    if not ds or len(ds)>32 or not math.isfinite(radius) or radius<=0:
        raise ValueError("invalid line search")
    def score(b):
        vals=[]
        for c in banks[0]:
            weight=float(getattr(c,"loss_weight",1.))
            if not math.isfinite(weight) or weight<=0:
                raise ValueError("invalid challenge weight")
            vals.append(weight*float(residual(predict(b.clone(),c),c.target).square().mean()))
        return math.fsum(vals)/len(vals)
    baseline=score(base)
    best=(float("inf"),None)
    for d in ds:
        if d.shape!=base.shape or not torch.isfinite(d).all() or not torch.isclose(d.double().norm(),torch.tensor(1.,dtype=torch.float64),atol=1e-8,rtol=1e-8):
            raise ValueError("line search requires normalized directions")
        for sign in (-1.,1.):
            candidate=combine_directions(base,[d],torch.tensor([sign*radius],dtype=torch.float64))
            val=score(candidate)
            if val<best[0]:
                best=(val,candidate)
    # Even if all radius endpoints were worse, smaller steps might help.
    delta=best[1].double()-base.double()
    return screen_candidates(base,((f,combine_directions(base,[delta],torch.ones(1),fraction=f)) for f in fractions),
                             banks[1],banks[2],predict,gate=gate)


@torch.no_grad()
def paired_factor_directions(group, packed, *, count=8, seed=0):
    """Balanced orthonormal random directions for one explicit A/B pair.

    At B=0, pure A perturbations have zero first-order effect. Allocate all
    directions to B until it is nonzero; never spend half the response budget
    on an exactly silent A factor. Once warm, split the same total direction
    count across the two factors, subject to their dimensions. The Euclidean
    radius is in packed-factor coordinates, not in effective B@A space.
    """
    from .solvers import random_factor_directions
    if len(group.names)!=2 or not isinstance(group.names[0],tuple) or group.names[0]!=(group.names[1],"A"):
        raise ValueError("paired directions require one A/B group ordered A then B")
    if not isinstance(count,int) or not 1<=count<=32:
        raise ValueError("invalid paired direction count")
    a,b=tuple(group.unpack(packed).values())
    cold=not bool(torch.count_nonzero(b))
    if cold:
        na,nb=0,count
    else:
        if count<2:
            raise ValueError("warm joint directions require at least two directions")
        na=min(a.numel(),count//2)
        nb=min(b.numel(),count-na)
        na=min(a.numel(),count-nb)
    if na+nb!=count or nb>b.numel():
        raise ValueError("insufficient factor dimensions for direction count")
    directions=[]
    if na:
        for d in random_factor_directions(a,count=na,seed=seed):
            directions.append(torch.cat((d.flatten(),torch.zeros(b.numel(),dtype=torch.float64))))
    if nb:
        for d in random_factor_directions(b,count=nb,seed=seed+1):
            directions.append(torch.cat((torch.zeros(a.numel(),dtype=torch.float64),d.flatten())))
    return tuple(directions)
