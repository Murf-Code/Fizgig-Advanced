"""Fixed-budget LB2 continuation diagnostics (CPU or CUDA)."""
import math
import torch

ARMS = {"scale-only": 0.0, "sign-enabled": 5e-5}
SHADOW = .002
WARMUP = 20
STEPS = 300
SEED = 43
CHECKPOINTS = (0, 20, 50, 100, 150, 200, 300)
WEIGHTS = (.2, .4, .4)


@torch.no_grad()
def reset_shadows(paths):
    for p in paths:
        for t in (p.a, p.b):
            if not torch.isfinite(t).all():
                raise ValueError("nonfinite sign shadow")
            t.copy_(torch.where(t >= 0, SHADOW, -SHADOW))


def sign_counts(initial, current):
    if len(initial) != len(current):
        raise ValueError("path count changed")
    result = []
    for old, new in zip(initial, current):
        for a, b in zip(old[:2], new[:2]):
            if a.shape != b.shape or not ((a.abs()==1).all() and (b.abs()==1).all()):
                raise ValueError("invalid binary sign plane")
            result.append(int((a != b).sum()))
    return result


@torch.no_grad()
def fit_metrics(w, fit, cs):
    """Full pooled FP32 objective from the packed-rounded factors, not batch loss."""
    cs = [tuple(t.to(w.device, dtype=torch.float32) for t in c) for c in cs]
    nums = [0., 0., 0.]
    dens = [0., 0., 0.]
    def accumulate(i, actual, teacher):
        nums[i] += float((actual-teacher).square().sum(dtype=torch.float64))
        dens[i] += float(teacher.square().sum(dtype=torch.float64))
    for i in range(0, len(w), 256):
        j = min(i+256, len(w))
        z = sum(((b[i:j]*c)@a)*row[i:j,None]*col[None,:]
                for a,b,row,col,c in cs)
        accumulate(0,z,w[i:j].float())
    for x,g,y,dx in fit:
        z = sum(((((x*col)@a.T)*c)@b.T)*row for a,b,row,col,c in cs)
        d = sum(((((g*row)@b)*c)@a)*col for a,b,row,col,c in cs)
        accumulate(1,z,y)
        accumulate(2,d,dx)
    if not all(math.isfinite(v) and v>0 for v in dens) or not all(math.isfinite(v) and v>=0 for v in nums):
        raise ValueError("invalid pooled fit energy")
    values = [n/d for n,d in zip(nums,dens)]
    return {"objective":sum(a*b for a,b in zip(WEIGHTS,values)),
            "weight_rms":math.sqrt(values[0]),"forward_rms":math.sqrt(values[1]),
            "dx_rms":math.sqrt(values[2])}


def validate_history(history, arm):
    if arm not in ARMS or tuple(v["step"] for v in history)!=CHECKPOINTS:
        raise ValueError("incomplete continuation history")
    if any(len(v["net_sign_changes"])!=4 or len(v["cumulative_flips_per_element"])!=4 for v in history):
        raise ValueError("invalid sign diagnostics")
    if any(not math.isfinite(v["development"]["objective"]) for v in history):
        raise ValueError("nonfinite development score")
    for prev, cur in zip(history, history[1:]):
        if any(a>b for a,b in zip(prev["cumulative_flips_per_element"],cur["cumulative_flips_per_element"])):
            raise ValueError("cumulative flip count decreased")
    changed=any(x>0 for x in history[-1]["cumulative_flips_per_element"])
    if arm=="scale-only" and (changed or any(any(v["net_sign_changes"]) for v in history)):
        raise ValueError("fixed signs changed")
    return changed
