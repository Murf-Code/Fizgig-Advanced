"""Read-only comparison of two sealed Selective checkpoints at the same update.

Run from repository root with the training environment's Python.
This verifies saved state, not all realized inputs or intermediate updates.
Only load trusted local checkpoints (weights_only=True).
"""
import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from safetensors import safe_open
from fizgig.training.state_safety import verified_state


def equal(a,b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b) and
                a.dtype==b.dtype and a.shape==b.shape):
            return False
        # Bitwise including signed zero, without a numerical tolerance.
        return torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                           b.contiguous().reshape(-1).view(torch.uint8))
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return struct.pack("!d",a)==struct.pack("!d",b)
    return a==b


def compare(left,right):
    left,right=Path(left),Path(right)
    for p in (left,right):
        if not verified_state(p,fresh=True):
            raise ValueError(f"Not a verified sealed checkpoint: {p}")
    metas=[json.loads((p/"training_state.json").read_text(encoding="utf-8")) for p in (left,right)]
    a,b=metas
    for m in metas:
        selector=m.get("selective_global_replay")
        if not isinstance(selector,dict) or selector.get("version")!=2:
            raise ValueError("Both checkpoints must contain version-2 Selective state")
        if not m.get("ema_active"):
            raise ValueError("This validation requires saved EMA")
    if (a.get("global_step"),a.get("epoch"))!=(b.get("global_step"),b.get("epoch")):
        raise ValueError("Compare checkpoints at the same global update and epoch boundary")
    # Compare all saved metadata, not just the final mask. In particular, a
    # mid-epoch save must be compared to the same mid-epoch boundary.
    meta_diffs=sorted(k for k in a.keys()|b.keys() if k not in a or k not in b or not equal(a[k],b[k]))
    out={"global_step":a["global_step"],"epoch":a["epoch"],
         "metadata_match":not meta_diffs,"metadata_differences":meta_diffs}
    for name,key in (("lora.safetensors","raw_adapter"),("calibration.safetensors","calibration")):
        paths=[p/name for p in (left,right)]
        if key=="calibration" and not any(p.exists() for p in paths):
            continue
        if not all(p.exists() for p in paths):
            out[key+"_match"]=False
            continue
        with safe_open(paths[0],framework="pt",device="cpu") as la, safe_open(paths[1],framework="pt",device="cpu") as lb:
            keys=set(la.keys())|set(lb.keys())
            missing=sorted(keys-(set(la.keys())&set(lb.keys())))
            diffs=missing+[k for k in sorted(keys-set(missing)) if not equal(la.get_tensor(k),lb.get_tensor(k))]
            out[key+"_match"]=not diffs
            out[key+"_differences"]=diffs
    for name,key in (("optimizer.pt","optimizer"),("ema.pt","ema"),("rng.pt","rng")):
        x,y=(torch.load(p/name,map_location="cpu",weights_only=True) for p in (left,right))
        if key=="rng":
            for k in ("selective_anchors","training_generator"):
                out[k+"_match"]=k in x and k in y and equal(x[k],y[k])
            out["rng_differences"]=sorted(k for k in x.keys()|y.keys() if k not in x or k not in y or not equal(x[k],y[k]))
        out[key+"_match"]=equal(x,y)
        del x,y
    out["saved_state_match"]=all(v is True for k,v in out.items() if k.endswith("_match"))
    out["limitation"]="Endpoint checkpoint equality does not prove intermediate realized-input or timing parity."
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("uninterrupted")
    p.add_argument("resumed")
    args=p.parse_args()
    report=compare(args.uninterrupted,args.resumed)
    print(json.dumps(report,indent=2))
    return 0 if report["saved_state_match"] else 1


if __name__=="__main__":
    raise SystemExit(main())
