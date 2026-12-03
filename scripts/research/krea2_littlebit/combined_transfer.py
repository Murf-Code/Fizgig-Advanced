"""Common frozen-base evaluation of portable EMA LoRA exports."""
import argparse
import json
import math
from pathlib import Path
import sys
import torch
import native_codec as codec
from research_trace import fingerprint
from fit_queue import atomic_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--precision",choices=("int8","bf16"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    sys.path.insert(0,str(a.repo.resolve()/"src"))
    from fizgig.families.registry import get
    from fizgig.families import quant
    from fizgig.families.lora import FamilyLoRA
    from fizgig.training.val_loss import FixedValidation
    m=json.loads(a.manifest.read_text(encoding="utf-8"))
    if codec.sha256(m["raw"])!=m["raw_sha256"]: raise ValueError("raw identity mismatch")
    snap=torch.load(m["snapshot"],map_location="cpu",weights_only=True)
    if fingerprint(snap)!=m["snapshot_fingerprint"] or set(snap["wanted"])!=set(snap["batches"]):
        raise ValueError("held-out snapshot mismatch")
    val=FixedValidation(snap["wanted"],images=len(snap["wanted"]),timesteps=len(snap["ts"]),seed=snap["seed"])
    val.wanted=list(snap["wanted"]); val.groups=snap["groups"]; val.ts=list(snap["ts"]); val.batches=snap["batches"]
    driver=get("krea2").load_driver(); driver.set_options({})
    device=torch.device("cuda")
    report={"status":"running","precision":a.precision,"raw_sha256":m["raw_sha256"],"scores":{},
            "snapshot_fingerprint":m["snapshot_fingerprint"],"holdout":list(val.wanted)}
    previews={}
    preview=m.get("preview",False)
    if preview and a.precision!="bf16": raise ValueError("Phase 11 previews require common raw BF16")
    if preview:
        report["preview_recipe"]={"source":val.wanted[0],"seed":42,"steps":20,"width":768,"height":768,"cfg":1.0,"strength":1.0}
    try:
        model,swaps=quant.load_base(driver,m["raw"],device,a.precision,26,supports_backward=False)
        if swaps!=26: raise ValueError("unexpected deployment swaps")
        net=FamilyLoRA(model,driver,device=device)
        expected={k[:-7] for k in codec.ELIGIBLE}
        model.eval()
        def score(label):
            print(f"[transfer] scoring {label}: {len(val.wanted)} images x {len(val.ts)} timesteps",flush=True)
            result=val.run(driver,model,device,net,swapped=True)
            if result is None or not math.isfinite(result[0]): raise ValueError("invalid transfer score")
            print(f"[transfer] {label} loss {result[0]:.9f} ({result[2]:.1f}s)",flush=True)
            return {"loss":result[0],"per_timestep":result[1],"per_image":val.last_per_image,"seconds":result[2]}
        def render(label):
            if not preview: return
            recipe=report["preview_recipe"]
            cond=driver.batch_cond(val.batches[recipe["source"]],device)
            driver.block_swap_mode(model,inference=True)
            try:
                model.eval()  # FamilyLoRA manages wrappers attached to model; it is not nn.Module.
                lat=driver.generate(model,cond,recipe["width"],recipe["height"],steps=recipe["steps"],
                                    seed=recipe["seed"],cfg=recipe["cfg"],
                                    on_step=lambda i,n: print(f"[transfer preview] {label} {i+1}/{n}",flush=True))
                if not torch.isfinite(lat).all(): raise ValueError("nonfinite preview")
                previews[label]=lat.detach().cpu()
            finally:
                driver.block_swap_mode(model,inference=False)
        report["scores"]["no_adapter"]=score("no_adapter")
        atomic_json(a.out,report)
        render("no_adapter")
        atomic_json(a.out,report)
        for label,path in m["adapters"].items():
            read=net.read_file(path)
            if set(read)!=expected or any(v[0]!="lora" or v[1].shape[0]!=32 or not torch.isfinite(v[1]).all()
                                             or not torch.isfinite(v[2]).all() for v in read.values()):
                raise ValueError("invalid portable adapter: "+label)
            del read
            if net.add_file(path,label)!=len(expected):
                raise ValueError("incomplete adapter reload")
            try:
                if {k for k,v in net.wrapped.items() if label in v.adapters}!=expected:
                    raise ValueError("incomplete portable adapter coverage")
                model.eval()  # newly attached frozen adapters inherit evaluation mode
                report["scores"][label]=score(label)
                render(label)
                report["scores"][label]["adapter_sha256"]=codec.sha256(path)
                print(a.precision,label,report["scores"][label]["loss"],flush=True)
            finally:
                net.remove(label)
            atomic_json(a.out,report)
        if preview:
            target=a.out.parent/"phase11-preview-latents.pt"
            torch.save(previews,target)
            report["preview_latents_sha256"]=codec.sha256(target)
        report["status"]="finished"
    except BaseException as exc:
        report.update(status="error",error=str(exc)); raise
    finally:
        atomic_json(a.out,report)

if __name__=="__main__":
    main()
