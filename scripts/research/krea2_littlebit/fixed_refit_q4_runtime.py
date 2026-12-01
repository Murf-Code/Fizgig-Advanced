"""Phase 8: fixed 12-projection Q4 runtime qualification, no fitting or archive writes.

Use the confirmed payloads and held-out bank exactly as saved. This is an
isolated projection test, not end-to-end training or a full model release.
"""
import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
import fixed_format_refit as refit
import fixed_refit_screen as screen
from fixed_refit_bank import load_plan,sha,TIMESTEPS,configure_capture_device
from fit_queue import atomic_json
import q4_execution as ex
import q4_fast
import speed_runtime as rt
from q4_workspace_bench import interleaved

ROOT=Path(__file__).resolve().parents[3]
LOCK_SHA="4474b8a552f6792deda304e78babab34ad7344f7d84e600b338171085b2cc06b"
DEV_SHA="0e86589ff7b75caa51dfec3dbf33aab3d8fadd40d8f32922764bcf5676c6b71a"
CONFIRM_SHA="4b25b395bd3a7dc4cdbcbd77e487d6e8368b2db1b56f1a23489892523466f596"
PLAN_SHA="61ded34ce30ba73cf01fcce9f28b339d744f50d667be676baecc2c428637026f"
BANK_SHA="10314403900787178fb8291241babc11831d208ab5f06aec1a808585cc87d026"
TOKENS=(4096,4352)
REPEAT=20
WARMUP=4
ERROR=.015
RATIO=1.02

def identity(a):
    lock=a.development/"code-refinement"/"selection-lock.json"
    dev=a.development/"capture-plan.json"
    conf=a.confirmation/"confirmation.json"
    plan_path=a.confirmation/"capture-plan.json"
    bank_path=a.confirmation/"confirmation"/"bank.json"
    paths={lock:LOCK_SHA,dev:DEV_SHA,conf:CONFIRM_SHA,plan_path:PLAN_SHA,bank_path:BANK_SHA}
    for p,v in paths.items():
        if sha(p)!=v: raise ValueError("pinned evidence changed: "+str(p))
    old=json.loads(lock.read_text(encoding="utf-8"))
    result=json.loads(conf.read_text(encoding="utf-8"))
    plan=load_plan(plan_path)
    hashes=old["controls"]
    screen.verify_fresh_binding(plan,load_plan(dev),old,LOCK_SHA,hashes)
    if (result["status"]!="completed" or result["lock_sha256"]!=LOCK_SHA
        or result["confirmation_plan_sha256"]!=PLAN_SHA
        or result["confirmation_bank_sha256"]!=BANK_SHA
        or result["fresh_source_qualification"] is not True
        or result["formats"]["q4"]["numerical_pass"] is not True
        or result["formats"]["q4"]["chosen"]!="scale_code"
        or result["promotion_allowed"] is not False):
        raise ValueError("independent Q4 numerical qualification required")
    if sha(a.raw)!=hashes["raw"] or sha(a.q4)!=hashes["q4"]:
        raise ValueError("raw or Q4 control changed")
    row=old["formats"]["q4"]
    for artifact in row["payloads"].values():
        p=lock.parent/artifact["file"]
        if p.resolve().parent!=lock.parent.resolve() or sha(p)!=artifact["sha256"]:
            raise ValueError("locked Q4 payload changed")
    bank=screen.read_bank(bank_path.parent,plan,"confirmation")
    if tuple(sorted({r["tokens"]["sequence_tokens"] for r in bank["records"]}))!=TOKENS:
        raise ValueError("unexpected held-out token lengths")
    return paths,hashes,plan,bank,row,result["formats"]["q4"],lock.parent

def payload(original,spec,artifact,folder):
    p=folder/artifact["file"]
    if p.resolve().parent!=folder.resolve() or sha(p)!=artifact["sha256"]:
        raise ValueError("locked payload hash mismatch")
    t=load_file(str(p))
    if (set(t)!={"payload"} or t["payload"].shape!=original.shape
        or t["payload"].dtype!=original.dtype or artifact["bytes"]!=original.nbytes):
        raise ValueError("locked payload shape, dtype or bytes changed")
    candidate=t["payload"]
    # Validate both legal nibble codes, BF16 scales, finite decode and exact layout.
    for v in (original,candidate):
        q,s,high=refit.unpack_payload(v,spec)
        if not torch.equal(refit.pack_payload(v,spec,q,s,high),v):
            raise ValueError("execution roundtrip mismatch")
        del q,s,high
    return candidate

def replay_budget(key):
    # Attention fits the existing replay budget; MLP has no reuse credit
    # once the attention group occupies it. Same policy in both arms.
    return 0 if ".mlp." in key else 256

def actions(x,dy,p,s,budget,backend="triton",extra_forward=False):
    if extra_forward:
        with torch.no_grad(): rt.action(x,p,s,"reuse",backend=backend)
    z=x.detach().requires_grad_(True)
    with rt.replay_scope(budget),torch.enable_grad():
        y=rt.Frozen.apply(z,p,s,"reuse",backend)
        dx=torch.autograd.grad(y,z,dy)[0]
    return y.detach(),dx.detach()

def rel(a,b):
    aa,bb=a.float(),b.float()
    value=float((aa-bb).norm()/bb.norm().clamp_min(1e-30))
    if not math.isfinite(value): raise ValueError("nonfinite runtime action error")
    return value

def panels(folder,bank,key,shape):
    xs=[]; gs=[]; lengths=[]
    m,n=shape
    for r in bank["records"]:
        with safe_open(str(folder/r["file"]),framework="pt",device="cpu") as f:
            if set(f.keys())!={k+s for k in refit.KEYS for s in (".x",".dy")}:
                raise ValueError("capture inventory changed")
            x,g=f.get_tensor(key+".x"),f.get_tensor(key+".dy")
        if (x.dtype!=torch.bfloat16 or g.dtype!=torch.bfloat16 or x.ndim!=2
            or x.shape!=(len(g),n) or g.shape!=(len(x),m) or not 0<len(x)<=16
            or not torch.isfinite(x).all() or not torch.isfinite(g).all()):
            raise ValueError("invalid held-out action panel")
        xs.append(x); gs.append(g); lengths.append(len(x))
    return torch.cat(xs),torch.cat(gs),lengths

def energies(y,dx,ty,tdx,lengths,bank,clusters,weight):
    out=np.zeros((len(clusters),len(TIMESTEPS),2,2),dtype=np.float64)
    index={c:i for i,c in enumerate(clusters)}
    start=0
    for n,r in zip(lengths,bank["records"]):
        end=start+n
        for j,(a,b) in enumerate(((y,ty),(dx,tdx))):
            aa=a[start:end].double(); bb=b[start:end].double()
            out[index[r["cluster"]],r["stratum"],j]=[float((aa-bb).square().mean()),float(bb.square().mean())]
        start=end
    if start!=len(y) or not np.isfinite(out).all() or np.any(out.sum(axis=0)[...,1]<=0):
        raise ValueError("invalid actual runtime energies")
    return {"weight":weight,"energy":out.tolist()}

def timing_gate(rows):
    """Paired resampling within each projection/token stratum, sum medians."""
    if not rows: raise ValueError("empty runtime timings")
    def calc(field):
        a=np.asarray([r["timing"]["control"][field] for r in rows],dtype=np.float64)
        b=np.asarray([r["timing"]["refined"][field] for r in rows],dtype=np.float64)
        if (a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=REPEAT
            or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a<=0) or np.any(b<=0)):
            raise ValueError("invalid paired timing samples")
        ratio=float(np.median(b,axis=1).sum()/np.median(a,axis=1).sum())
        rng=np.random.default_rng(42)
        idx=rng.integers(0,REPEAT,size=(2000,len(rows),REPEAT))
        rr=np.arange(len(rows))[None,:,None]
        v=np.median(b[rr,idx],axis=2).sum(1)/np.median(a[rr,idx],axis=2).sum(1)
        lo,hi=np.quantile(v,[.025,.975])
        return {"ratio":ratio,"ci95":[float(lo),float(hi)],"pass":bool(hi<=RATIO)}
    wall=calc("samples_ms"); cuda=calc("cuda_event_samples_ms")
    memory=all(r["timing"]["refined"]["extra_allocated_bytes"]<=r["timing"]["control"]["extra_allocated_bytes"]
               for r in rows)
    return {"wall":wall,"cuda":cuda,"incremental_allocated_pass":memory,
            "pass":bool(wall["pass"] and cuda["pass"] and memory)}

def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    report={"status":"running","protocol":"fixed-refit-q4-runtime-v1",
            "lock_sha256":LOCK_SHA,"confirmation_sha256":CONFIRM_SHA,"promotion_allowed":False,
            "scope":"12 locked projections, actual BF16 action panels; synthetic padded sequence timing; no H2D or LoRA",
            "rows":[],"action_rows":[],"tokens":list(TOKENS),"timing_pairs":REPEAT,"warmup_pairs":WARMUP,
            "speed_upper_ci_limit":RATIO,"oracle_relative_l2_limit":ERROR}
    started=time.monotonic()
    def save(): atomic_json(a.out/"runtime-report.json",report)
    save()
    try:
        paths,hashes,plan,bank,locked,prior,folder=identity(a)
        if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
        device=configure_capture_device()
        report["device"]=torch.cuda.get_device_name(device)
        report["torch"]=str(torch.__version__)
        report["controls"]={k:hashes[k] for k in ("raw","q4")}
        control_energies=[]; refined_energies=[]
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw,safe_open(str(a.q4),framework="pt",device="cpu") as arch:
            specs=screen.check_archive(arch,hashes["raw"],"q4")
            for i,key in enumerate(refit.KEYS):
                print(f"[Q4 runtime] {i+1}/{len(refit.KEYS)} {key}",flush=True)
                s=specs[key]; m,n=s["shape"]; budget=replay_budget(key)
                original=arch.get_tensor(key)
                candidate=payload(original,s,locked["payloads"][key],folder)
                w=raw.get_tensor(key)
                if w.dtype!=torch.bfloat16 or list(w.shape)!=[m,n] or not torch.isfinite(w).all():
                    raise ValueError("raw teacher projection invalid")
                x,g,lengths=panels(a.confirmation/"confirmation",bank,key,[m,n])
                x,g=x.to(device),g.to(device)
                with torch.no_grad():
                    wg=w.to(device); ty=F.linear(x,wg).cpu(); tdx=(g@wg).cpu()
                    del wg,w
                p_gpu={}; row={"key":key,"payload_bytes":original.nbytes,"cache_budget_mib":budget,"arms":{}}
                for name,p,oldstats in (("control",original,prior["control_energies"][i]),
                                        ("refined",candidate,prior["candidate_energies"][i])):
                    pg=p.to(device); p_gpu[name]=pg
                    wc=ex.decode(p,s,0,m)
                    with torch.no_grad():
                        wd=ex.fused_decode(pg,s,0,m)
                        if not torch.equal(wd.cpu(),wc): raise ValueError("CUDA decode != CPU decode")
                        ry=F.linear(q4_fast.rotate(x),wd)
                        rdx=q4_fast.rotate((g@wd).float()).bfloat16()
                    del wd,wc
                    y,dx=actions(x,g,pg,s,budget)
                    err=[rel(y,ry),rel(dx,rdx)]
                    if max(err)>ERROR: raise ValueError("actual packed runtime action oracle mismatch")
                    st=energies(y.cpu(),dx.cpu(),ty,tdx,lengths,bank,plan["splits"]["confirmation"],oldstats["weight"])
                    (control_energies if name=="control" else refined_energies).append(st)
                    row["arms"][name]={"decode_bitwise":True,"oracle_relative_l2":err,"energies":st}
                    del y,dx,ry,rdx,pg
                report["action_rows"].append(row)
                del x,g,ty,tdx,original,candidate
                gc.collect(); torch.cuda.empty_cache()
                for t in TOKENS:
                    gen=torch.Generator(device=device).manual_seed(42)
                    x=torch.randn(t,n,device=device,dtype=torch.bfloat16,generator=gen)
                    g=torch.randn(t,m,device=device,dtype=torch.bfloat16,generator=gen)
                    # Both payloads resident for balanced repeated pairing. Peak
                    # delta excludes the shared two-payload baseline; not whole-model VRAM.
                    timing=interleaved({name:(lambda name=name:actions(x,g,p_gpu[name],s,budget,extra_forward=True))
                                        for name in ("control","refined")},WARMUP,REPEAT)
                    if any(v["status"]!="finished" for v in timing.values()):
                        raise RuntimeError("paired timing failed")
                    report["rows"].append({"key":key,"tokens":t,"timing":timing})
                    del x,g
                    torch.cuda.empty_cache(); save()
                del p_gpu
                gc.collect(); torch.cuda.empty_cache()
        report["runtime_accuracy"]=screen.compare(control_energies,refined_energies,bootstrap=True)
        report["speed_gate"]=timing_gate(report["rows"])
        for p,v in paths.items():
            if sha(p)!=v: raise ValueError("pinned evidence changed during run")
        if sha(a.raw)!=hashes["raw"] or sha(a.q4)!=hashes["q4"]:
            raise ValueError("control changed during run")
        for v in locked["payloads"].values():
            if sha(folder/v["file"])!=v["sha256"]: raise ValueError("candidate changed")
        report["status"]="completed"
        report["qualified"]=bool(report["runtime_accuracy"]["numerical_pass"] and report["speed_gate"]["pass"])
    except BaseException as exc:
        report.update(status="error",error=str(exc),qualified=False)
        raise
    finally:
        report["seconds"]=time.monotonic()-started
        save()
        with zipfile.ZipFile(a.out/"runtime-results.zip","w",zipfile.ZIP_DEFLATED) as z:
            z.write(a.out/"runtime-report.json","runtime-report.json")
        print("Results bundle:",a.out/"runtime-results.zip",flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--q4",type=Path,default=ROOT/"output_loras/q4-execution-v2/q4-execution.safetensors")
    base=ROOT/"output_loras/littlebit_comparisons"
    p.add_argument("--development",type=Path,default=base/"littlebit-20261201-061313-4692c3/compression-accuracy")
    p.add_argument("--confirmation",type=Path,default=base/"littlebit-20261201-113438-559891/compression-accuracy")
    p.add_argument("--out",type=Path,default=base/("q4-runtime-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    a=p.parse_args()
    torch.set_num_threads(8)
    run(a)

if __name__=="__main__": main()
