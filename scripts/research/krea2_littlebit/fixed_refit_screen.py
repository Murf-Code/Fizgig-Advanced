"""CPU fixed-format fit/selection and separate locked confirmation.

Only per-projection candidate payloads are written. No full archive is
published and no production model is modified by this screening runner.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
import fixed_format_refit as refit
from fixed_refit_bank import load_plan,sha,PROTOCOL,TIMESTEPS
from fit_queue import atomic_json
import geometry_codec as geo
import native_codec as nc
import q4_execution as ex
import qh_overlay_runtime as ov

FORMATS={"q4":ex.NAME,"hybrid":ov.NAME}
ARMS=("control","scale_only","scale_code")
BOOTSTRAP=2000


def read_bank(folder,plan,split):
    bank=json.loads((folder/"bank.json").read_text(encoding="utf-8"))
    if (bank.get("status")!="completed" or bank.get("protocol")!=PROTOCOL
        or bank.get("split")!=split or bank.get("plan_sha256")!=plan["plan_sha256"]
        or bank.get("raw_sha256")!=plan["raw_sha256"] or bank.get("keys")!=plan["keys"]
        or bank.get("teacher")!="frozen-raw-bf16-no-adapters"):
        raise ValueError("wrong teacher bank or split")
    want={(c,i) for c in plan["splits"][split] for i in range(len(TIMESTEPS))}
    got=set()
    for r in bank["records"]:
        pair=(r["cluster"],r["stratum"])
        path=folder/r["file"]
        if (pair not in want or pair in got or r["timestep"]!=TIMESTEPS[pair[1]]
            or path.resolve().parent!=folder.resolve() or sha(path)!=r["sha256"]):
            raise ValueError("capture identity/coverage mismatch")
        got.add(pair)
    if got!=want: raise ValueError("incomplete teacher bank")
    return bank


def panels(folder,bank,key,z):
    ans=[]
    for r in bank["records"]:
        with safe_open(str(folder/r["file"]),framework="pt",device="cpu") as f:
            if set(f.keys())!={k+s for k in bank["keys"] for s in (".x",".dy")}:
                raise ValueError("capture inventory mismatch")
            x,g=f.get_tensor(key+".x"),f.get_tensor(key+".dy")
        if (x.ndim!=2 or g.ndim!=2 or x.shape!=(len(g),z.shape[1])
            or g.shape[1]!=z.shape[0] or not 0<len(x)<=16
            or x.dtype!=torch.bfloat16 or g.dtype!=torch.bfloat16
            or not torch.isfinite(x).all() or not torch.isfinite(g).all()):
            raise ValueError("invalid BF16 action panel")
        ans.append((r["stratum"],r["cluster"],geo.hadamard(x.float()).double(),g.double()))
    return ans


def workspace_bytes(m,n,rows):
    # Conservative explicit working-set allowance for FP64 normal operator,
    # residuals, two fits, archive decode, scale diagonal and action panels.
    # Not a measured peak nor an OS-memory guarantee.
    return 8*(28*m*n+12*rows*(m+n)+4*(n//64)*64*64)+512*2**20


def check_workspace(m,n,rows,limit):
    import psutil
    required=workspace_bytes(m,n,rows)
    if required>limit or required+2*2**30>psutil.virtual_memory().available:
        raise MemoryError(f"refit workspace estimate {required/2**30:.2f} GiB exceeds budget/headroom")
    return required


def stats(z,d,pan,clusters):
    """Per cluster and stratum pooled sufficient energies; no per-token ratios."""
    e=d.double()-z
    weight=float(e.square().sum()/z.square().sum())
    out=np.zeros((len(clusters),len(TIMESTEPS),2,2),dtype=np.float64)
    index={c:i for i,c in enumerate(clusters)}
    for t,c,x,g in pan:
        out[index[c],t]=[[float((x@e.T).square().mean()),float((x@z.T).square().mean())],
                         [float((g@e).square().mean()),float((g@z).square().mean())]]
    if not np.isfinite(out).all() or not np.isfinite(weight) or np.any(out.sum(axis=0)[...,1]<=0):
        raise ValueError("invalid pooled error energies")
    return {"weight":weight,"energy":out.tolist()}


def aggregate(rows,idx=None):
    """Equal projection and stratum weight; source-resampled pooled ratios."""
    w=np.array([r["weight"] for r in rows])
    a=np.array([r["energy"] for r in rows])
    if idx is not None: a=a[:,idx]
    p=a.mean(axis=1)
    if np.any(p[...,1]<=0): raise ValueError("zero resampled teacher energy")
    components=p[...,0]/p[...,1] # projections x strata x forward/backward
    j=.2*w+.4*components[:,:,0].mean(1)+.4*components[:,:,1].mean(1)
    return float(j.mean()),components


def compare(control,candidate,bootstrap=False,keys=None):
    keys=refit.KEYS if keys is None else tuple(keys)
    if len(control)!=len(candidate) or len(control)!=len(keys):
        raise ValueError("incomplete projection scores")
    a,ac=aggregate(control); b,bc=aggregate(candidate)
    if a<=0: raise ValueError("zero control objective")
    gain=1-b/a
    pooled=(bc.mean(axis=(0,1))<=ac.mean(axis=(0,1))).all()
    family={}
    for i,k in enumerate(keys):
        family.setdefault(k.split(".",2)[2],[]).append(i)
    groups=[(ac[ix].mean(axis=(0,1)),bc[ix].mean(axis=(0,1))) for ix in family.values()]
    groups.extend((ac[:,t].mean(0),bc[:,t].mean(0)) for t in range(len(TIMESTEPS)))
    component=bool(pooled and all(np.all(y<=1.02*x) for x,y in groups))
    result={"control_J":a,"candidate_J":b,"relative_gain":gain,"component_gate":component,
            "control_forward_backward":ac.mean(axis=(0,1)).tolist(),
            "candidate_forward_backward":bc.mean(axis=(0,1)).tolist()}
    if bootstrap:
        n=len(control[0]["energy"]); rng=np.random.default_rng(42); samples=[]
        for _ in range(BOOTSTRAP):
            idx=rng.integers(0,n,size=n)
            aa,_=aggregate(control,idx); bb,_=aggregate(candidate,idx)
            if aa<=0: raise ValueError("zero bootstrap control")
            samples.append(1-bb/aa)
        lo,hi=np.quantile(samples,[.025,.975])
        result.update(ci95=[float(lo),float(hi)],bootstrap_clusters=n,
                      numerical_pass=bool(gain>=.05 and lo>0 and component))
    return result


def check_archive(f,raw_hash,kind):
    specs=nc.manifest(f)
    if (set(specs)!=nc.ELIGIBLE or set(f.keys())!=nc.ELIGIBLE
        or any(v["codec"]!=FORMATS[kind] for v in specs.values())
        or f.metadata().get("raw_sha256" if kind=="q4" else "source_sha256")!=raw_hash
        or (kind=="q4" and f.metadata().get("protocol")!=ex.NAME)):
        raise ValueError("control archive identity/layout mismatch")
    return specs


def verify_controls(a,plan):
    expected={"raw":plan["raw_sha256"],"q4":a.q4_sha,"hybrid":a.hybrid_sha}
    for k in expected:
        if sha(getattr(a,k))!=expected[k]: raise ValueError("control hash mismatch: "+k)
    return expected


def teacher(raw,key,spec):
    w=raw.get_tensor(key)
    if w.dtype!=torch.bfloat16 or list(w.shape)!=spec["shape"] or not torch.isfinite(w).all():
        raise ValueError("invalid raw projection")
    return geo.hadamard(w.float()).double()


def peak_process_rss():
    """OS process-lifetime high-water mark, not per-projection memory delta."""
    import psutil
    info=psutil.Process().memory_info()
    if sys.platform=="win32":
        return getattr(info,"peak_wset",None)
    if sys.platform.startswith("linux") or sys.platform=="darwin":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=="darwin" else 1024)
    return None


def select(a):
    plan=load_plan(a.plan)
    hashes=verify_controls(a,plan)
    fit=read_bank(a.fit,plan,"fit")
    selection=read_bank(a.selection,plan,"selection")
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    lock={"status":"locked","protocol":"fixed-refit-lock-v1","plan_sha256":plan["plan_sha256"],
          "controls":hashes,"fit_bank_sha256":sha(a.fit/"bank.json"),
          "selection_bank_sha256":sha(a.selection/"bank.json"),"formats":{},
          "code_sweep":a.code_sweep,"maxiter":a.maxiter}
    for kind in FORMATS:
        metrics={k:[] for k in ARMS if k!="scale_code" or a.code_sweep}
        files={k:{} for k in metrics if k!="control"}
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw, safe_open(str(getattr(a,kind)),framework="pt",device="cpu") as arch:
            specs=check_archive(arch,hashes["raw"],kind)
            for i,key in enumerate(refit.KEYS):
                start=time.perf_counter()
                print(f"[refit {kind}] starting {i+1}/{len(refit.KEYS)} {key}",flush=True)
                spec=specs[key]; m,n=spec["shape"]
                budget=check_workspace(m,n,len(fit["records"])*16,a.workspace_gib*2**30)
                z=teacher(raw,key,spec)
                p=arch.get_tensor(key)
                q,s,high=refit.unpack_payload(p,spec)
                fx=panels(a.fit,fit,key,z)
                x,g=refit.normalized_panels(z,fx)
                del fx
                arms,diag=refit.fit_projection(z,x,g,q,s,high,maxiter=a.maxiter,code_sweep=a.code_sweep)
                del x,g
                sx=panels(a.selection,selection,key,z)
                for arm,(codes,scales,fit_score) in arms.items():
                    metrics[arm].append(stats(z,refit.decode(codes,scales,high),sx,plan["splits"]["selection"]))
                    if arm!="control":
                        payload=refit.pack_payload(p,spec,codes,scales,high)
                        name=f"{kind}-{arm}-{i:02d}.safetensors"
                        path=a.out/name
                        save_file({"payload":payload},str(path))
                        files[arm][key]={"file":name,"sha256":sha(path),"bytes":payload.nbytes}
                        del payload
                atomic_json(a.out/f"{kind}-{i:02d}-fit.json",
                            {"key":key,"workspace_estimate_bytes":budget,"diagnostics":diag,
                             "seconds":time.perf_counter()-start,"process_peak_rss_bytes":peak_process_rss(),
                             "fit":{k:v[2] for k,v in arms.items()}})
                print(f"[refit {kind}] {i+1}/{len(refit.KEYS)} {key}",flush=True)
                del z,p,q,s,high,arms,sx,codes,scales
                gc.collect()
        comparisons={k:compare(metrics["control"],v) for k,v in metrics.items() if k!="control"}
        # Require a positive, component-safe selection gain. Code must earn
        # at least 1% incremental J over the scale arm, preregistered here.
        chosen="control"
        if comparisons["scale_only"]["relative_gain"]>0 and comparisons["scale_only"]["component_gate"]:
            chosen="scale_only"
        if a.code_sweep:
            c=comparisons["scale_code"]; inc=compare(metrics["scale_only"],metrics["scale_code"])
            if c["relative_gain"]>0 and c["component_gate"] and inc["relative_gain"]>=.01:
                chosen="scale_code"
        lock["formats"][kind]={"chosen":chosen,"selection":comparisons,
                               "payloads":files.get(chosen,{}),
                               "selection_energies":metrics}
    verify_controls(a,plan)
    lock["scope"]="selection only; confirmation not read; no full-archive publication"
    lock["process_peak_rss_bytes"]=peak_process_rss()
    atomic_json(a.out/"selection-lock.json",lock)


def verify_fresh_binding(plan,development,lock,lock_sha,hashes):
    if (plan.get("confirmation_lock_sha256")!=lock_sha
        or development.get("confirmation_lock_sha256") is not None
        or lock.get("status")!="locked" or lock.get("protocol")!="fixed-refit-lock-v1"
        or lock.get("plan_sha256")!=development["plan_sha256"]
        or development["raw_sha256"]!=plan["raw_sha256"]
        or lock.get("controls")!=hashes or lock.get("code_sweep") is not True
        or set(lock.get("formats",{}))!=set(FORMATS)
        or any(row["chosen"]!="scale_code" or set(row["payloads"])!=set(refit.KEYS)
               for row in lock["formats"].values())):
        raise ValueError("fresh confirmation lock/development binding mismatch")
    for k in ("source_sha256","latent_sha256"):
        if {v[k] for v in plan["items"]}&{v[k] for v in development["items"]}:
            raise ValueError("confirmation overlaps development: "+k)


def verify_locked_files(lock_path,lock):
    for row in lock["formats"].values():
        for artifact in row["payloads"].values():
            p=lock_path.parent/artifact["file"]
            if p.resolve().parent!=lock_path.parent.resolve() or sha(p)!=artifact["sha256"]:
                raise ValueError("locked payload hash mismatch")


def confirm(a):
    plan=load_plan(a.plan); hashes=verify_controls(a,plan)
    if a.out.exists(): raise FileExistsError(a.out)
    if sha(a.lock)!=a.lock_sha: raise ValueError("selection lock hash mismatch")
    lock=json.loads(a.lock.read_text(encoding="utf-8"))
    development_path=getattr(a,"development_plan",None)
    if development_path is not None:
        verify_fresh_binding(plan,load_plan(development_path),lock,a.lock_sha,hashes)
    elif plan.get("confirmation_lock_sha256") is not None or lock.get("plan_sha256")!=plan["plan_sha256"]:
        raise ValueError("confirmation plan does not match locked selection")
    if (lock.get("status")!="locked" or lock.get("protocol")!="fixed-refit-lock-v1"
        or lock.get("controls")!=hashes
        or set(lock.get("formats",{}))!=set(FORMATS)):
        raise ValueError("invalid locked selection")
    verify_locked_files(a.lock,lock)
    bank=read_bank(a.confirmation,plan,"confirmation")
    # Reserve the report path before unsealing; no silently overwritten result.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump({"status":"confirmation_started","lock_sha256":a.lock_sha},f)
    results={}
    for kind,row in lock["formats"].items():
        chosen=row["chosen"]
        if chosen=="control":
            results[kind]={"status":"retained_control_no_selection_gain"}
            continue
        if chosen not in ARMS[1:] or set(row["payloads"])!=set(refit.KEYS):
            raise ValueError("invalid locked candidate inventory")
        control,candidate=[],[]
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw,safe_open(str(getattr(a,kind)),framework="pt",device="cpu") as arch:
            specs=check_archive(arch,hashes["raw"],kind)
            for key in refit.KEYS:
                spec=specs[key]; m,n=spec["shape"]
                check_workspace(m,n,len(bank["records"])*16,a.workspace_gib*2**30)
                z=teacher(raw,key,spec); original=arch.get_tensor(key)
                q,s,high=refit.unpack_payload(original,spec)
                artifact=row["payloads"][key]; p=a.lock.parent/artifact["file"]
                if p.resolve().parent!=a.lock.parent.resolve() or sha(p)!=artifact["sha256"]:
                    raise ValueError("locked payload hash mismatch")
                t=load_file(str(p))
                if set(t)!={"payload"} or t["payload"].nbytes!=original.nbytes or artifact["bytes"]!=original.nbytes:
                    raise ValueError("candidate payload size mismatch")
                cq,cs,ch=refit.unpack_payload(t["payload"],spec)
                if not torch.equal(high,ch) or (chosen=="scale_only" and not torch.equal(q,cq)):
                    raise ValueError("changed fixed mask or scale-only codes")
                if not torch.equal(refit.pack_payload(original,spec,cq,cs,ch),t["payload"]):
                    raise ValueError("candidate execution roundtrip mismatch")
                pan=panels(a.confirmation,bank,key,z)
                control.append(stats(z,refit.decode(q,s,high),pan,plan["splits"]["confirmation"]))
                candidate.append(stats(z,refit.decode(cq,cs,ch),pan,plan["splits"]["confirmation"]))
                del z,original,q,s,high,cq,cs,ch,pan,t
                gc.collect()
        results[kind]={"status":"numerical_screen_only","chosen":chosen,
                       **compare(control,candidate,bootstrap=True),
                       "control_energies":control,"candidate_energies":candidate}
    verify_controls(a,plan)
    if sha(a.lock)!=a.lock_sha: raise ValueError("selection lock changed")
    atomic_json(a.out,{"status":"completed","protocol":"fixed-refit-confirm-v1","lock_sha256":a.lock_sha,
                      "confirmation_bank_sha256":sha(a.confirmation/"bank.json"),"formats":results,
                      "confirmation_plan_sha256":sha(a.plan),
                      "fresh_source_qualification":development_path is not None,
                      "promotion_allowed":False,"remaining":["actual runtime actions","speed/memory","portable LoRA quality"]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("select","confirm"):
        q=sub.add_parser(mode)
        for k in ("raw","q4","hybrid","plan","out"): q.add_argument("--"+k,type=Path,required=True)
        for k in ("q4-sha","hybrid-sha"): q.add_argument("--"+k,required=True)
        q.add_argument("--workspace-gib",type=float,default=32)
        q.add_argument("--threads",type=int,default=8)
        if mode=="select":
            for k in ("fit","selection"): q.add_argument("--"+k,type=Path,required=True)
            q.add_argument("--maxiter",type=int,default=30)
            q.add_argument("--code-sweep",action="store_true")
        else:
            for k in ("lock","confirmation"): q.add_argument("--"+k,type=Path,required=True)
            q.add_argument("--lock-sha",required=True)
            q.add_argument("--development-plan",type=Path)
    a=p.parse_args()
    if a.threads<1 or not np.isfinite(a.workspace_gib) or a.workspace_gib<=0:
        p.error("positive finite resource budget required")
    torch.set_num_threads(a.threads)
    (select if a.mode=="select" else confirm)(a)


if __name__=="__main__": main()
