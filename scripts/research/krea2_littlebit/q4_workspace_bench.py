"""Isolated Q4 workspace / rotation screen. No training dispatch or archive changes."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open
import native_codec as codec
import geometry_codec as geo
import grouped_q6 as grouped
from kernel_bench import error, clean
from qh_reuse import hash_with_progress
from fit_queue import atomic_json


def high_error(a,b):
    a,b=a.double(),b.double()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {"finite":False,"relative_l2":None,"max_abs":None}
    d=a-b
    return {"finite":True,"relative_l2":float(d.norm())/max(float(b.norm()),1e-30),
            "max_abs":float(d.abs().max())}


def h64(device):
    h=torch.ones((1,1),dtype=torch.float32,device=device)
    for _ in range(6):
        h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    return h/8


def rotate(x,h,mode):
    if mode=="eager":
        return geo.hadamard(x)
    if mode=="fp32":
        return (x.float().reshape(-1,64)@h).reshape(x.shape).to(x.dtype)
    if mode=="bf16":
        if x.dtype!=torch.bfloat16 or h.dtype!=torch.bfloat16:
            raise ValueError("BF16 rotation only allowed for BF16 input")
        return (x.reshape(-1,64)@h).reshape(x.shape)
    raise ValueError(mode)


def fill(slab,p,s,i,j,decode_rows):
    """Bound scratch lifetime to a subtile; storage tiles stay 128 rows."""
    if decode_rows<128 or decode_rows%128 or slab.shape[0]<j-i:
        raise ValueError("invalid workspace geometry")
    for k in range(i,j,decode_rows):
        end=min(k+decode_rows,j)
        slab[k-i:end-i].copy_(grouped.decode(p,s,k,end,slab.dtype,True))
    return slab[:j-i]


def workspace(p,s,rows,dtype):
    if rows<128 or rows%128:
        raise ValueError("invalid GEMM rows")
    return torch.empty((min(rows,s["shape"][0]),s["shape"][1]),device=p.device,dtype=dtype)


def sweep(p,s,dr,gr,check=False):
    m,n=s["shape"]
    slab=workspace(p,s,gr,torch.bfloat16)
    for i in range(0,m,gr):
        j=min(i+gr,m)
        w=fill(slab,p,s,i,j,dr)
        if check:
            for k in range(i,j,128):
                end=min(k+128,j)
                ref=geo._decode_tile(p,s,k,end,slab.dtype,codec._unpack)
                if not torch.equal(w[k-i:end-i],ref):
                    raise ValueError("decoded weight mismatch")
    return slab


def fwd(x,p,s,dr,gr,h,mode):
    z=rotate(x,h,mode)
    slab=workspace(p,s,gr,z.dtype)
    m,n=s["shape"]
    y=torch.empty((*x.shape[:-1],m),device=x.device,dtype=x.dtype)
    for i in range(0,m,gr):
        j=min(i+gr,m)
        y[...,i:j]=F.linear(z,fill(slab,p,s,i,j,dr))
    return y


def bwd(dy,p,s,dr,gr,h,mode,fp32_partial=False):
    m,n=s["shape"]
    slab=workspace(p,s,gr,dy.dtype)
    dx=torch.zeros((*dy.shape[:-1],n),device=dy.device,dtype=torch.float32)
    for i in range(0,m,gr):
        j=min(i+gr,m)
        w=fill(slab,p,s,i,j,dr)
        if fp32_partial:
            partial=torch.mm(dy[...,i:j].reshape(-1,j-i),w,out_dtype=torch.float32).reshape(dx.shape)
        else:
            partial=(dy[...,i:j]@w).float()
        dx.add_(partial)
        del partial
    return rotate(dx,h,mode).to(dy.dtype)


def interleaved(arms,warmup,repeat):
    """Rotate arm order; synchronize each invocation; retain no results."""
    out={k:{"status":"finished","samples_ms":[],"cuda_event_samples_ms":[],
            "peak_allocated_bytes":0,"peak_reserved_bytes":0,
            "extra_allocated_bytes":0} for k in arms}
    names=list(arms)
    for step in range(warmup+repeat):
        for k in names[step%len(names):]+names[:step%len(names)]:
            r=out[k]
            if r["status"]!="finished":
                continue
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start=time.perf_counter()
                a.record()
                y=arms[k]()
                b.record()
                torch.cuda.synchronize()
                if step>=warmup:
                    r["samples_ms"].append((time.perf_counter()-start)*1000)
                    r["cuda_event_samples_ms"].append(a.elapsed_time(b))
                    peak=torch.cuda.max_memory_allocated()
                    r["peak_allocated_bytes"]=max(r["peak_allocated_bytes"],peak)
                    r["peak_reserved_bytes"]=max(r["peak_reserved_bytes"],torch.cuda.max_memory_reserved())
                    r["extra_allocated_bytes"]=max(r["extra_allocated_bytes"],peak-base)
                del y
            except torch.cuda.OutOfMemoryError as e:
                r.update(status="cuda_oom",error=str(e))
                clean()
            except (TypeError,NotImplementedError,RuntimeError) as e:
                if k!="workspace_fp32_partial": raise
                r.update(status="unsupported_or_failed",error=str(e))
    for r in out.values():
        if r["status"]=="finished":
            r["median_ms"]=statistics.median(r["samples_ms"])
            r["cuda_event_median_ms"]=statistics.median(r["cuda_event_samples_ms"])
    return out


def same_archive_reference(x,dy,p,s,h):
    """FP64 reference on eight synthetic tokens; no full dense double weight."""
    x=x[:8].double()
    dy=dy[:8].double()
    m,n=s["shape"]
    hd=h.double()
    z=(x.reshape(-1,64)@hd).reshape(x.shape)
    dx=torch.zeros_like(x)
    y=torch.empty((len(x),m),device=x.device,dtype=torch.float64)
    for i in range(0,m,128):
        j=min(i+128,m)
        w=geo._decode_tile(p,s,i,j,torch.bfloat16,codec._unpack).double()
        y[:,i:j]=z@w.T
        dx+=dy[:,i:j]@w
    return y,(dx.reshape(-1,64)@hd).reshape(dx.shape)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","archive","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--tokens",type=int,default=1280)
    ap.add_argument("--warmup",type=int,default=2)
    ap.add_argument("--repeat",type=int,default=5)
    ap.add_argument("--budget-gib",type=float,default=3)
    args=ap.parse_args()
    if args.out.exists() or min(args.tokens,args.warmup,args.repeat,args.budget_gib)<=0:
        ap.error("fresh output and positive settings required")
    if not torch.cuda.is_available():
        ap.error("CUDA required")
    torch.cuda.init()
    free,total=torch.cuda.mem_get_info()
    cap=int(args.budget_gib*2**30)
    if cap>total:
        ap.error("allocator cap exceeds physical memory")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    raw_hash=hash_with_progress(args.raw,"raw BF16")
    archive_hash=hash_with_progress(args.archive,"Q4 archive")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    report={"status":"running","scope":"isolated two real Q4 projections, synthetic tokens; no LoRA/swap",
            "raw_sha256":raw_hash,"archive_sha256":archive_hash,"tokens":args.tokens,
            "seed":42,"device":torch.cuda.get_device_name(),"torch":torch.__version__,"cuda":torch.version.cuda,
            "allocator_budget_gib":args.budget_gib,"initial_free_bytes":free,"physical_bytes":total,
            "tf32":False,"bf16_reduced_precision_reduction":False,
            "warmup":args.warmup,"repeat":args.repeat,"projections":[],
            "reserve_scope":"shared caching allocator across interleaved arms; not isolated per-arm reservation"}
    def save(): atomic_json(args.out,report)
    try:
        with torch.no_grad(),safe_open(str(args.archive),framework="pt",device="cpu") as a, safe_open(str(args.raw),framework="pt",device="cpu") as raw:
            specs=codec.manifest(a)
            if set(specs)!=codec.ELIGIBLE or set(a.keys())!=codec.ELIGIBLE or (a.metadata() or {}).get("source_sha256")!=raw_hash:
                raise ValueError("archive identity mismatch")
            h=h64("cuda")
            hb=h.bfloat16()
            for family in ("mlp.up","mlp.down"):
                key="blocks.0."+family+".weight"
                s=specs[key]
                sl=raw.get_slice(key)
                if s["codec"]!="q4-had" or sl.get_dtype()!="BF16" or sl.get_shape()!=s["shape"]:
                    raise ValueError("Q4 archive/raw layout mismatch")
                p=a.get_tensor(key).cuda()
                codec.validate(p,s)
                m,n=s["shape"]
                torch.manual_seed(42)
                x=torch.randn(args.tokens,n,device="cuda",dtype=torch.bfloat16)
                dy=torch.randn(args.tokens,m,device="cuda",dtype=torch.bfloat16)
                u=torch.randn(args.tokens,n,device="cuda",dtype=torch.float32)
                rec={"key":key,"shape":[m,n],"rotation":{},"decode":{},"integrated":{}}
                report["projections"].append(rec)
                print(key,"H64",flush=True)
                for label,v,modes in (("forward_bf16",x,("eager","fp32","bf16")),
                                      ("backward_fp32",u,("eager","fp32"))):
                    ref=geo.hadamard(v)
                    ref64=(v[:8].double().reshape(-1,64)@h.double()).reshape(v[:8].shape)
                    funcs={mode:(lambda mode=mode:rotate(v,hb if mode=="bf16" else h,mode)) for mode in modes}
                    rr=interleaved(funcs,args.warmup,args.repeat)
                    for mode,fn in funcs.items():
                        if rr[mode]["status"]=="finished":
                            z=fn()
                            rr[mode].update(error=error(z,ref),bitwise=torch.equal(z,ref),
                                            fp64_sample_error=high_error(z[:8],ref64))
                            del z
                    rec["rotation"][label]=rr
                    del ref,ref64,funcs
                del u,v
                save()
                print(key,"complete decode sweeps",flush=True)
                funcs={str(dr):(lambda dr=dr:sweep(p,s,dr,1536)) for dr in (128,256,384,512)}
                rr=interleaved(funcs,args.warmup,args.repeat)
                for k,r in rr.items():
                    if r["status"]=="finished":
                        try:
                            sweep(p,s,int(k),1536,check=True)
                            r["decoded_bitwise"]=True
                        except ValueError as e:
                            r.update(status="decode_mismatch",error=str(e))
                        except torch.cuda.OutOfMemoryError as e:
                            r.update(status="cuda_oom",error=str(e))
                rec["decode"]=rr
                save()
                winners=sorted((k for k,r in rr.items() if r["status"]=="finished"),key=lambda k:rr[k]["median_ms"])[:2]
                if not winners: raise RuntimeError("no valid decoder")
                print(key,"integrated",winners,flush=True)
                legacy_f=lambda:geo.forward(x,p,s,codec._unpack,codec.factors)
                legacy_b=lambda:geo.backward(dy,p,s,codec._unpack,codec.factors)
                rows,batched=(1024,False) if family=="mlp.down" else (512,True)
                ff={"legacy":legacy_f,"prior_winner":lambda:grouped.forward(x,p,s,rows,batched)}
                bb={"legacy":legacy_b,"prior_winner":lambda:grouped.backward(dy,p,s,rows,batched)}
                configs={}
                for dr in map(int,winners):
                    for gr in (512,1024,1536):
                        name=f"d{dr}-g{gr}"
                        sweep(p,s,dr,gr,check=True)
                        ff[name]=lambda dr=dr,gr=gr:fwd(x,p,s,dr,gr,h,"eager")
                        bb[name]=lambda dr=dr,gr=gr:bwd(dy,p,s,dr,gr,h,"eager")
                        configs[name]=(dr,gr)
                timings_f=interleaved(ff,args.warmup,args.repeat)
                timings_b=interleaved(bb,args.warmup,args.repeat)
                valid=[k for k in configs if timings_f[k]["status"]==timings_b[k]["status"]=="finished"]
                if valid:
                    best=min(valid,key=lambda k:timings_f[k]["median_ms"]+timings_b[k]["median_ms"])
                    dr,gr=configs[best]
                    rec["selected_workspace"]=best
                    # Independent dense H64 and FP32-partial candidates, not mixed into decode screening.
                    ff2={"workspace_eager":ff[best],
                         "workspace_h64_fp32":lambda:fwd(x,p,s,dr,gr,h,"fp32"),
                         "workspace_h64_bf16":lambda:fwd(x,p,s,dr,gr,hb,"bf16")}
                    bb2={"workspace_eager":bb[best],
                         "workspace_h64_fp32":lambda:bwd(dy,p,s,dr,gr,h,"fp32"),
                         "workspace_fp32_partial":lambda:bwd(dy,p,s,dr,gr,h,"eager",True)}
                    timings_f.update(interleaved(ff2,args.warmup,args.repeat))
                    timings_b.update(interleaved(bb2,args.warmup,args.repeat))
                    ff.update(ff2); bb.update(bb2)
                y,dx=legacy_f(),legacy_b()
                yf64,dx64=same_archive_reference(x,dy,p,s,h)
                for phase,funcs,timing,ref,high in (("forward",ff,timings_f,y,yf64),("backward",bb,timings_b,dx,dx64)):
                    for name,r in timing.items():
                        if r["status"]=="finished":
                            z=funcs[name]()
                            r.update(legacy_error=error(z,ref),fp64_sample_error=high_error(z[:8],high))
                            if not r["legacy_error"]["finite"]: r["status"]="nonfinite"
                            del z
                        rec["integrated"].setdefault(name,{})[phase]=r
                save()
                del p,x,dy,y,dx,yf64,dx64,ff,bb,legacy_f,legacy_b
                clean()
        report["status"]="completed"
    except Exception as e:
        report.update(status="error",error=str(e))
        raise
    finally:
        save()


if __name__=="__main__":
    main()
