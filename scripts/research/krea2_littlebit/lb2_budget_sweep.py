"""LB2 budget sweep: CPU initial screening, optional CUDA finalist calibration.

No LittleBit 1, no hybrid residual codec, no production loader modifications.
The two-path binary archives are research artifacts, not native runtime archives.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file, load_file

import native_codec as codec
import geometry_codec as geo
import private_correction as pc
import binary_rank_screen as base
import binary_rank_core as old
import qat_core as q
import binary_qat_screen as e
import binary_qat_objective as h
from binary_geometry_screen import backward_metric, unwhiten, residual_target
from binary_qat_coverage import validate_bank, read_panel, pooled_fit, score
from fit_queue import atomic_json
import lb2_budget_core as budget

PROTOCOL = "lb2-budget-v1"
KEYS = ("blocks.0.attn.wk.weight", "blocks.14.attn.wk.weight")
WEIGHTS = (.2, .4, .4)


class PackedRestart(q.Path):
    """Exact hard signs/scales, new uniform .01 shadow magnitudes for QAT."""
    def __init__(self, components):
        nn.Module.__init__(self)
        a,b,row,col,latent = components
        self.a = nn.Parameter(a.float()*.01)
        self.b = nn.Parameter(b.float()*.01)
        for name, v in (("row",row),("col",col),("latent",latent)):
            self.register_buffer(name+"_base", v.float().clone())
            setattr(self, name, nn.Parameter(torch.ones_like(v,dtype=torch.float32)))


def packed_tensors(cs, shape, ranks):
    m,n = shape
    if len(cs)!=len(ranks) or len(cs)!=2:
        raise ValueError("expected two binary paths")
    tensors = {}
    for i, ((a,b,row,col,latent),r) in enumerate(zip(cs,ranks)):
        if [tuple(t.shape) for t in (a,b,row,col,latent)]!=[(r,n),(m,r),(m,),(n,),(r,)]:
            raise ValueError("invalid binary component shape")
        if not ((a.abs()==1).all() and (b.abs()==1).all()):
            raise ValueError("nonbinary signs")
        for name,t in (("row",row),("col",col),("latent",latent)):
            if t.dtype!=torch.bfloat16 or not torch.isfinite(t).all():
                raise ValueError("invalid packed scale")
            tensors[f"{i}.{name}"]=t.cpu().contiguous()
        tensors[f"{i}.a"]=codec._pack(a.cpu()>0,1).contiguous()
        tensors[f"{i}.b"]=codec._pack(b.cpu()>0,1).contiguous()
    expected=sum(budget.path_bytes(m,n,r) for r in ranks)
    if sum(t.nbytes for t in tensors.values())!=expected:
        raise ValueError("payload size mismatch")
    return tensors


def unpack_tensors(tensors, shape, ranks):
    m,n=shape
    if len(ranks)!=2 or set(tensors)!={f"{i}.{k}" for i in range(2) for k in ("a","b","row","col","latent")}:
        raise ValueError("invalid archive inventory")
    cs=[]
    for i,r in enumerate(ranks):
        signs=[]
        for name,dims in (("a",(r,n)),("b",(m,r))):
            p=tensors[f"{i}.{name}"]
            count=math.prod(dims)
            if p.dtype!=torch.uint8 or p.shape!=((count+7)//8,):
                raise ValueError("invalid sign plane")
            values=codec._unpack(p,p.numel()*8,1)
            if values[count:].any():
                raise ValueError("nonzero padding bits")
            signs.append((values[:count].reshape(dims)*2-1).bfloat16())
        cs.append((*signs,*(tensors[f"{i}.{name}"] for name in ("row","col","latent"))))
    # Repack to check canonical sign planes, scale types and all sizes.
    check=packed_tensors(cs,shape,ranks)
    if any(not torch.equal(t,check[k]) for k,t in tensors.items()):
        raise ValueError("archive roundtrip mismatch")
    return cs


def metadata(key, shape, ranks, raw_hash):
    return {"protocol":PROTOCOL,"key":key,"shape":json.dumps(list(shape)),
            "ranks":json.dumps(ranks),"source_sha256":raw_hash}


def archive(out, name, key, shape, ranks, cs, raw_hash):
    tensors=packed_tensors(cs,shape,ranks)
    path=out/(key.replace(".","-")+"-"+name+".safetensors")
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix(".tmp")
    try:
        save_file(tensors,str(tmp),metadata=metadata(key,shape,ranks,raw_hash))
        restored=load_file(str(tmp))
        unpack_tensors(restored,shape,ranks)
        if any(not torch.equal(t,restored[k]) for k,t in tensors.items()):
            raise ValueError("saved archive roundtrip mismatch")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"file":path.name,"sha256":codec.sha256(path),"file_bytes":path.stat().st_size,
            "payload_bytes":sum(t.nbytes for t in tensors.values())}


def read_archive(folder, record, key, shape, ranks, raw_hash):
    path=folder/record["file"]
    if path.resolve().parent!=folder.resolve() or codec.sha256(path)!=record["sha256"]:
        raise ValueError("archive identity mismatch")
    with safe_open(str(path),framework="pt",device="cpu") as f:
        if f.metadata()!=metadata(key,shape,ranks,raw_hash):
            raise ValueError("archive metadata mismatch")
        tensors={k:f.get_tensor(k) for k in f.keys()}
    if sum(t.nbytes for t in tensors.values())!=record["payload_bytes"]:
        raise ValueError("archive byte count mismatch")
    return unpack_tensors(tensors,shape,ranks)


def sketch(target, r, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return torch.svd_lowrank(target.float(),q=min(r+16,*target.shape),niter=4)


@torch.no_grad()
def init_path(svd,r,L):
    a,b=old.balanced(*svd,r)
    a,b=unwhiten(a,b,L)
    # Bounded blockwise joint Procrustes; not the full H5 global rotation.
    a,b=old.rotate(a,b,chunk=128,steps=8)
    return q.Path(a,b)


def evaluate_op(op, panels, refs):
    values=[base.score(op,c,r) for c,r in zip(panels,refs)]
    if not values or any(v[k] is None or not math.isfinite(v[k])
                         for v in values for k in ("raw_forward","raw_dx")):
        raise ValueError("invalid local action energy")
    return {"rows":values,"objective":base.objective(values),
            **{k+"_rms":math.sqrt(sum(v[k]**2 for v in values)/len(values))
               for k in ("raw_forward","raw_dx")}}


def qh2_error(w,p,s):
    state=codec.qh.prepare(p,s,codec._unpack)
    num=den=0.
    for i in range(0,len(w),codec.qh.TILE):
        j=min(i+codec.qh.TILE,len(w))
        raw=geo.hadamard(w[i:j].float())
        d=codec.qh.rows(state,s,i,j,codec._unpack).float()
        num+=float((raw-d).square().sum(dtype=torch.float64))
        den+=float(raw.square().sum(dtype=torch.float64))
    if den<=0:
        raise ValueError("zero raw weight energy")
    return math.sqrt(num/den)


def controls(w,dev,refs):
    m,n=w.shape
    result={}
    for name in ("littlebit2","qh2","q4-had"):
        rank=min(512,m,n)
        p,s=codec.encode(w,name,rank=rank)
        codec.validate(p,s)
        if name=="littlebit2":
            if p.nbytes!=budget.native_bytes(m,n,rank):
                raise ValueError("native LB2 byte mismatch")
            a,b=codec.factors(p,s)
            err=old.weight_error(w,a,b)
            del a,b
        elif name=="qh2":
            err=qh2_error(w,p,s)
        else:
            err=pc.weight_error(w,p,s)
        result[name]={"payload_bytes":p.nbytes,"effective_bits":8*p.nbytes/(m*n),
                      "weight_error":err,"rank":rank if name=="littlebit2" else None,
                      "development":evaluate_op(lambda x,g:pc.operator(p,s,x,g),dev,refs)}
        print("control",name,"objective",result[name]["development"]["objective"],flush=True)
        del p,s
    return result


def screen_projection(w,key,fit,dev,refs,args,row,raw_hash,save):
    m,n=w.shape
    row.update(shape=[m,n],controls={},candidates=budget.plans(m,n,args.max_rank))
    row["controls"]=controls(w,dev,refs)
    save()
    active=[v for v in row["candidates"].values() if v["status"]=="ready"]
    if not active:
        raise ValueError("no feasible two-path budget")
    g=torch.cat([c["dy"].double() for c in fit])
    L=backward_metric(w,g)
    del g
    maxr=max(v["ranks"][0] for v in active)
    primary_svd=sketch((L.T@w.double()).float(),maxr,42)
    for name,rec in row["candidates"].items():
        if rec["status"]!="ready":
            continue
        print(key,name,rec["ranks"],"initializing",flush=True)
        start=time.monotonic()
        r1,r2=rec["ranks"]
        first=init_path(primary_svd,r1,L)
        target=residual_target(w,first)
        second=init_path(sketch((L.T@target.double()).float(),r2,43),r2,L)
        del target
        cs,nb=e.packed([first,second],m,n)
        if nb!=rec["payload_bytes"] or nb>rec["cap_bytes"]:
            raise ValueError("binary budget exceeded")
        rec.update(development=score(w,dev,refs,cs),weight_error=e.error(w,cs),
                   archive=archive(args.out,name,key,(m,n),[r1,r2],cs,raw_hash),
                   status="finished",seconds=time.monotonic()-start)
        print(key,name,"bits",rec["effective_bits"],"objective",rec["development"]["objective"],flush=True)
        save()
        del first,second,cs
    row["status"]="finished"
    save()


def calibrate_projection(w,key,fit,dev,refs,args,row,source,choices,raw_hash,save):
    m,n=w.shape
    row.update(shape=[m,n],candidates={})
    wg=w.cuda()
    pooled=pooled_fit(wg,fit)
    for name in choices:
        rec=source["candidates"][name]
        expected=budget.plans(m,n,args.max_rank)[name]
        if any(rec[k]!=expected[k] for k in ("ranks","cap_bytes","payload_bytes")) or rec["status"]!="finished":
            raise ValueError("screen plan mismatch")
        ranks=rec["ranks"]
        cs=read_archive(args.screen,rec["archive"],key,(m,n),ranks,raw_hash)
        paths=nn.ModuleList([PackedRestart(c) for c in cs]).cuda()
        initial,nb=e.packed(paths,m,n)
        if nb!=rec["payload_bytes"] or any(not torch.equal(a,b) for c,d in zip(cs,initial) for a,b in zip(c,d)):
            raise ValueError("QAT restart changed hard components")
        del cs,initial
        result={"ranks":ranks,"payload_bytes":nb,"cap_bytes":rec["cap_bytes"],
                "effective_bits":rec["effective_bits"],"history":[],"status":"running"}
        row["candidates"][name]=result
        best=None
        start=time.monotonic()
        def record(ps,stats):
            nonlocal best
            components,nb=e.packed(ps,m,n)
            if nb!=rec["payload_bytes"]:
                raise ValueError("calibration changed storage budget")
            ds=score(w,dev,refs,components)
            entry={**stats,"development":ds,"weight_error":e.error(w,components)}
            if stats["step"]==0 and not math.isclose(ds["objective"],rec["development"]["objective"],rel_tol=1e-5,abs_tol=1e-8):
                raise ValueError("screen/restart development parity failed")
            result["history"].append(entry)
            if best is None or ds["objective"]<best[0]["development"]["objective"]:
                best=(entry,components)
            print(key,name,"QAT",stats["step"],ds["objective"],flush=True)
            save()
        record(paths,{"step":0})
        h.optimize(paths,wg,pooled,.00005,warmup=20,steps=100,callback=record,weights=WEIGHTS)
        if result["history"][-1]["step"]!=100:
            raise ValueError("incomplete calibration")
        entry,components=best
        result.update(selected_step=entry["step"],development=entry["development"],
                      weight_error=entry["weight_error"],status="finished",
                      archive=archive(args.out,name,key,(m,n),ranks,components,raw_hash),
                      seconds=time.monotonic()-start)
        del paths,best,components
        torch.cuda.empty_cache()
        save()
    row["status"]="finished"
    save()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--stock",type=Path,required=True,help="completed H3 80-image stock capture bank")
    ap.add_argument("--out",type=Path,required=True,help="new output directory")
    ap.add_argument("--stage",choices=("screen","calibrate"),default="screen")
    ap.add_argument("--screen",type=Path,help="completed screen output directory for calibration")
    ap.add_argument("--threads",type=int,default=8)
    ap.add_argument("--max-rank",type=int,default=2048,help="per path, not total rank")
    a=ap.parse_args()
    if min(a.threads,a.max_rank)<1 or a.out.exists() or (a.stage=="calibrate")!=(a.screen is not None):
        ap.error("positive settings, fresh output and --screen only for calibrate required")
    if a.stage=="calibrate" and not torch.cuda.is_available():
        ap.error("calibrate requires CUDA; screen is CPU-only")
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    if a.stage=="calibrate":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    a.out.mkdir(parents=True)
    start=time.monotonic()
    report={"protocol":PROTOCOL,"stage":a.stage,"status":"running","torch":torch.__version__,
            "keys":list(KEYS),"max_rank_per_path":a.max_rank,"threads":a.threads,
            "scope":"offline local weight/action diagnostics; reused development bank; no LoRA training or native dual-path runtime",
            "confirmation_scored":False,"objective_weights":list(WEIGHTS),
            "initialization":"H5 weighted SVD plus binary residual, block128 joint rotation, equal per-path rank; total rank may exceed matrix rank",
            "projections":[]}
    def save():
        report["seconds"]=time.monotonic()-start
        atomic_json(a.out/"report.json",report)
    try:
        trace=json.loads((a.stock/"trace.json").read_text(encoding="utf-8"))
        prep=json.loads((a.stock/"prepare.json").read_text(encoding="utf-8"))
        if trace.get("case")!="stock" or prep.get("status")!="stock_verified":
            raise ValueError("completed verified stock bank required")
        raw_hash=codec.sha256(a.raw)
        if raw_hash!=prep["raw_sha256"]:
            raise ValueError("raw checkpoint mismatch")
        split=validate_bank(a.stock,trace)
        identity={k:[{"file":r["file"],"step":r["step"],"sha256":r["sha256"]}
                     for r in records] for k,records in split.items()}
        report.update(raw_sha256=raw_hash,split=identity,fit_partition_used=True)
        source=None
        if a.stage=="calibrate":
            path=a.screen/"report.json"
            source=json.loads(path.read_text(encoding="utf-8"))
            if (source["protocol"],source["stage"],source["status"],source["raw_sha256"],source["split"],
                source["keys"],source["max_rank_per_path"])!=(PROTOCOL,"screen","completed",raw_hash,identity,list(KEYS),a.max_rank):
                raise ValueError("incompatible or incomplete screen")
            choices=budget.finalists([r["candidates"] for r in source["projections"]])
            if len(choices)!=2 or choices!=source["finalists"]:
                raise ValueError("invalid locked finalist selection")
            report.update(finalists=choices,screen_sha256=codec.sha256(path),
                          restart="packed hard signs/scales preserved; fresh uniform .01 shadow magnitude",
                          warmup=20,steps=100,sign_lr=.00005,scale_lr=h.SCALE_LR,
                          device=torch.cuda.get_device_name(0))
        save()
        root=Path(__file__).resolve().parents[3]
        int8=codec.import_file("budget_int8",root/"src/fizgig/modules/int8_train.py")
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw:
            for index,key in enumerate(KEYS):
                w=raw.get_tensor(key)
                if w.dtype!=torch.bfloat16 or w.ndim!=2 or not torch.isfinite(w).all():
                    raise ValueError("finite raw BF16 matrix required")
                m,n=w.shape
                fit=[read_panel(a.stock,key,r,trace,m,n) for r in split["fit"]]
                dev=[read_panel(a.stock,key,r,trace,m,n) for r in split["development"]]
                native=codec.stock_layer(w,int8)
                refs=[base.refs(w,c,native) for c in dev]
                row={"key":key,"status":"running"}
                report["projections"].append(row)
                if source is None:
                    screen_projection(w,key,fit,dev,refs,a,row,raw_hash,save)
                else:
                    oldrow=source["projections"][index]
                    if oldrow["key"]!=key or oldrow["shape"]!=[m,n]:
                        raise ValueError("screen projection mismatch")
                    calibrate_projection(w,key,fit,dev,refs,a,row,oldrow,choices,raw_hash,save)
                del w,fit,dev,native,refs
        if source is None:
            choices=budget.finalists([r["candidates"] for r in report["projections"]])
            if len(choices)!=2:
                raise ValueError("need two distinct common finalists")
            report["finalists"]=choices
        if codec.sha256(a.raw)!=raw_hash:
            raise ValueError("raw checkpoint changed")
        for records in identity.values():
            for r in records:
                if codec.sha256(a.stock/r["file"])!=r["sha256"]:
                    raise ValueError("capture changed")
        report["status"]="completed"
    except BaseException as exc:
        report.update(status="error",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__=="__main__":
    main()
