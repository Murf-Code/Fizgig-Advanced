"""Q2/Q4 correction screen: real packed bytes, CPU only, three Krea2 projections."""
import argparse
import json
import math
import time
import traceback
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

import native_codec as codec
import geometry_codec as geo
import hadamard_scale_core as hs
import binary_rank_screen as base
from binary_qat_coverage import KEYS, validate_bank, read_panel
from hadamard_combined_screen import operator
from rank_representation_screen import panel_score
from fit_queue import atomic_json
import qh_overlay_core as core

PROTOCOL="qh-q4-overlay-v1"


def bank(folder,raw_hash):
    trace=json.loads((folder/"trace.json").read_text(encoding="utf-8"))
    prep=json.loads((folder/"prepare.json").read_text(encoding="utf-8"))
    if trace.get("case")!="stock" or prep.get("status")!="stock_verified" or prep["raw_sha256"]!=raw_hash:
        raise ValueError("verified stock bank and matching raw source required")
    split=validate_bank(folder,trace)
    identity={k:[{"file":v["file"],"step":v["step"],"sha256":v["sha256"]} for v in records]
              for k,records in split.items()}
    ids={s["step"]:s["items"][0] for s in trace["steps"]}
    return trace,split,identity,{ids[v["step"]] for part in split.values() for v in part}


def pack(c,bits):
    flat=c.reshape(-1,64)
    return torch.cat([codec._pack(v,bits) for v in flat.split(8192)]) if len(flat) else torch.empty(0,dtype=torch.uint8)


def unpack(p,count,bits):
    stride=64*bits//8
    if p.dtype!=torch.uint8 or p.numel()!=count*stride:
        raise ValueError("code plane length mismatch")
    if not count:
        return torch.empty(0,64,dtype=torch.uint8)
    return torch.cat([codec._unpack(t,t.numel()*8//bits,bits).byte().reshape(-1,64)
                      for t in p.split(8192*stride)])


def write_candidate(folder,key,name,c2,s2,ch,sh,mask,bits,expected,raw_hash):
    m,n=c2.shape
    tiled=(bits==4)
    groupmask=core.groups(mask) if tiled else mask[:,None].expand(m,n//64)
    if groupmask.shape!=s2.shape:
        raise ValueError("precision mask shape mismatch")
    c2=c2.reshape(m,n//64,64); ch=ch.reshape_as(c2)
    tensors={"mask":codec._pack(mask,1),"codes2":pack(c2[~groupmask],2),
             "codes_hi":pack(ch[groupmask],bits),"scales":torch.where(groupmask,sh,s2).contiguous()}
    if sum(t.nbytes for t in tensors.values())!=expected:
        raise ValueError("exact packed byte count mismatch")
    path=folder/(key.replace(".","-")+"-"+name+".safetensors")
    tmp=path.with_suffix(".tmp")
    meta={"protocol":PROTOCOL,"key":key,"shape":json.dumps([m,n]),"source_sha256":raw_hash,
          "mask_shape":json.dumps(list(mask.shape)),"tile_rows":str(core.TILE_ROWS if tiled else 1),
          "high_bits":str(bits),"group":"64","transform":"sylvester-h64"}
    if path.exists(): raise FileExistsError(path)
    try:
        save_file(tensors,str(tmp),metadata=meta)
        with safe_open(str(tmp),framework="pt",device="cpu") as f:
            if f.metadata()!=meta: raise ValueError("metadata mismatch")
        actual=load_file(str(tmp))
        if set(actual)!=set(tensors) or any(not torch.equal(v,actual[k]) for k,v in tensors.items()):
            raise ValueError("archive roundtrip mismatch")
        rawmask=codec._unpack(actual["mask"],actual["mask"].numel()*8,1)
        if rawmask[mask.numel():].any() or not torch.equal(rawmask[:mask.numel()].reshape_as(mask).bool(),mask):
            raise ValueError("mask roundtrip mismatch")
        scales=actual["scales"]
        if scales.dtype!=torch.bfloat16 or not torch.isfinite(scales).all() or (scales<0).any():
            raise ValueError("invalid stored scales")
        d=torch.empty_like(c2,dtype=torch.bfloat16)
        low=unpack(actual["codes2"],int((~groupmask).sum()),2)
        high=unpack(actual["codes_hi"],int(groupmask.sum()),bits)
        if not torch.equal(low,c2[~groupmask]) or not torch.equal(high,ch[groupmask]):
            raise ValueError("decoded code mismatch")
        # Native QH odd levels; existing Q4 symmetric levels.
        for idx,c,b,offset in ((~groupmask,low,2,3),(groupmask,high,bits,7)):
            ss=scales[idx][:,None]
            v=(2*c.int()-offset) if b!=4 else (c.int()-7)
            d[idx]=v.bfloat16()*ss
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return d.reshape(m,n),dict(file=path.name,sha256=codec.sha256(path),payload_bytes=expected,
                               file_bytes=path.stat().st_size,header_bytes=path.stat().st_size-expected)


@torch.no_grad()
def run(w,key,args,raw_hash,old,fresh,int8,row,save):
    m,n=w.shape
    trace,split,_,_=old
    fit=[read_panel(args.stock,key,r,trace,m,n) for r in split["fit"]]
    panels={"development":[read_panel(args.stock,key,r,trace,m,n) for r in split["development"]]}
    if fresh is not None:
        ft,fs,_,_=fresh
        panels["fresh"]=[read_panel(args.fresh_stock,key,r,ft,m,n) for r in fs["development"]]
    native=codec.stock_layer(w,int8)
    with torch.enable_grad():
        refs={k:[base.refs(w,c,native) for c in panel] for k,panel in panels.items()}
    del native
    z=geo.hadamard(w.float())
    x=geo.hadamard(torch.cat([c["x"].float() for c in fit]))
    g=torch.cat([c["dy"].float() for c in fit])
    c2,s2=hs.initial_codes(z,2,tile=8192)
    c3,s3=hs.initial_codes(z,3,tile=8192)
    d2=hs.decode(c2,s2,2); d3=hs.decode(c3,s3,3)
    # Same Q4 codes/scales as existing q4-had codec, using bounded tiles.
    c4=torch.empty_like(c2); s4=torch.empty_like(s2)
    for i in range(0,m,128):
        j=min(i+128,m)
        cc,ss=geo.fitted_codes(z[i:j].reshape(j-i,n//64,64),4,False)
        c4[i:j]=cc.reshape(j-i,n); s4[i:j]=ss
    d4=torch.empty_like(d2)
    for i in range(0,m,128):
        j=min(i+128,m)
        d4[i:j]=((c4[i:j].int()-7).reshape(j-i,n//64,64).bfloat16()*s4[i:j,:,None]).reshape(j-i,n)
    p,s=codec.encode(w,"q4-had")
    codec.validate(p,s)
    for i in range(0,m,128):
        j=min(i+128,m)
        if not torch.equal(d4[i:j],geo._decode_tile(p,s,i,j,torch.bfloat16,codec._unpack)):
            raise ValueError("native Q4 control decode mismatch")
    q4bytes=p.nbytes
    del p,s
    model=core.Fit(z,x,g,d2)
    row.update(shape=[m,n],candidates={},fit_count=len(fit),fit_rows=len(x))
    def record(name,d,nb,archive=None,**extra):
        result={"payload_bytes":nb,"effective_bits":8*nb/(m*n),"pooled_fit_fp32":model.metrics(d),**extra}
        if archive:
            result["archive"]=archive
            result["file_effective_bits"]=8*archive["file_bytes"]/(m*n)
            if archive["file_bytes"]>extra["plan"]["cap_bytes"]:
                raise ValueError("file including metadata exceeds bit cap")
        for k,panel in panels.items():
            result[k]=panel_score(operator(d.bfloat16(),64),panel,refs[k])
        row["candidates"][name]=result
        print(key,name,"dev",result["development"]["objective"],"bytes",nb,flush=True)
        save()
        return result
    basebytes=m*n//4+2*m*(n//64)
    q2=record("q2",d2,basebytes)
    record("q3",d3,m*n*3//8+2*m*(n//64))
    record("q4",d4,q4bytes)
    rowscores=model.row_scores(d3)
    tilescores=model.tile_scores(d4)
    # Diagnostic only: independently rank exact teacher replacements, not an attainable codec.
    oraclescores=model.tile_scores(z)
    for cap in core.CAPS:
        plan=core.plans(m,n,cap,reserve=1024); tag=f"{cap/8:g}"
        mask=core.select(rowscores,plan["mixed_rows"])
        d,ar=write_candidate(args.out,key,"mix-"+tag,c2,s2,c3,s3,mask,3,plan["mixed_bytes"],raw_hash)
        expected=torch.where(mask[:,None],d3,d2)
        if not torch.equal(d,expected): raise ValueError("mixed decoded operator mismatch")
        del expected
        record("mix-"+tag,d,plan["mixed_bytes"],ar,plan=plan,kind="targeted Q2/Q3 rows")
        del d
        mask=core.select(tilescores,plan["tile_count"])
        d,ar=write_candidate(args.out,key,"overlay-"+tag,c2,s2,c4,s4,mask,4,plan["tile_bytes"],raw_hash)
        support=core.groups(mask).repeat_interleave(64,dim=1)
        if not torch.equal(d,torch.where(support,d4,d2)):
            raise ValueError("overlay decoded operator mismatch")
        score=record("overlay-"+tag,d,plan["tile_bytes"],ar,plan=plan,kind="Q4 replacement tiles",
                     isolated_delta_sum=float(tilescores[mask].sum(dtype=torch.float64)))
        score["full_fit_delta"]=score["pooled_fit_fp32"]["objective"]-q2["pooled_fit_fp32"]["objective"]
        score["fit_guard_passed"]=score["full_fit_delta"]<0
        score["file_byte_delta_vs_mixed"]=ar["file_bytes"]-row["candidates"]["mix-"+tag]["archive"]["file_bytes"]
        score["cross_term_delta"]=score["full_fit_delta"]-score["isolated_delta_sum"]
        del d,support
        oracle=core.select(oraclescores,plan["tile_count"])
        # Exact transformed weights on independently selected support. No storage claim,
        # not a certified bound; BF16 evaluation is rounded, pooled fit uses FP32.
        d=torch.where(core.groups(oracle).repeat_interleave(64,dim=1),z,d2.float())
        diag=record("oracle-"+tag,d,plan["tile_bytes"],kind="nondeployable support diagnostic",
                    hypothetical_budget_only=True)
        diag["support_budget_bytes"]=diag.pop("payload_bytes")
        diag["effective_bits"]=None
        del d
        save()
    row["status"]="finished"
    save()


def gates(report):
    out={}
    for tag in ("2.75","3"):
        for panel in ("development","fresh"):
            if panel=="fresh" and not report["fresh_stock"]: continue
            rs=[r["candidates"] for r in report["projections"]]
            def mean(name): return sum(r[name][panel]["objective"] for r in rs)/len(rs)
            q2,q4,c,mix,oracle=(mean(n) for n in ("q2","q4","overlay-"+tag,"mix-"+tag,"oracle-"+tag))
            gap=q2-q4
            if gap<=0: raise ValueError("invalid Q2/Q4 reference gap")
            dx=all(r["overlay-"+tag][panel]["raw_dx_rms"]<=r["q2"][panel]["raw_dx_rms"] for r in rs)
            fit=all(r["overlay-"+tag]["fit_guard_passed"] for r in rs)
            out[tag+"-"+panel]={"q2":q2,"q4":q4,"overlay":c,"mixed":mix,"oracle":oracle,
                "gap_closed":(q2-c)/gap,"oracle_gap_closed":(q2-oracle)/gap,
                "no_family_dx_regression":dx,"fit_guard_passed_all":fit,
                "beats_mixed_mean":c<mix,"numerical_gate":(q2-c)/gap>=.8 and dx and fit and c<mix,
                "independent_source_groups_verified":False,
                "scope":"fresh item IDs only; source-image independence requires human provenance" if panel=="fresh" else "reused exploratory data"}
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--stock",type=Path,required=True)
    ap.add_argument("--fresh-stock",type=Path,help="optional completed independent H3 bank; only dev scored")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=8)
    a=ap.parse_args()
    if a.threads<1 or a.out.exists(): ap.error("positive threads and fresh output required")
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    a.out.mkdir(parents=True)
    start=time.monotonic()
    report={"protocol":PROTOCOL,"status":"running","torch":torch.__version__,"device":"cpu",
            "threads":a.threads,"fresh_stock":str(a.fresh_stock) if a.fresh_stock else None,
            "confirmation_scored":False,"fit_weights":list(core.WEIGHTS),"tile_shape":[16,64],
            "projections":[],"scope":"local offline accuracy only; no runtime or LoRA training"}
    def save():
        report["seconds"]=time.monotonic()-start
        atomic_json(a.out/"report.json",report)
    try:
        raw_hash=codec.sha256(a.raw)
        old=bank(a.stock,raw_hash)
        fresh=bank(a.fresh_stock,raw_hash) if a.fresh_stock else None
        if fresh and (old[3]&fresh[3] or {r["sha256"] for v in old[2].values() for r in v}&
                      {r["sha256"] for v in fresh[2].values() for r in v}):
            raise ValueError("fresh bank overlaps original item IDs or captures")
        report.update(raw_sha256=raw_hash,split=old[2],fresh_split=fresh[2] if fresh else None)
        save()
        root=Path(__file__).resolve().parents[3]
        int8=codec.import_file("overlay_int8",root/"src/fizgig/modules/int8_train.py")
        with safe_open(str(a.raw),framework="pt",device="cpu") as f:
            for key in KEYS:
                w=f.get_tensor(key)
                if w.dtype!=torch.bfloat16 or w.ndim!=2 or not torch.isfinite(w).all():
                    raise ValueError("finite raw BF16 required")
                row={"key":key,"status":"running"}
                report["projections"].append(row)
                run(w,key,a,raw_hash,old,fresh,int8,row,save)
                del w
        if codec.sha256(a.raw)!=raw_hash: raise ValueError("raw source changed")
        for folder,info in ((a.stock,old),(a.fresh_stock,fresh)):
            if info:
                for records in info[2].values():
                    for rec in records:
                        if codec.sha256(folder/rec["file"])!=rec["sha256"]: raise ValueError("capture changed")
        report["gates"]=gates(report)
        report["status"]="completed"
    except BaseException as exc:
        report.update(status="error",error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__=="__main__":
    main()
