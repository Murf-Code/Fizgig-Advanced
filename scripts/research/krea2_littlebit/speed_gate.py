"""One resident projection at a time; canonical decoded weight numerical oracle."""
import argparse
import json
import math
from pathlib import Path
import sys
import torch
from safetensors import safe_open
import native_codec as codec
import geometry_codec as geo
import q4_execution as ex
import q4_fast
import qh_overlay_runtime as overlay
import packed_wide as wide
import speed_runtime as rt
from q4_workspace_bench import interleaved
from fit_queue import atomic_json

RATIO=1.10
ERROR=.015
CACHE_MIB=256
ROOT=Path(__file__).resolve().parents[3]


def select(rows,formats,ratio=RATIO):
    if not rows or any(r["stock"].get("status")!="finished" for r in rows): return {}
    baseline=sum(r["stock"]["median_ms"] for r in rows)
    if not math.isfinite(baseline) or baseline<=0: return {}
    winners={}
    for name,modes in formats.items():
        options=[]
        for mode in modes:
            vals=[r["formats"].get(name,{}).get(mode,{}) for r in rows]
            if not all(v.get("status")=="finished" and v.get("numerical_pass") is True and
                       math.isfinite(v["median_ms"]) and v["median_ms"]>0 for v in vals): continue
            elapsed=sum(v["median_ms"] for v in vals)
            if elapsed<=ratio*baseline: options.append((elapsed,mode))
        if options:
            elapsed,mode=min(options)
            winners[name]={"mode":mode,"ratio_to_int8":elapsed/baseline}
    return winners


def canonical_dense(p,s):
    m,n=s["shape"]
    if s["codec"]=="q4-had":
        return torch.cat([geo._decode_tile(p,s,i,min(i+128,m),torch.bfloat16,codec._unpack) for i in range(0,m,128)])
    state=overlay.prepare(p,s,codec._unpack)
    return torch.cat([overlay.rows(state,s,i,min(i+128,m)) for i in range(0,m,128)])


def rel(a,b):
    aa,bb=a.float(),b.float()
    value=float((aa-bb).norm()/bb.norm().clamp_min(1e-20))
    return value if math.isfinite(value) else None


def actions(x,dy,p,s,mode):
    with torch.no_grad(): rt.action(x,p,s,mode)
    z=x.detach().requires_grad_(True)
    with rt.replay_scope(CACHE_MIB if mode=="reuse" else 0),torch.enable_grad():
        y=rt.Frozen.apply(z,p,s,mode,"triton")
        dx=torch.autograd.grad(y,z,dy)[0]
    return y.detach(),dx


def run(raw,prepared,execution,out,tokens,warmup=2,repeat=5):
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.modules import int8_train
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    prep=json.loads(prepared.read_text(encoding="utf-8"))
    ep=execution/"q4-execution.safetensors"
    em=json.loads((execution/"execution-report.json").read_text(encoding="utf-8"))
    if (prep.get("status")!="completed" or prep.get("protocol")!="compression-closeout-v1" or
        em.get("protocol")!=ex.NAME or em.get("status")!="completed" or em.get("raw_sha256")!=prep["raw_sha256"] or
        em.get("source_sha256")!=prep["q4"]["sha256"] or codec.sha256(ep)!=em["archive_sha256"] or
        codec.sha256(raw)!=prep["raw_sha256"]): raise ValueError("archive provenance mismatch")
    archives={"q4-had":prep["q4"],overlay.NAME:prep["hybrid"]}
    for v in archives.values():
        if codec.sha256(v["file"])!=v["sha256"]: raise ValueError("canonical checksum mismatch")
    torch.cuda.init()
    free,total=torch.cuda.mem_get_info()
    cap=min(3*2**30,free-512*2**20)
    if cap<=0: raise RuntimeError("insufficient CUDA headroom")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    modes={"q4-had":rt.MODES,overlay.NAME:("wide","reuse")}
    report={"status":"running","protocol":"packed-speed-gate-v2","tokens":tokens,"rows":[],"winners":{},
            "device":torch.cuda.get_device_name(),"torch":str(torch.__version__),"triton":getattr(wide.triton,"__version__",None),
            "allocator_cap_bytes":cap,"max_ratio":RATIO,"error_limit":ERROR,"cache_mib":CACHE_MIB,
            "scope":"synthetic inputs at observed padded token lengths; 2 forward + input backward; no H2D"}
    def save(): atomic_json(out,report)
    try:
        if wide.triton is None:
            report["status"]="unsupported_backend"; return 2
        with safe_open(str(raw),framework="pt",device="cpu") as src:
            for t in tokens:
                for family in codec.MODULES:
                    key="blocks.0."+family+".weight"
                    raww=src.get_tensor(key)
                    m,n=raww.shape
                    torch.manual_seed(42)
                    x=torch.randn(t,n,device="cuda",dtype=torch.bfloat16)
                    dy=torch.randn(t,m,device="cuda",dtype=torch.bfloat16)
                    layer=codec.stock_layer(raww,int8_train).cuda()
                    del raww
                    def native():
                        with torch.no_grad(): layer(x)
                        z=x.detach().requires_grad_(True)
                        with torch.enable_grad():
                            y=layer(z); dx=torch.autograd.grad(y,z,dy)[0]
                        return y.detach(),dx
                    stock=interleaved({"stock":native},warmup,repeat)["stock"]
                    stock["weight_bytes"]=layer.weight.nbytes+layer._int8_wscale.nbytes
                    del layer,native
                    torch.cuda.empty_cache()
                    row={"key":key,"tokens":t,"stock":stock,"formats":{}}
                    report["rows"].append(row)
                    for name,ar in archives.items():
                        with safe_open(ar["file"],framework="pt",device="cpu") as f:
                            s=codec.manifest(f)[key]; canonical=f.get_tensor(key)
                        if s["shape"]!=[m,n] or s["codec"]!=name: raise ValueError("wrong canonical spec")
                        w=canonical_dense(canonical,s)
                        wg=w.cuda()
                        with torch.no_grad():
                            refy=torch.nn.functional.linear(q4_fast.rotate(x),wg).cpu()
                            refdx=q4_fast.rotate((dy@wg).float()).bfloat16().cpu()
                        del wg
                        torch.cuda.empty_cache()
                        if name=="q4-had":
                            with safe_open(str(ep),framework="pt",device="cpu") as f:
                                es=codec.manifest(f)[key]; payload=f.get_tensor(key)
                                if f.metadata().get("protocol")!=ex.NAME or es!=ex.execution_spec(s): raise ValueError("wrong execution spec")
                            if not torch.equal(ex.restore(payload,es),canonical): raise ValueError("execution inverse mismatch")
                        else: es,payload=s,canonical
                        results=row["formats"][name]={}
                        # Old control: original representation only.
                        p=canonical.cuda()
                        def current():
                            with torch.no_grad():
                                if name=="q4-had":
                                    down=family=="mlp.down"; q4_fast.forward(x,p,s,down)
                                    return q4_fast.forward(x,p,s,down),q4_fast.backward(dy,p,s,down,False)
                                overlay.forward(x,p,s,codec._unpack)
                                return overlay.forward(x,p,s,codec._unpack),overlay.backward(dy,p,s,codec._unpack)
                        try:
                            results["current"]=interleaved({"current":current},warmup,repeat)["current"]
                            results["current"]["weight_bytes"]=p.nbytes
                        except Exception as exc: results["current"]={"status":"failed","error":str(exc)}
                        del current,p
                        torch.cuda.empty_cache()
                        p=payload.cuda()
                        try:
                            state=wide.state(p,es) if name!= "q4-had" else None
                            for i in range(0,m,128):
                                j=min(i+128,m)
                                got=ex.fused_decode(p,es,i,j) if name=="q4-had" else wide.decode(p,es,i,j,"triton",state)
                                if not torch.equal(got.cpu(),w[i:j]): raise ValueError("fused decode mismatch")
                                del got
                            del state
                        except Exception as exc:
                            results["decode"]={"status":"failed","error":str(exc)}
                            del p,w,refy,refdx
                            torch.cuda.empty_cache(); save(); continue
                        del w
                        good={}
                        for mode in modes[name]:
                            try:
                                y,dx=actions(x,dy,p,es,mode)
                                errors=[rel(y.cpu(),refy),rel(dx.cpu(),refdx)]
                                del y,dx
                                if any(e is None or e>ERROR for e in errors):
                                    results[mode]={"status":"numerical_reject","relative_l2":errors}; continue
                                good[mode]=lambda mode=mode:actions(x,dy,p,es,mode)
                                results[mode]={"relative_l2":errors,"numerical_pass":True}
                            except Exception as exc:
                                results[mode]={"status":"failed","error":str(exc)}
                            finally: torch.cuda.empty_cache()
                        for mode,fn in good.items():
                            try:
                                timing=interleaved({mode:fn},warmup,repeat)[mode]
                                results[mode].update(timing,weight_bytes=p.nbytes)
                            except Exception as exc: results[mode].update(status="failed",error=str(exc))
                            finally: torch.cuda.empty_cache()
                        del p,good,refy,refdx
                        save()
                    del x,dy
                    torch.cuda.empty_cache()
                    print("[speed gate]",key,t,flush=True)
        report["winners"]=select(report["rows"],modes)
        report["status"]="completed" if report["winners"] else "no_qualifying_candidate"
        return 0 if report["winners"] else 3
    except Exception as exc:
        report.update(status="error",error=str(exc)); raise
    finally: save()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for p in ("raw","prepared","execution","out"): ap.add_argument("--"+p,type=Path,required=True)
    ap.add_argument("--tokens",type=int,nargs="+",required=True)
    a=ap.parse_args()
    if any(t<=0 or t%256 for t in a.tokens): ap.error("actual padded token counts required")
    return run(a.raw,a.prepared,a.execution,a.out,a.tokens)

if __name__=="__main__": sys.exit(main())
