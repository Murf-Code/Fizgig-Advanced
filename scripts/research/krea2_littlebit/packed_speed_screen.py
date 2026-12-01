"""Short GPU screen: compare current packed, wide torch, fused wide and native INT8.
Actual 2-forward + input-backward operation, not whole-model training.
"""
import argparse
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open
import native_codec as codec
import q4_fast as fast
import qh_overlay_runtime as overlay
import packed_wide as wide
import q4_execution as execution
from q4_execution_prepare import prepare as prepare_execution
from q4_workspace_bench import interleaved
from fit_queue import atomic_json

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))


def rel(a,b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-20))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--prepared",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tokens",type=int,default=4356)
    ap.add_argument("--warmup",type=int,default=2)
    ap.add_argument("--repeat",type=int,default=5)
    ap.add_argument("--slab-mib",type=int,nargs="+",default=[64,192])
    ap.add_argument("--execution-q4-dir",type=Path,default=None,help="prepare/reuse lossless nibble archive and benchmark direct GEMM")
    ap.add_argument("--backend",choices=("auto","torch","triton"),default="auto")
    a=ap.parse_args()
    if not torch.cuda.is_available(): ap.error("CUDA required")
    if a.out.exists() or min(a.tokens,a.repeat,a.warmup,*a.slab_mib)<=0 or len(set(a.slab_mib))!=len(a.slab_mib):
        ap.error("fresh output and positive unique settings required")
    if a.backend=="triton" and wide.triton is None: ap.error("Triton not installed")
    backends=["torch","triton"] if a.backend=="auto" and wide.triton is not None else ["torch" if a.backend=="auto" else a.backend]
    prep=json.loads(a.prepared.read_text(encoding="utf-8"))
    if prep.get("status")!="completed" or prep.get("protocol")!="compression-closeout-v1": raise ValueError("completed preparation required")
    print("[speed] Verifying existing source and archives",flush=True)
    if codec.sha256(a.raw)!=prep["raw_sha256"]: raise ValueError("raw SHA mismatch")
    archives={"q4-had":prep["q4"],overlay.NAME:prep["hybrid"]}
    for rec in archives.values():
        if codec.sha256(rec["file"])!=rec["sha256"]: raise ValueError("archive SHA mismatch")
    execution_path=None
    if a.execution_q4_dir is not None:
        execution_path=prepare_execution(archives['q4-had']['file'],archives['q4-had']['sha256'],a.execution_q4_dir,prep['raw_sha256'])
    torch.cuda.init()
    free,total=torch.cuda.mem_get_info()
    cap=min(3*2**30,free-512*2**20)
    if cap<=0: raise RuntimeError("insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report={"status":"running","device":torch.cuda.get_device_name(),"torch":str(torch.__version__),
            "triton":getattr(wide.triton,"__version__",None),"backends":backends,"tokens":a.tokens,
            "allocator_cap_bytes":cap,"raw_sha256":prep["raw_sha256"],"archives":archives,
            "slab_mib":a.slab_mib,"projections":[]}
    def save(): atomic_json(a.out,report)
    from fizgig.modules import int8_train
    try:
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw:
            for family in codec.MODULES:
                key="blocks.0."+family+".weight"
                w=raw.get_tensor(key)
                m,n=w.shape
                torch.manual_seed(42)
                x=torch.randn(a.tokens,n,device="cuda",dtype=torch.bfloat16)
                dy=torch.randn(a.tokens,m,device="cuda",dtype=torch.bfloat16)
                layer=codec.stock_layer(w,int8_train).cuda()
                del w
                def stock():
                    with torch.no_grad(): layer(x)
                    z=x.detach().requires_grad_(True)
                    with torch.enable_grad():
                        y=layer(z)
                        dx=torch.autograd.grad(y,z,dy)[0]
                    return y,dx
                row={"key":key,"shape":[m,n],"stock":interleaved({"stock":stock},a.warmup,a.repeat)["stock"],"formats":{}}
                report["projections"].append(row)
                print("[speed]",key,"INT8",row["stock"].get("median_ms"),flush=True)
                del stock,layer
                torch.cuda.empty_cache()
                for name,archive in archives.items():
                    with safe_open(archive["file"],framework="pt",device="cpu") as ar:
                        s=codec.manifest(ar)[key]
                        p=ar.get_tensor(key).cuda()
                    if s["shape"]!=[m,n] or s["codec"]!=name: raise ValueError("archive shape mismatch")
                    down=family=="mlp.down"
                    if name=="q4-had":
                        oldf=lambda:fast.forward(x,p,s,down)
                        oldb=lambda:fast.backward(dy,p,s,down,False)
                    else:
                        oldf=lambda:overlay.forward(x,p,s,codec._unpack)
                        oldb=lambda:overlay.backward(dy,p,s,codec._unpack)
                    def replay(f,b):
                        with torch.no_grad():
                            f()
                            y=f()
                            dx=b()
                        return y,dx
                    arms={"current":lambda:replay(oldf,oldb)}
                    rec={"candidates":{}}
                    row["formats"][name]=rec
                    for backend in backends:
                        try:
                            prepared=wide.state(p,s)
                            for i in range(0,m,128):
                                j=min(m,i+128)
                                ref=(wide.decode(p,s,i,j,"torch",prepared) if name==overlay.NAME else
                                     __import__("geometry_codec")._decode_tile(p,s,i,j,torch.bfloat16,codec._unpack))
                                got=wide.decode(p,s,i,j,backend,prepared)
                                if not torch.equal(got,ref): raise ValueError("non-bitwise decode at row "+str(i))
                                del ref,got
                            del prepared
                            for budget in a.slab_mib:
                                label=f"{backend}-{budget}"
                                arms[label]=lambda budget=budget,backend=backend:replay(
                                    lambda:wide.forward(x,p,s,budget,backend),lambda:wide.backward(dy,p,s,budget,backend))
                        except Exception as exc:
                            rec["candidates"][backend]={"status":"decode_failed","error":str(exc)}
                            torch.cuda.empty_cache()
                    if execution_path is not None and name=="q4-had":
                        with safe_open(str(execution_path),framework="pt",device="cpu") as ar:
                            ep=ar.get_tensor(key).cuda()
                        for i in range(0,m,128):
                            j=min(m,i+128)
                            if not torch.equal(execution.decode(ep,execution.execution_spec(s),i,j),wide.decode(p,s,i,j,"torch")):
                                raise ValueError("execution archive decode mismatch")
                        if "triton" in backends:
                            arms["execution-direct"]=lambda:replay(lambda:execution.action(x,ep,execution.execution_spec(s)),lambda:execution.action(dy,ep,execution.execution_spec(s),back=True))
                        else:
                            rec["candidates"]["execution-direct"]={"status":"unavailable","error":"Triton CUDA required"}
                    # Keep unsupported compiler/runtime arms separate; no fallback.
                    for label,fn in arms.items():
                        try:
                            refy,refdx=arms["current"]()
                            y,dx=fn()
                            errors=[rel(y,refy),rel(dx,refdx)]
                            finite=bool(torch.isfinite(y).all() and torch.isfinite(dx).all())
                            del y,dx,refy,refdx
                            if not finite or max(errors)>.015:
                                rec["candidates"][label]={"status":"numerical_reject","relative_l2":errors}
                                continue
                            timing=interleaved({label:fn},a.warmup,a.repeat)[label]
                            timing["relative_l2"]=errors
                            rec["candidates"][label]=timing
                            print(" ",name,label,timing.get("median_ms"),timing["status"],flush=True)
                        except Exception as exc:
                            rec["candidates"][label]={"status":"failed","error":str(exc)}
                        finally:
                            torch.cuda.empty_cache()
                            save()
                    del p,arms,oldf,oldb,fn
                    if execution_path is not None and name=='q4-had': del ep
                    torch.cuda.empty_cache()
                del x,dy
        for name in archives:
            labels={k for row in report["projections"] for k in row["formats"][name]["candidates"]}
            for label in labels:
                rows=[row["formats"][name]["candidates"].get(label,{}) for row in report["projections"]]
                if all(v.get("status")=="finished" for v in rows) and all(row["stock"]["status"]=="finished" for row in report["projections"]):
                    elapsed=sum(v["median_ms"] for v in rows)
                    stock_ms=sum(row["stock"]["median_ms"] for row in report["projections"])
                    report.setdefault("aggregate",{}).setdefault(name,{})[label]={"proxy_ms":elapsed,"ratio_to_int8":elapsed/stock_ms,
                        "max_extra_allocated_bytes":max(v["extra_allocated_bytes"] for v in rows)}
        report["status"]="completed"
    except Exception as exc:
        report.update(status="error",error=str(exc))
        raise
    finally: save()


if __name__=="__main__": main()
