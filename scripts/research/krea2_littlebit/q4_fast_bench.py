"""Full-size frozen Q4 operator screen. Reuses locked archive; no training changes."""
import argparse
from pathlib import Path
import sys
import torch
from safetensors import safe_open
import native_codec as codec
import geometry_codec as geo
import grouped_q6 as grouped
import q4_fast as fast
from q4_workspace_bench import interleaved, same_archive_reference, high_error, h64
from kernel_bench import error, clean
from qh_reuse import hash_with_progress
from fit_queue import atomic_json

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","archive","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--tokens",type=int,nargs="+",default=[320,1280,2560])
    ap.add_argument("--warmup",type=int,default=2)
    ap.add_argument("--repeat",type=int,default=5)
    ap.add_argument("--budget-gib",type=float,default=3)
    a=ap.parse_args()
    if a.out.exists() or min(*a.tokens,a.warmup,a.repeat,a.budget_gib)<=0 or len(set(a.tokens))!=len(a.tokens):
        ap.error("fresh output, positive settings and unique token counts required")
    if not torch.cuda.is_available(): ap.error("CUDA required")
    torch.cuda.init()
    free,total=torch.cuda.mem_get_info()
    cap=int(a.budget_gib*2**30)
    if cap>total: ap.error("allocator cap exceeds physical memory")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report={"status":"running","scope":"block 0 all eight full-size archived Q4 projections; synthetic inputs; no LoRA/swap",
            "device":torch.cuda.get_device_name(),"torch":torch.__version__,"cuda":torch.version.cuda,
            "tokens":a.tokens,"seed":42,"warmup":a.warmup,"repeat":a.repeat,
            "budget_gib":a.budget_gib,"initial_free_bytes":free,"physical_bytes":total,
            "tf32":False,"bf16_reduced_precision_reduction":False,
            "reserve_scope":"shared allocator across interleaved arms",
            "projections":[]}
    def save(): atomic_json(a.out,report)
    try:
        report["raw_sha256"]=hash_with_progress(a.raw,"raw BF16")
        report["archive_sha256"]=hash_with_progress(a.archive,"Q4 archive")
        if report["archive_sha256"]!="b8c19f926409865ca6fca310df64488b9817d9c8cf093f75a2e4cb3be0f57ec7":
            raise ValueError("expected locked Q4 archive")
        save()
        from fizgig.modules import int8_train
        with safe_open(str(a.archive),framework="pt",device="cpu") as ar, safe_open(str(a.raw),framework="pt",device="cpu") as raw:
            specs=codec.manifest(ar)
            if set(specs)!=codec.ELIGIBLE or set(ar.keys())!=codec.ELIGIBLE or (ar.metadata() or {}).get("source_sha256")!=report["raw_sha256"]:
                raise ValueError("archive provenance mismatch")
            for family in codec.MODULES:
                key="blocks.0."+family+".weight"
                s=specs[key]; m,n=s["shape"]
                down=family=="mlp.down"
                sl=raw.get_slice(key)
                if s["codec"]!="q4-had" or sl.get_dtype()!="BF16" or sl.get_shape()!=s["shape"]:
                    raise ValueError("Q4/raw shape mismatch")
                p=ar.get_tensor(key).cuda()
                codec.validate(p,s)
                rec={"key":key,"shape":[m,n],"packed_bytes":p.nbytes,"decoded_bitwise":True,"workloads":[]}
                report["projections"].append(rec)
                print("[Q4 full shape]",key,flush=True)
                with torch.no_grad():
                    for i,j,w in fast.tiles(p,s,torch.bfloat16,down):
                        for k in range(i,j,128):
                            end=min(j,k+128)
                            ref=geo._decode_tile(p,s,k,end,w.dtype,codec._unpack)
                            if not torch.equal(w[k-i:end-i],ref):
                                rec["decoded_bitwise"]=False
                                save()
                                raise ValueError("decoded mismatch "+key)
                            del ref
                    del w
                save()
                # Time packed arms independently of native resident weight/graph.
                for t in a.tokens:
                    print("  packed tokens",t,flush=True)
                    torch.manual_seed(42)
                    with torch.no_grad():
                        x=torch.randn(t,n,device="cuda",dtype=torch.bfloat16)
                        dy=torch.randn(t,m,device="cuda",dtype=torch.bfloat16)
                        rows,batched=(1024,False) if down else (512,True)
                        ff={"legacy":lambda:geo.forward(x,p,s,codec._unpack,codec.factors),
                            "grouped":lambda:grouped.forward(x,p,s,rows,batched),
                            "fast":lambda:fast.forward(x,p,s,down)}
                        bb={"legacy":lambda:geo.backward(dy,p,s,codec._unpack,codec.factors),
                            "grouped":lambda:grouped.backward(dy,p,s,rows,batched),
                            "fast":lambda:fast.backward(dy,p,s,down,False),
                            "workspace_fp32_partial":lambda:fast.backward(dy,p,s,down,True)}
                        fr=interleaved(ff,a.warmup,a.repeat)
                        br=interleaved(bb,a.warmup,a.repeat)
                        # The checkpoint proxy is a sum of independently measured
                        # medians, not a measured full training iteration.
                        y,dx=ff["legacy"](),bb["legacy"]()
                        yf64,dx64=same_archive_reference(x,dy,p,s,h64("cuda"))
                        for funcs,timing,ref,high in ((ff,fr,y,yf64),(bb,br,dx,dx64)):
                            for name,r in timing.items():
                                if r["status"]=="finished":
                                    z=funcs[name]()
                                    r.update(legacy_error=error(z,ref),fp64_sample_error=high_error(z[:8],high))
                                    if not r["legacy_error"]["finite"]: r["status"]="nonfinite"
                                    del z
                        row={"tokens":t,"forward":fr,"backward":br,"checkpoint_proxy_ms":{}}
                        for name in bb:
                            f=fr["fast" if name=="workspace_fp32_partial" else name]; b=br[name]
                            if f["status"]==b["status"]=="finished":
                                row["checkpoint_proxy_ms"][name]=2*f["median_ms"]+b["median_ms"]
                        rec["workloads"].append(row)
                        del x,dy,y,dx,yf64,dx64,ff,bb,funcs,ref,high
                    save()
                    clean()
                del p
                clean()
                w=raw.get_tensor(key)
                layer=codec.stock_layer(w,int8_train).cuda()
                del w
                for row in rec["workloads"]:
                    t=row["tokens"]
                    print("  INT8 tokens",t,flush=True)
                    torch.manual_seed(42)
                    x=torch.randn(t,n,device="cuda",dtype=torch.bfloat16)
                    dy=torch.randn(t,m,device="cuda",dtype=torch.bfloat16)
                    z=x.detach().requires_grad_(True)
                    with torch.enable_grad(): sy=layer(z)
                    with torch.no_grad():
                        sf=interleaved({"stock":lambda:layer(x)},a.warmup,a.repeat)["stock"]
                    sb=interleaved({"stock":lambda:torch.autograd.grad(sy,z,dy,retain_graph=True)[0]},a.warmup,a.repeat)["stock"]
                    row["stock"]={"forward":sf,"backward":sb,
                                  "memory_scope":"prebuilt native backward graph retained during timing; separate from packed"}
                    if sf["status"]==sb["status"]=="finished":
                        row["checkpoint_proxy_ms"]["stock"]=2*sf["median_ms"]+sb["median_ms"]
                    del sy,z,x,dy
                    save()
                    clean()
                del layer
                clean()
        report["status"]="completed"
        # Optional FP32 arm can be unsupported; preserve all other measurements.
        report["incomplete_phases"]=[{"key":r["key"],"tokens":w["tokens"],"phase":ph,"arm":name,"status":v["status"]}
            for r in report["projections"] for w in r["workloads"]
            for ph in ("forward","backward") for name,v in w[ph].items() if v["status"]!="finished"]
        report["incomplete_phases"] += [{"key":r["key"],"tokens":w["tokens"],"phase":ph,"arm":"stock","status":v["status"]}
            for r in report["projections"] for w in r["workloads"] for ph,v in w["stock"].items()
            if ph in ("forward","backward") and v["status"]!="finished"]
    except Exception as e:
        report.update(status="error",error=str(e))
        raise
    finally:
        save()
    return int(bool(report["incomplete_phases"]))

if __name__=="__main__":
    sys.exit(main())
