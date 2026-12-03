"""CUDA same-input parity gate using actual locked Q4 projection payloads."""
import argparse
from pathlib import Path
import sys
import torch
from safetensors import safe_open
import native_codec as codec
import speed_runtime as rt
from phase11_portable_lora import ROOT,REFINED_SHA,sha,write

def run(archive,out):
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.families.lora import LoRALinear
    if sha(archive)!=REFINED_SHA: raise ValueError("refined archive changed")
    free,total=torch.cuda.mem_get_info()
    budget=min(5*2**30,free-1024*2**20)
    if budget<2*2**30: raise RuntimeError("insufficient parity headroom")
    torch.cuda.set_per_process_memory_fraction(budget/total)
    torch.manual_seed(321)
    result={"status":"running","archive_sha256":REFINED_SHA,"cases":[]}
    try:
        with safe_open(str(archive),framework="pt",device="cpu") as f:
            specs=codec.manifest(f)
            for names in (("attn.wq","attn.wk","attn.wv","attn.gate"),("mlp.gate","mlp.up")):
                layers=[]
                for name in names:
                    k="blocks.0."+name+".weight"
                    s=specs[k]; m,n=s["shape"]
                    base=torch.nn.Linear(n,m,bias=False,device="meta")
                    rt.install(base,f.get_tensor(k).cuda(),s,"reuse")
                    layer=LoRALinear(base)
                    layer.adapters["test"]=torch.nn.Sequential(torch.nn.Linear(n,32,bias=False,device="cuda"),torch.nn.Linear(32,m,bias=False,device="cuda"))
                    layer.scales["test"]=1.
                    layers.append(layer)
                for dtype in (torch.bfloat16,torch.float32):
                    x0=torch.randn(1,32,n,device="cuda",dtype=dtype)
                    dy=[torch.randn(1,32,l.base.out_features,device="cuda",dtype=torch.bfloat16) for l in layers]
                    def evaluate(mode):
                        rt.configure_observers(count=True)
                        x=x0.clone().requires_grad_()
                        for l in layers:
                            l.zero_grad(set_to_none=True); l.base._speed_config=(mode,"triton")
                        with torch.no_grad(),rt.rotation_scope(),torch.autocast("cuda",dtype=torch.bfloat16):
                            no_grad=[l(x) for l in layers]
                        with rt.replay_scope(256):
                            with rt.rotation_scope(),torch.autocast("cuda",dtype=torch.bfloat16):
                                ys=[l(x) for l in layers]
                            torch.autograd.backward(ys,dy)
                        torch.cuda.synchronize()
                        return [v.detach().cpu() for v in no_grad+ys+[x.grad]+[p.grad for l in layers for p in l.adapters.parameters()]],rt.observer_snapshot()
                    a,sa=evaluate("reuse"); b,sb=evaluate("reuse_rotation")
                    equal=all(torch.equal(u,v) for u,v in zip(a,b))
                    expected=2*(len(names)-1) if dtype==torch.bfloat16 else 0
                    counts_ok=sb.get("rotation_hits",0)==expected and sa["decode_calls"]==sb["decode_calls"]
                    result["cases"].append({"projections":names,"dtype":str(dtype),"equal":equal,"counts_ok":counts_ok,"control":sa,"shared":sb})
                    write(out,result)
                    if not equal or not counts_ok: raise ValueError("CUDA same-input parity failed")
                del layers,layer,base,evaluate
                torch.cuda.empty_cache()
        result["status"]="passed"
    except BaseException as e:
        result.update(status="error",error=str(e)); raise
    finally:
        rt.configure_observers(); write(out,result)
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); sys.exit(run(a.archive,a.out))
