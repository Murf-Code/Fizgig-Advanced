"""Research-only paired forward/input-gradient tile qualification.
Run from Forge root with compare_int4_cuda.py and packed_bf16.py.
No model writes, production hooks, installations or automatic promotion.
"""
import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import traceback
import torch
from safetensors import safe_open
from compare_int4_cuda import (DEFAULT_CASES, FULL_ROWS, errors, measure, persist,
                              find_extension, load_extension, trace_kernels)


def load_backend(path):
    spec = importlib.util.spec_from_file_location("packed_bf16", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def synthetic(n,k,device):
    codes = torch.randint(0,16,(n,k),dtype=torch.uint8,device=device)
    scales = (torch.rand(n,k//64,device=device)*.25).bfloat16()
    return torch.cat(((codes[:,::2] | (codes[:,1::2]<<4)).flatten(),
                      scales.view(torch.uint8).flatten()))


def self_test(b, ext, cuda=False):
    device = "cuda" if cuda else "cpu"
    torch.manual_seed(43)
    for n,k,m in [(17,64,1),(65,128,9),(129,192,33),(32,256,64)]:
        p = synthetic(n,k,device)
        before = p.clone()
        q,s = b.parts(p,(n,k))
        cq,cs = b.complemented_view(p,(n,k))
        def unpack(v):
            return torch.stack((v&15,v>>4),dim=-1).reshape(n,k//64,64)
        ref = ext.decode(p,(n,k))
        complement = ((unpack(cq).float()-8)*cs.float()[:,:,None]).bfloat16().reshape(n,k)
        assert torch.equal(ref,complement)
        for back in (False, True):
            x = torch.randn(m,n if back else k,device=device,dtype=torch.bfloat16)
            want = x @ ref if back else torch.nn.functional.linear(x,ref)
            budget = 2*n*64 if back else 2*k*3
            got = b.slabs(x,p,(n,k),backward=back,slab_bytes=budget)
            e = errors(got,want)
            assert e["finite"] and e["relative_l2"] <= .01, e
            if cuda:
                for tile in b.BACKWARD_TILES if back else b.FORWARD_TILES:
                    got = b.fused(x,p,(n,k),backward=back,tile=tile)
                    e = errors(got,want)
                    assert e["finite"] and e["relative_l2"] <= .01, (tile,e)
            assert torch.equal(p,before)
    # Same LoRA residual, original coordinates, independently selected modes.
    n,k,m,rank=65,128,9,4
    p=synthetic(n,k,device)
    h=ext.hadamard(torch.device(device))
    base=[torch.randn(m,k,device=device,dtype=torch.bfloat16),
          torch.randn(rank,k,device=device,dtype=torch.bfloat16),
          torch.randn(n,rank,device=device,dtype=torch.bfloat16)]
    dy=torch.randn(m,n,device=device,dtype=torch.bfloat16)
    def trajectory(fwd,back):
        with torch.inference_mode(False), torch.enable_grad():
            x,d,u=[v.clone().requires_grad_(True) for v in base]
            # Clone outside inference mode even if invoked by run().
            packed=p.clone()
            transform=h.clone()
            y=b.frozen_linear(x,packed,transform,(n,k),forward_mode=fwd,backward_mode=back,
                              slab_bytes=2*n*64)+torch.nn.functional.linear(torch.nn.functional.linear(x,d),u)
            return (y.detach(), *torch.autograd.grad(y,(x,d,u),dy.clone()))
    ref=trajectory("dense","dense")
    for modes in [("slabs","slabs"),("dense","slabs")]+([("fused","fused"),("dense","fused")] if cuda else []):
        got=trajectory(*modes)
        for a,z in zip(got,ref):
            e=errors(a,z)
            assert e["finite"] and e["relative_l2"]<=.01,(modes,e)
    if cuda:
        ring_smoke(b)
    print("Synthetic codec, complement, slab, tail-shape and frozen/LoRA gradient checks passed; CUDA:",cuda)


@torch.no_grad()
def ring_smoke(b):
    """Two-slot transfer/compute event smoke test, not Fizgig offloader parity.

    Forward and input-gradient consume a slot before its release event.
    Delayed autograd over overwritten slots is deliberately NOT tested here.
    """
    n,k,m=129,192,33
    shape=(n,k)
    masters=[synthetic(n,k,"cpu").pin_memory() for _ in range(6)]
    x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
    dy=torch.randn(m,n,device="cuda",dtype=torch.bfloat16)
    slots=[torch.empty_like(masters[0],device="cuda") for _ in range(2)]
    copy=torch.cuda.Stream()
    compute=torch.cuda.current_stream()
    ready=[torch.cuda.Event() for _ in slots]
    released=[torch.cuda.Event() for _ in slots]
    results=[]
    for i,master in enumerate(masters):
        slot=i%2
        with torch.cuda.stream(copy):
            if i>=2:
                copy.wait_event(released[slot])
            slots[slot].copy_(master,non_blocking=True)
            ready[slot].record(copy)
        compute.wait_event(ready[slot])
        y=b.fused(x,slots[slot],shape)
        dx=b.fused(dy,slots[slot],shape,backward=True)
        results.append((y,dx))
        released[slot].record(compute)
    torch.cuda.synchronize()
    for master,(y,dx) in zip(masters,results):
        p=master.to("cuda")
        for actual,ref in ((y,b.dense_reference(x,p,shape)),
                           (dx,b.dense_reference(dy,p,shape,backward=True))):
            e=errors(actual,ref)
            assert e["finite"] and e["relative_l2"]<=.01,e
    print("Synthetic two-slot asynchronous H2D forward/input-GEMM smoke passed")


@torch.inference_mode()
def run(args,b,ext):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.output.exists() or args.output.suffix.lower() != ".json":
        raise ValueError("Choose a new JSON report")
    if args.checkpoint.resolve() == args.output.resolve():
        raise ValueError("Checkpoint is read-only")
    torch.manual_seed(43)
    self_test(b,ext,cuda=False)
    report={"status":"running","gpu":torch.cuda.get_device_name(),
            "sm":list(torch.cuda.get_device_capability()),"torch":torch.__version__,
            "triton":getattr(b.triton,"__version__",None),
            "checkpoint":str(args.checkpoint.resolve()),
            "checkpoint_bytes":args.checkpoint.stat().st_size,
            "warmup":args.warmup,"repeats":args.repeats,
            "note":"Synthetic BF16 inputs, actual packed weights; no production qualification. Input gradient includes existing FP32 inverse H64 after BF16 GEMM.",
            "cases":[]}
    persist(report,args.output)
    try:
        with safe_open(str(args.checkpoint),framework="pt",device="cpu") as f:
            md=f.metadata() or {}
            if md.get("protocol") != b.PROTOCOL:
                raise ValueError("Wrong packed codec")
            manifest=json.loads(md["fizgig-independent-compact-v2"])
            for key,screen in DEFAULT_CASES.items():
                if key not in manifest: continue
                sp=manifest[key]
                if sp.get("codec")!=b.PROTOCOL or sp.get("group")!=64:
                    raise ValueError("Invalid manifest entry")
                shape=tuple(sp["shape"])
                n,k=shape
                p=f.get_tensor(key).to("cuda")
                ext.validate_payload(p,shape)
                for m in FULL_ROWS if args.full else screen:
                    free,_=torch.cuda.mem_get_info()
                    if 14*n*k+16*m*(n+k)+512*2**20 > free:
                        report["cases"].append({"key":key,"rows":m,"status":"skipped_memory_headroom"})
                        persist(report,args.output)
                        continue
                    for back in (False,True):
                        x=torch.randn(m,n if back else k,device="cuda",dtype=torch.bfloat16)
                        a=x if back else ext.rotate(x).contiguous()
                        # Existing trainer's inverse H64: FP32 rotation then BF16.
                        def inverse(y):
                            return (y.float().reshape(-1,64) @ ext.hadamard(y.device).float()).reshape(y.shape).bfloat16()
                        def complete(fn):
                            return inverse(fn(a)) if back else fn(ext.rotate(x).contiguous())
                        ref=b.dense_reference(a,p,shape,backward=back)
                        ref_full=inverse(ref) if back else ref
                        case={"key":key,"shape":list(shape),"rows":m,"direction":"input_gradient" if back else "forward",
                              "routes":{},"rotation":measure(lambda:inverse(ref) if back else ext.rotate(x),args.warmup,args.repeats)}
                        funcs={"torch_dense":lambda z:b.dense_reference(z,p,shape,backward=back)}
                        if ext.triton is not None:
                            def triton_dense(z):
                                w=ext.decode_runtime(p,shape)
                                return z@w if back else torch.nn.functional.linear(z,w)
                            funcs["triton_dense"]=triton_dense
                        else:
                            case["routes"]["triton_dense"]={"status":"unavailable"}
                        for mib in (32,128):
                            funcs[f"slab_{mib}MiB"]=lambda z,mib=mib:b.slabs(z,p,shape,backward=back,slab_bytes=mib*2**20)
                        if b.triton is None:
                            case["routes"]["fused"]={"status":"unavailable"}
                        else:
                            for tile in b.BACKWARD_TILES if back else b.FORWARD_TILES:
                                name=f"fused_{tile.m}x{tile.n}x{tile.k}_w{tile.warps}_s{tile.stages}"
                                funcs[name]=lambda z,tile=tile:b.fused(z,p,shape,backward=back,tile=tile)
                        for name,fn in funcs.items():
                            row={}
                            case["routes"][name]=row
                            try:
                                y=fn(a)
                                row["raw_parity"]=errors(y,ref)
                                del y
                                y=complete(fn)
                                row["complete_parity"]=errors(y,ref_full)
                                del y
                                row["raw"]=measure(lambda:fn(a),args.warmup,args.repeats)
                                row["complete"]=measure(lambda:complete(fn),args.warmup,args.repeats)
                                row["status"]="measured"
                                # Provisional screening threshold only; not a production gate.
                                row["screen_pass"]=all(e.get("finite") and e.get("relative_l2",1.)<=.01 for e in (row["raw_parity"],row["complete_parity"]))
                            except Exception as e:
                                row.update(status="error",error=repr(e))
                                traceback.print_exc()
                                torch.cuda.empty_cache()
                            print(key,m,case["direction"],name,row.get("status"),row.get("complete",{}).get("median_ms"),flush=True)
                        candidates=[(name,r["complete"]["median_ms"]) for name,r in case["routes"].items() if r.get("screen_pass")]
                        case["screen_fastest"]=min(candidates,key=lambda pair:pair[1])[0] if candidates else None
                        report["cases"].append(case)
                        persist(report,args.output)
                        del x,a,ref,ref_full,funcs
                        torch.cuda.empty_cache()
                del p
                torch.cuda.empty_cache()
        report["status"]="finished"
    except BaseException as e:
        report.update(status="interrupted_or_failed",error=repr(e))
        raise
    finally:
        persist(report,args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,default=Path("packed_bf16.py"))
    p.add_argument("--extension",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path,default=Path("packed-bf16-qualification.json"))
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--full",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--cuda-self-test",action="store_true")
    a=p.parse_args()
    if a.warmup<1 or a.repeats<3: p.error("At least one warmup and three repeats")
    b=load_backend(a.backend.resolve(strict=True))
    ext=load_extension((a.extension or find_extension()).resolve(strict=True))
    if a.self_test or a.cuda_self_test: self_test(b,ext,cuda=a.cuda_self_test)
    elif a.checkpoint: run(a,b,ext)
    else: p.error("Supply --checkpoint or --self-test")


if __name__=="__main__":
    main()
