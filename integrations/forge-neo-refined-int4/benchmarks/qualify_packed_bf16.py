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
import time
import random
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


def independent_decode(p,shape):
    n,k=shape
    cut=n*k//2
    # Independent column-index arithmetic; no backend decoder or stack/join.
    j=torch.arange(k,device=p.device)
    q=p[:cut].reshape(n,k//2)[:,j//2].int()
    code=((q >> (4*(j%2)))&15)-7
    scale=p[cut:].view(torch.bfloat16).reshape(n,k//64)[:,j//64]
    return (code.float()*scale.float()).bfloat16()


def learning_test(b,ext,device,cuda):
    # Independent dense autograd and output-dependent two-layer loss.
    # Float32 optimizer parameters with BF16 forward casts, not fixed dy.
    n,k,m,rank=64,128,9,4
    shapes=[(n,k),(k,n)]
    packs=[synthetic(*shape,device) for shape in shapes]
    weights=[independent_decode(p,shape).float() for p,shape in zip(packs,shapes)]
    h=ext.hadamard(torch.device(device))
    hf=h.float()
    x0=torch.randn(m,k,device=device,dtype=torch.bfloat16)
    target=torch.randn(m,k,device=device)
    for zero in (True,False):
        initial=[]
        for o,i in shapes:
            initial.extend([torch.randn(rank,i,device=device)*.03,
                            torch.zeros(o,rank,device=device) if zero else torch.randn(o,rank,device=device)*.03])
        def trajectory(mode):
            with torch.inference_mode(False), torch.enable_grad():
                factors=[v.clone().requires_grad_(True) for v in initial]
                opt=torch.optim.SGD(factors,lr=.001)
                snapshots=[]
                for _ in range(3):
                    opt.zero_grad()
                    x=x0.clone().requires_grad_(True)
                    y=x
                    for idx,shape in enumerate(shapes):
                        if mode=="reference":
                            rotated=(y.float().reshape(-1,64) @ hf.clone()).reshape(y.shape).bfloat16()
                            base=(rotated.float() @ weights[idx].clone().T).bfloat16()
                        else:
                            base=b.frozen_linear(y.contiguous(),packs[idx].clone(),h.clone(),shape,
                                                 forward_mode=mode,backward_mode=mode,slab_bytes=2*shape[0]*64)
                        d,u=factors[2*idx:2*idx+2]
                        y=base+torch.nn.functional.linear(torch.nn.functional.linear(y,d.bfloat16()),u.bfloat16())
                        if idx==0:
                            y=torch.tanh(y.float()).bfloat16()
                    loss=(y.float()-target.clone()).square().mean()
                    loss.backward()
                    snap=[y.detach().clone(),loss.detach().reshape(1),x.grad.detach().clone()]
                    snap.extend(v.grad.detach().clone() for v in factors)
                    opt.step()
                    snap.extend(v.detach().clone() for v in factors)
                    snapshots.extend(snap)
                return snapshots
        reference=trajectory("reference")
        for mode in ["dense","slabs"]+(["fused","paired"] if cuda else []):
            for i,(a,z) in enumerate(zip(trajectory(mode),reference)):
                e=errors(a,z)
                # BF16 autograd reduction orders differ from explicit FP32;
                # broad training smoke limit, strict raw checks are separate.
                assert e["finite"] and e["relative_l2"]<=.02,(mode,zero,i,e)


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
        ref = independent_decode(p,(n,k))
        assert torch.equal(ref,ext.decode(p,(n,k)))
        assert torch.equal(ref,b.decode_rect(q,s,0,n,0,k))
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
                oracle=(x.float() @ (ref.float() if back else ref.float().T)).bfloat16()
                for paired,tiles in [(False,b.BACKWARD_TILES if back else b.FORWARD_TILES),
                                      (True,b.PAIRED_BACKWARD_TILES if back else b.PAIRED_FORWARD_TILES)]:
                    for tile in tiles:
                        for group in ([0,4] if paired and tile==tiles[0] else [0]):
                            got=b.fused(x,p,(n,k),backward=back,tile=tile,paired=paired,group=group)
                            e=errors(got,oracle)
                            assert e["finite"] and e["relative_l2"]<=.003,(paired,tile,group,e)
                got=b.slabs(x,p,(n,k),backward=back,slab_bytes=budget,decoder="triton")
                assert errors(got,oracle)["relative_l2"]<=.003
                # Actual nonzero aligned storage offset; structured group edges.
                codes=torch.arange(k,device=device,dtype=torch.int32).remainder(2)*15
                codes=codes.to(torch.uint8).expand(n,k)
                scales=torch.tensor([0.,.1259765625,2.],device=device,dtype=torch.bfloat16)
                scales=scales[torch.arange(k//64,device=device)%3].expand(n,-1).contiguous()
                raw=torch.cat(((codes[:,::2]|(codes[:,1::2]<<4)).flatten(),scales.view(torch.uint8).flatten()))
                flat=torch.empty(raw.numel()+128,device=device,dtype=torch.uint8)
                off=flat[128:]
                off.copy_(raw)
                ix=torch.eye(n if back else k,device=device,dtype=torch.bfloat16)
                exact=independent_decode(off,(n,k))
                exact=exact if back else exact.T
                for paired in (False,True):
                    got=b.fused(ix,off,(n,k),backward=back,paired=paired)
                    assert torch.equal(got,exact),(paired,back,n,k)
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
    learning_test(b,ext,device,cuda)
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
    if b.triton is not None:
        # First CUDA correctness gate; strict matmul reference for small tests.
        old_tf32=torch.backends.cuda.matmul.allow_tf32
        old_red=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
            self_test(b,ext,cuda=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32=old_tf32
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_red
    h32=ext.hadamard(torch.device("cuda")).float()
    report={"status":"running","gpu":torch.cuda.get_device_name(),
            "sm":list(torch.cuda.get_device_capability()),"torch":torch.__version__,
            "triton":getattr(b.triton,"__version__",None),
            "checkpoint":str(args.checkpoint.resolve()),
            "checkpoint_bytes":args.checkpoint.stat().st_size,
            "warmup":args.warmup,"repeats":args.repeats,
            "mode":"full" if args.full else "minimal",
            "allow_tf32":torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction":torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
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
                if not args.full and key not in ("blocks.0.attn.wq.weight","blocks.0.mlp.up.weight","blocks.0.mlp.down.weight"): continue
                if key not in manifest: continue
                sp=manifest[key]
                if sp.get("codec")!=b.PROTOCOL or sp.get("group")!=64:
                    raise ValueError("Invalid manifest entry")
                shape=tuple(sp["shape"])
                n,k=shape
                p=f.get_tensor(key).to("cuda")
                ext.validate_payload(p,shape)
                for m in FULL_ROWS if args.full else (1024,4096):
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
                            return (y.float().reshape(-1,64) @ h32).reshape(y.shape).bfloat16()
                        def complete(fn):
                            return inverse(fn(a)) if back else fn(ext.rotate(x).contiguous())
                        # Reference decoded exactly once; strict BF16 GEMM, then
                        # release dense storage before measuring packed routes.
                        old_red=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                        try:
                            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
                            ref=b.dense_reference(a,p,shape,backward=back)
                        finally:
                            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_red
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
                        # Include predecoded cuBLAS independently, with storage
                        # lifetime and cost reported rather than hidden.
                        for mib in ((32,128) if args.full else (128,)):
                            dec="triton" if b.triton is not None else "torch"
                            funcs[f"slab_{dec}_{mib}MiB"]=lambda z,mib=mib,dec=dec:b.slabs(z,p,shape,backward=back,slab_bytes=mib*2**20,decoder=dec)
                        if b.triton is None:
                            case["routes"]["fused"]={"status":"unavailable"}
                        else:
                            tiles=b.BACKWARD_TILES if back else b.FORWARD_TILES
                            paired_tiles=b.PAIRED_BACKWARD_TILES if back else b.PAIRED_FORWARD_TILES
                            for paired,ts in [(False,tiles if args.full else tiles[:1]),(True,paired_tiles if args.full else paired_tiles[:2])]:
                                for tile in ts:
                                    for group in ([0,4] if paired and args.full else [0]):
                                        name=f"{'paired' if paired else 'fused'}_{tile.m}x{tile.n}x{tile.k}_w{tile.warps}_s{tile.stages}_g{group}"
                                        funcs[name]=lambda z,tile=tile,paired=paired,group=group:b.fused(z,p,shape,backward=back,tile=tile,paired=paired,group=group)
                        order=list(funcs)
                        random.Random(43+m+int(back)).shuffle(order)
                        for name in order:
                            fn=funcs[name]
                            row={}
                            case["routes"][name]=row
                            try:
                                torch.cuda.synchronize()
                                start=time.perf_counter()
                                y=fn(a)
                                torch.cuda.synchronize()
                                row["first_case_call_wall_ms"]=(time.perf_counter()-start)*1000
                                row["raw_parity"]=errors(y,ref)
                                del y
                                y=complete(fn)
                                row["complete_parity"]=errors(y,ref_full)
                                del y
                                row["raw"]=measure(lambda:fn(a),args.warmup,args.repeats)
                                row["complete"]=measure(lambda:complete(fn),args.warmup,args.repeats)
                                row["status"]="measured"
                                # Provisional screening threshold only; not a production gate.
                                raw,full=row["raw_parity"],row["complete_parity"]
                                row["screen_pass"]=raw.get("finite") and full.get("finite") and raw.get("relative_l2",1.)<=.003 and full.get("relative_l2",1.)<=(.005 if back else .003) and full.get("cosine",0.)>=.99999
                                if args.trace:
                                    row["trace"]=trace_kernels(lambda:fn(a))
                            except Exception as e:
                                row.update(status="error",error=repr(e))
                                traceback.print_exc()
                                torch.cuda.empty_cache()
                            print(key,m,case["direction"],name,row.get("status"),row.get("complete",{}).get("median_ms"),flush=True)
                        # Predecoded comparator: separately measure cache
                        # allocation, then cached GEMM. Never leave it live
                        # while measuring the noncached competitors.
                        row={"persistent_decoded_mib":2*n*k/2**20}
                        case["routes"]["predecoded_cublas"]=row
                        try:
                            decode=lambda:ext.decode_runtime(p,shape)
                            row["decode"]=measure(decode,args.warmup,args.repeats)
                            w=decode()
                            fn=lambda z:z@w if back else torch.nn.functional.linear(z,w)
                            y=fn(a)
                            row["raw_parity"]=errors(y,ref)
                            del y
                            row["raw"]=measure(lambda:fn(a),args.warmup,args.repeats)
                            row["complete"]=measure(lambda:complete(fn),args.warmup,args.repeats)
                            row["status"]="measured"
                            row["replay_cache_eligible_by_size"]=2*n*k<=256*2**20
                            if args.trace: row["trace"]=trace_kernels(lambda:fn(a))
                            del fn,w
                        except Exception as e:
                            row.update(status="error",error=repr(e))
                            if "w" in locals(): del w
                            if "fn" in locals(): del fn
                            torch.cuda.empty_cache()
                        candidates=[(name,r["complete"]["median_ms"]) for name,r in case["routes"].items() if r.get("screen_pass")]
                        case["screen_fastest"]=min(candidates,key=lambda pair:pair[1])[0] if candidates else None
                        report["cases"].append(case)
                        persist(report,args.output)
                        del x,a,ref,ref_full,funcs
                        if "fn" in locals(): del fn
                        torch.cuda.empty_cache()
                    # Projection-local replay pair. Same initial x and dy,
                    # forward+immediate backward, cached competitor actually
                    # retains decoded bytes across the pair. No block/ring claim.
                    if b.triton is not None:
                        x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
                        dy=torch.randn(m,n,device="cuda",dtype=torch.bfloat16)
                        def replay(fwd,back,cache=False):
                            xr=ext.rotate(x).contiguous()
                            w=ext.decode_runtime(p,shape) if cache else None
                            if fwd=="dense":
                                y=torch.nn.functional.linear(xr,w if cache else ext.decode_runtime(p,shape))
                            else:
                                y=b.fused(xr,p,shape,paired=True,tile=b.PAIRED_FORWARD_TILES[1])
                            if back=="dense":
                                dx=dy@(w if cache else ext.decode_runtime(p,shape))
                            else:
                                dx=b.fused(dy,p,shape,backward=True,paired=True,tile=b.PAIRED_BACKWARD_TILES[1])
                            return y,inverse(dx)
                        strategies={"uncached_dense":("dense","dense",False),
                                    "paired_both":("paired","paired",False),
                                    "dense_paired":("dense","paired",False),
                                    "paired_dense":("paired","dense",False)}
                        if 2*n*k<=256*2**20:
                            strategies["cached_dense"]=("dense","dense",True)
                        pair={"key":key,"shape":list(shape),"rows":m,"direction":"projection_replay_pair",
                              "note":"Isolated pair; actual 256 MiB block-wide greedy cache, LoRA and offloader not simulated.","routes":{}}
                        ry,rdx=replay("dense","dense")
                        for label,params in strategies.items():
                            row={}
                            pair["routes"][label]=row
                            try:
                                y,dx=replay(*params)
                                row["forward_parity"]=errors(y,ry)
                                row["gradient_parity"]=errors(dx,rdx)
                                del y,dx
                                row["pair"]=measure(lambda:replay(*params),args.warmup,args.repeats)
                                row["status"]="measured"
                            except Exception as e:
                                row.update(status="error",error=repr(e))
                                torch.cuda.empty_cache()
                            print(key,m,"projection_replay_pair",label,row.get("status"),row.get("pair",{}).get("median_ms"),flush=True)
                        report["cases"].append(pair)
                        persist(report,args.output)
                        del x,dy,ry,rdx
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
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--full",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--cuda-self-test",action="store_true")
    a=p.parse_args()
    if a.warmup<1 or a.repeats<3: p.error("At least one warmup and three repeats")
    b=load_backend(a.backend.resolve(strict=True))
    ext=load_extension((a.extension or find_extension()).resolve(strict=True))
    # Strict reference settings; benchmark separately records original settings.
    if a.cuda_self_test:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if a.self_test or a.cuda_self_test: self_test(b,ext,cuda=a.cuda_self_test)
    elif a.checkpoint: run(a,b,ext)
    else: p.error("Supply --checkpoint or --self-test")


if __name__=="__main__":
    main()
