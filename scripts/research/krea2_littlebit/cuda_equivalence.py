"""CUDA numerical preflight: actual 28-block Krea2, reduced random widths.
Not a compression-quality or production-size memory experiment.
"""
import argparse
import gc
import math
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from fit_queue import atomic_json
from native_codec import encode,install,ELIGIBLE


def norm_error(a,b):
    if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("invalid comparison tensors")
    a,b=a.double(),b.double()
    diff=float((a-b).norm()); ref=float(b.norm())
    return {"relative_l2":diff/max(ref,1e-12),"absolute_l2":diff,"reference_l2":ref,
            "bitwise":torch.equal(a,b)}


def run(swaps, codec_name="q6-had", grouped=False, width=256, fast=None, replay_capture=None, binary_rank=0):
    from fizgig.families.registry import get
    from fizgig.families.lora import FamilyLoRA,TRAINABLE
    from fizgig.krea2.model import SingleMMDiTConfig,SingleStreamDiT
    from fizgig.krea2.sampling import prepare
    from fizgig.training.optimizers import create_optimizer
    dev=torch.device("cuda:0")
    torch.manual_seed(812)
    config=SingleMMDiTConfig(features=width,tdim=64,txtdim=128,heads=4,kvheads=2,
                    multiplier=2,layers=28,patch=2,channels=16,txtlayers=2,txtheads=2,txtkvheads=2)
    model=SingleStreamDiT(config,attn_mode="torch",split_attn=False).bfloat16().requires_grad_(False)
    driver=get("krea2").load_driver()
    driver.set_options({})
    layers={k+".weight":m for k,m in model.named_modules() if k+".weight" in ELIGIBLE}
    if set(layers)!=ELIGIBLE: raise RuntimeError("incomplete reduced quant inventory")
    # Independent, distinct weights per block. All use the actual packed codec.
    payload_hashes=[]
    from research_trace import fingerprint
    for k,m in layers.items():
        p,s=encode(m.weight.detach(),codec_name,rank=binary_rank,group=64)
        if fast is not None:
            from q4_fast import install_fast
            install_fast(m,p,s,k,fp32_partial=fast=="fp32-partial")
        elif grouped:
            from grouped_q6 import install_grouped
            install_grouped(m,p,s,k)
        else:
            install(m,p,s)
        if k.endswith(".attn.wk.weight"): payload_hashes.append(fingerprint(p))
    if len(set(payload_hashes))!=28: raise RuntimeError("test requires distinct block weights")
    del layers,m,p
    model._int8_quantized=True
    if swaps:
        driver.enable_block_swap(model,swaps,dev,True,send_only=False)
    else:
        model.to(dev)
    model.enable_gradient_checkpointing()
    net=FamilyLoRA(model,driver,device=dev)
    torch.manual_seed(394)
    net.add_trainable(4,4)
    if set(net.wrapped)!=set(driver.lora_target_names(None)): raise RuntimeError("missing targets")
    optimizer,_=create_optimizer("muon",net.parameters(),.00025)
    model.train()
    records=[]; handles=[]; observed={}
    # Observe one projection in every main block; record output and exact input cotangent.
    def fwd(k):
        def hook(m,args,y):
            if torch.is_grad_enabled() and k+".y" not in observed:
                observed[k+".y"]=y.detach().cpu().clone()
        return hook
    def bwd(k):
        def hook(m,gi,go):
            if gi[0] is None: raise RuntimeError("missing layer input gradient")
            observed[k+".dx"]=gi[0].detach().cpu().clone()
        return hook
    for i in range(28):
        k=f"blocks.{i}.attn.wk"
        handles.extend([net.wrapped[k].register_forward_hook(fwd(k)),
                        net.wrapped[k].register_full_backward_hook(bwd(k))])
    gen=torch.Generator().manual_seed(381)
    original_backward=None
    if replay_capture is not None:
        from fizgig.families.lora import _LoraLowp
        a,b=net.wrapped["tproj.1"].adapters[TRAINABLE]
        target_ptr=b.weight.data_ptr()
        replay_capture.update(A=a.weight.detach().cpu().clone(),B=b.weight.detach().cpu().clone(),
                              optimizer=type(optimizer).__name__)
        group=next(g for g in optimizer.param_groups if any(p is b.weight for p in g["params"]))
        replay_capture["group"]={k:v for k,v in group.items() if k!="params" and isinstance(v,(str,int,float,bool,tuple,type(None)))}
        if optimizer.state.get(b.weight):
            raise RuntimeError("replay requires fresh optimizer state")
        original_backward=_LoraLowp.backward
        def capture_backward(ctx,g):
            # Non-reentrant checkpoint permits only one unpack of saved tensors.
            # Reproduce the native _LoraLowp.backward arithmetic verbatim here,
            # rather than calling it after inspecting the same context.
            x, xd, wd, wu = ctx.saved_tensors
            g = g.to(x.dtype) * ctx.scale
            if wu.data_ptr()==target_ptr and "cotangent" not in replay_capture:
                replay_capture.update(x=x.detach().cpu().clone(),h=xd.detach().cpu().clone(),
                                      cotangent=g.detach().cpu().clone(),
                                      scale=float(ctx.scale))
            gxd = g @ wu.to(x.dtype)
            g2, xd2, gxd2, x2 = (a.reshape(-1, a.shape[-1]) for a in (g, xd, gxd, x))
            return (gxd @ wd.to(x.dtype), (gxd2.t() @ x2).to(wd.dtype), (g2.t() @ xd2).to(wu.dtype), None)
        _LoraLowp.backward=staticmethod(capture_backward)
    try:
        for step in range(2):
            observed.clear()
            optimizer.zero_grad(set_to_none=True)
            lat=torch.randn(1,16,4,4,generator=gen).to(dev,torch.bfloat16)
            context=torch.randn(1,7,2,128,generator=gen).to(dev,torch.bfloat16)
            mask=torch.tensor([[1,1,1,1,1,0,0]],device=dev,dtype=torch.bool)
            img,pos,full_mask=prepare(lat,7,2,mask)
            img=img.detach().requires_grad_(True)
            t=torch.tensor([.25+.4*step],device=dev,dtype=torch.bfloat16)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                y=model(img,context,t,pos,full_mask)
            target=torch.randn(y.shape,generator=gen).to(dev)
            loss=F.mse_loss(y.float(),target)
            loss.backward()
            if len(observed)!=56: raise RuntimeError("incomplete observed projection pairs")
            result={"output":y.detach().cpu(),"image_input_grad":img.grad.detach().cpu(),**observed}
            for k,w in net.wrapped.items():
                for j,p in enumerate(w.adapters[TRAINABLE].parameters()):
                    if p.grad is None: raise RuntimeError(f"missing factor gradient {k}/{j}")
                    result[f"{k}.grad.{j}"]=p.grad.detach().cpu().clone()
            if replay_capture is not None and step==0:
                if "cotangent" not in replay_capture:
                    raise RuntimeError("tproj.1 did not use the lowp backward path")
                replay_capture.update(grad_A=result["tproj.1.grad.0"],grad_B=result["tproj.1.grad.1"])
            optimizer.step()
            torch.cuda.synchronize()
            if replay_capture is not None and step==0:
                a,b=net.wrapped["tproj.1"].adapters[TRAINABLE]
                replay_capture.update(A_after=a.weight.detach().cpu().clone(),B_after=b.weight.detach().cpu().clone())
            # Effective rank-4 matrices are small in this reduced model. Compare BA directly.
            for k,w in net.wrapped.items():
                a,b=w.adapters[TRAINABLE]
                result[k+".BA"]=(b.weight.detach().float()@a.weight.detach().float()).cpu()
            records.append(result)
    finally:
        if original_backward is not None:
            _LoraLowp.backward=staticmethod(original_backward)
        for h in handles: h.remove()
        if swaps:
            model.offloader.set_forward_only(True)
            model.offloader.remove_hooks()
            pool=getattr(model.offloader,"thread_pool",None)
            if pool: pool.shutdown(wait=True)
        torch.cuda.synchronize()
    return records


def compare_runs(a,b):
    if len(a)!=len(b): raise ValueError("step mismatch")
    out=[]
    for x,y in zip(a,b):
        if set(x)!=set(y): raise ValueError("tensor coverage mismatch")
        out.append({k:norm_error(x[k],y[k]) for k in sorted(x)})
    return out


def decide(repeat,swapped):
    # Numerical correctness guard, NOT a learning-retention threshold.
    failures=[]
    for i,(r,s) in enumerate(zip(repeat,swapped),1):
        for k,v in s.items():
            tolerance=max(1e-5,3*r[k]["relative_l2"])
            if v["relative_l2"]>tolerance and v["absolute_l2"]>1e-7:
                failures.append({"step":i,"tensor":k,"error":v,"resident_repeat":r[k],"tolerance":tolerance})
    return failures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--codec",choices=("q6-had","q4-had","qh2","qh3","qh-mix25"),default="q6-had")
    p.add_argument("--grouped-q4",action="store_true",help="Compare legacy and measured Q4 grouping at width512, then test new repeat/swap parity")
    p.add_argument("--fast-q4",action="store_true",help="Compare combined fast Q4 candidates with legacy and grouped; repeat and swap each candidate")
    a=p.parse_args()
    if a.fast_q4 and (a.codec!="q4-had" or a.grouped_q4):
        p.error("--fast-q4 requires Q4 and excludes --grouped-q4")
    if a.fast_q4 and a.out.exists():
        p.error("choose a fresh output path")
    if a.grouped_q4 and a.codec!="q4-had":
        p.error("--grouped-q4 requires --codec q4-had")
    sys.path.insert(0,str(a.repo/"src"))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report={"status":"running","scope":"reduced random Krea2; rank4; two Muon updates; "+a.codec,
            "codec":a.codec,
            "resident_swaps":0,"swapped_swaps":22}
    try:
        if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
        report["device"]=torch.cuda.get_device_name(0)
        report["torch"]=torch.__version__
        if a.fast_q4:
            # Match the precision flags of the isolated workspace experiment.
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
            width=512
            report.update(width=width,fast_q4=True,tf32=False,
                          bf16_reduced_precision_reduction=False,
                          policy={"mlp.down":{"decode":256,"gemm":1024},
                                  "other":{"decode":512,"gemm":512},
                                  "rotation":{"forward":"bf16","backward":"fp32"}},
                          candidates={},
                          scope_note="same archive, reduced synthetic model; not learning retention")
            def trial(label,swaps=0,grouped=False,fast=None):
                print(f"[Q4 fast gate] {label}: swaps={swaps}",flush=True)
                result=run(swaps,a.codec,grouped,width,fast)
                gc.collect()
                torch.cuda.empty_cache()
                return result
            legacy=trial("legacy")
            old=trial("grouped",grouped=True)
            report["grouped_vs_legacy"]=compare_runs(old,legacy)
            atomic_json(a.out,report)
            failures=[]
            for name in ("bf16-partial","fp32-partial"):
                base=trial(name,fast=name)
                rec={"vs_legacy":compare_runs(base,legacy),
                     "vs_grouped":compare_runs(base,old)}
                report["candidates"][name]=rec
                again=trial(name+" repeat",fast=name)
                rec["resident_repeat"]=compare_runs(again,base)
                del again
                exchanged=trial(name+" swapped",22,fast=name)
                rec["swapped"]=compare_runs(exchanged,base)
                del exchanged,base
                rec["failures"]=decide(rec["resident_repeat"],rec["swapped"])
                rec["status"]="failed" if rec["failures"] else "passed"
                failures.extend({"candidate":name,**e} for e in rec["failures"])
                atomic_json(a.out,report)
            report.update(status="failed" if failures else "passed",failures=failures)
            return 1 if failures else 0
        width=512 if a.grouped_q4 else 256
        report["width"]=width
        report["grouped_q4"]=a.grouped_q4
        if a.grouped_q4:
            report["policy"]={"mlp.down":[1024,False],"other":[512,True]}
            legacy=run(0,a.codec,False,width); gc.collect(); torch.cuda.empty_cache()
        base=run(0,a.codec,a.grouped_q4,width); gc.collect(); torch.cuda.empty_cache()
        if a.grouped_q4:
            report["grouped_vs_legacy"]=compare_runs(base,legacy)
            report["grouped_vs_legacy_scope"]="finite numerical differences; no learning-retention threshold"
            del legacy
        again=run(0,a.codec,a.grouped_q4,width); gc.collect(); torch.cuda.empty_cache()
        exchanged=run(22,a.codec,a.grouped_q4,width); gc.collect(); torch.cuda.empty_cache()
        repeat=compare_runs(again,base); swap=compare_runs(exchanged,base)
        failures=decide(repeat,swap)
        report.update(resident_repeat=repeat,swapped=swap,failures=failures,
                      status="failed" if failures else "passed")
        return 1 if failures else 0
    except Exception as exc:
        report.update(status="error",error=str(exc))
        raise
    finally:
        atomic_json(a.out,report)


if __name__=="__main__":
    sys.exit(main())
