"""Research-only final-block repeatability, adapted from Sol's resident-block helper.
No optimizer call. Keep the already-loaded block in its current ring slot,
fence outstanding transfers and temporarily suppress ONLY offloader hooks.
No copy of the entire block on GPU. Report numerical differences, not a pass threshold.
"""
import contextlib
import os
from collections import OrderedDict
from unittest.mock import patch
import torch
import torch.nn.functional as F


def compare(a,b):
    from fizgig.web.optimizer_match import input_hash
    if a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError("Repeat tensor layout changed")
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    row = {"exact":input_hash(a)==input_hash(b),"finite":finite,
           "shape":list(a.shape),"dtype":str(a.dtype)}
    if finite:
        x,y=a.double().reshape(-1),b.double().reshape(-1)
        delta=x-y
        nx,ny=float(x.norm()),float(y.norm())
        row.update(relative_l2=float(delta.norm())/max(nx,ny,1e-30),
                   max_abs=float(delta.abs().max()) if delta.numel() else 0.,
                   cosine=float(torch.dot(x,y)/(nx*ny)) if nx and ny else (1. if nx==ny else None))
    return row


@contextlib.contextmanager
def resident_hooks(block,offloader):
    hooks=block._backward_hooks
    allowed={h.id for h in getattr(offloader,"remove_handles",[])}
    if set(hooks)-allowed or block._backward_pre_hooks:
        raise RuntimeError("Block 27 has unexpected backward hooks; cannot isolate safely")
    block._backward_hooks=OrderedDict()
    try:
        yield
    finally:
        block._backward_hooks=hooks


@contextlib.contextmanager
def math_attention(enabled):
    if not enabled:
        yield
        return
    from torch.nn.attention import sdpa_kernel, SDPBackend
    old=os.environ.get("FIZGIG_SDPA_BACKEND")
    os.environ["FIZGIG_SDPA_BACKEND"]="default"
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        if old is None:
            os.environ.pop("FIZGIG_SDPA_BACKEND",None)
        else:
            os.environ["FIZGIG_SDPA_BACKEND"]=old


def repeat(block,x,tvec,freqs,attn_params,dy,dtype,*,math=False,profile=False):
    """Use actual backward(), with fresh leaves and cleared factor gradients."""
    params={n:p for n,p in block.named_parameters() if p.requires_grad}
    if not params:
        raise RuntimeError("Missing trainable factors")
    vals,dispatch,fallbacks,handles={},[],{},[]
    original=F.scaled_dot_product_attention
    def sdpa(q,k,v,*args,**kwargs):
        prefix="sdpa."+str(len(dispatch))
        dispatch.append({"q":list(q.shape),"k":list(k.shape),"v":list(v.shape),
                         "mask":kwargs.get("attn_mask") is not None})
        for name,t in (("dQ",q),("dK",k),("dV",v)):
            if t.requires_grad:
                key=prefix+"."+name
                t.register_hook(lambda g,key=key: vals.__setitem__(key,g.detach().cpu()))
        return original(q,k,v,*args,**kwargs)
    def base_hook(name):
        def hook(_m,_a,out):
            fallbacks[name]=getattr(out.grad_fn,"_fell_back",None)
        return hook
    for name,m in block.named_modules():
        if getattr(m,"_is_int8",False):
            handles.append(m.register_forward_hook(base_hook(name)))
    try:
        for p in params.values():
            p.grad=None
        leaf=x.detach().clone(memory_format=torch.preserve_format).requires_grad_(True)
        prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else contextlib.nullcontext()
        with torch.enable_grad(),math_attention(math),patch.object(F,"scaled_dot_product_attention",sdpa),prof as pr:
            with torch.autocast(x.device.type,dtype=dtype):
                y=block(leaf,tvec,freqs,attn_params)
            vals["output"]=y.detach().cpu()
            torch.autograd.backward(y,dy)
        if leaf.grad is None or any(p.grad is None for p in params.values()):
            raise RuntimeError("Missing block 27 input or factor gradient")
        vals["dX"]=leaf.grad.detach().cpu()
        for n,p in params.items():
            vals["factor."+n]=p.grad.detach().cpu()
        ops=sorted(e.key for e in pr.key_averages() if "scaled_dot_product" in e.key or "_int_mm" in e.key) if profile else []
        if not dispatch or any("sdpa."+str(i)+"."+k not in vals for i in range(len(dispatch)) for k in ("dQ","dK","dV")):
            raise RuntimeError("Missing SDPA cotangent observation")
        return vals,{"sdpa_calls":dispatch,"aten_dispatch":ops,"int8_fallback":fallbacks}
    finally:
        for h in handles:
            h.remove()
        for p in params.values():
            p.grad=None


def diagnose(dit,state,dy,dtype):
    from fizgig.web.optimizer_match import input_hash
    from fizgig.training.state_safety import capture_global_rng,restore_global_rng
    block=dit.blocks[27]
    device=state["device"]
    offloader=dit.offloader if dit.blocks_to_swap else None
    if offloader is not None:
        offloader.wait_for_block(27)
        if not hasattr(offloader,"copier"):
            raise RuntimeError("Block 27 diagnostic requires H2D-only ring")
        offloader.copier.sync()
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    owner=None
    if offloader is not None and offloader.is_stream[27]:
        slot=offloader.rank[27]%offloader.B
        if offloader.in_slot[slot]!=27:
            raise RuntimeError("Block 27 ring ownership mismatch")
        owner={"slot":slot,"owner":27}
        if any(input_hash(m.weight)!=input_hash(p) for m,p in zip(offloader._modules(27),offloader.cpu_master[27])):
            raise RuntimeError("Block 27 frozen ring weights differ from CPU master")
    def weight_hash():
        return input_hash(dict(block.named_parameters()),dict(block.named_buffers()))
    weights=weight_hash()
    x=state["block_inputs"][27].to(device)
    tvec,freqs,attn=state["tvec"],state["freqs"],state["attn_params"]
    rng=capture_global_rng()
    initial=input_hash(x,dy,tvec,freqs,getattr(attn,"attention_mask",None),
                       getattr(attn,"attn_mode",None),getattr(attn,"split_attn",None),
                       getattr(attn,"uniform_seqlen",None),getattr(attn,"uniform_exact",None),
                       getattr(attn,"seqlens",None),getattr(attn,"max_seqlen",None))
    baseline=None
    rows=[]
    divergent=False
    try:
        with resident_hooks(block,offloader):
            for math in (False,True):
                if math and not divergent:
                    break
                first=None
                for i in range(3):
                    restore_global_rng(rng)
                    values,meta=repeat(block,x,tvec,freqs,attn,dy,dtype,math=math,profile=i==0)
                    if first is None:
                        first=values
                    if baseline is None:
                        baseline=values
                    if values.keys()!=first.keys() or values.keys()!=baseline.keys():
                        raise RuntimeError("Block 27 observed tensor set changed")
                    same={k:compare(first[k],v) for k,v in values.items()}
                    cross={k:compare(baseline[k],v) for k,v in values.items()}
                    if not math and any(not a["exact"] or not a["finite"] for a in same.values()):
                        divergent=True
                    if weight_hash()!=weights:
                        raise RuntimeError("Block 27 weights or buffers mutated during repeat")
                    rows.append({"backend":"math" if math else "configured","repeat":i+1,"profiled":i==0,
                                 "within_backend":same,"versus_configured_first":cross,
                                 "original_forward":compare(state["final_hidden"],values["output"]),**meta})
        return {"block":27,"optimizer_updates":0,"fixed_input_sha256":initial,"weight_sha256":weights,
                "ring":owner,"resident_mode":"fenced live block; offloader hooks suppressed",
                "torch":str(torch.__version__),"cuda":torch.version.cuda,
                "device":str(device),"device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                "deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
                "sdpa_env":os.environ.get("FIZGIG_SDPA_BACKEND","auto"),
                "configured_repeats_diverge":divergent,"repeats":rows,
                "note":"CPU profiler ATen dispatch, not CUDA kernel trace. Relative L2 uses max of both tensor norms. Fenced resident test only; no ordinary overlapped streaming comparison."}
    finally:
        restore_global_rng(rng)
