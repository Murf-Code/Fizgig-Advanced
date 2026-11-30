"""Reduced 28-block numerical gate: actual Global Replay and actual H2D ring."""
import argparse
import gc
from pathlib import Path
import sys
import torch
import native_codec as codec
import qh_overlay_runtime as overlay
import q4_fast
from combined_worker import strict_stream,OPT_ARGS,LR
from fit_queue import atomic_json
from cuda_equivalence import compare_runs,decide


def trial(base,opt_name,swaps,device,layers=28):
    from fizgig.krea2.model import SingleMMDiTConfig,SingleStreamDiT
    from fizgig.families.registry import get
    from fizgig.families.lora import FamilyLoRA,TRAINABLE
    from fizgig.training.optimizers import create_optimizer
    from fizgig.modules import int8_train
    torch.manual_seed(812)
    config=SingleMMDiTConfig(features=256,tdim=64,txtdim=128,heads=4,kvheads=2,
        multiplier=2,layers=layers,patch=2,channels=16,txtlayers=2,txtheads=2,txtkvheads=2)
    model=SingleStreamDiT(config,attn_mode="torch",split_attn=False).bfloat16().requires_grad_(False)
    driver=get("krea2").load_driver()
    driver.set_options({"training_method":"global_replay"})
    eligible={k for k in codec.ELIGIBLE if int(k.split(".")[1])<layers}
    weights={k+".weight":m for k,m in model.named_modules() if k+".weight" in eligible}
    if set(weights)!=eligible: raise RuntimeError("incomplete reduced inventory")
    for key,mod in weights.items():
        if base=="int8":
            tmp=codec.stock_layer(mod.weight.detach(),int8_train)
            mod.weight=tmp.weight
            mod.register_buffer("_int8_wscale",tmp._int8_wscale,persistent=False)
            mod.forward=int8_train.int8_train_forward.__get__(mod,type(mod))
        elif base=="q4-had":
            p,s=codec.encode(mod.weight.detach(),base)
            q4_fast.install_fast(mod,p,s,key)
        else:
            p,s=overlay.encode(mod.weight.detach(),codec._pack,codec._unpack)
            overlay.install(mod,p,s)
    del weights,mod
    model._int8_quantized=True
    if swaps: driver.enable_block_swap(model,swaps,device,True,send_only=True)
    else: model.to(device)
    strict_stream(model,swaps,swaps)
    net=FamilyLoRA(model,driver,device=device)
    torch.manual_seed(394)
    net.add_trainable(4,4,blocks={f"block_{i}" for i in range(layers)})
    params=net.parameters()
    if len(params)!=2*len(eligible): raise RuntimeError("incomplete LoRA coverage")
    optimizer,_=create_optimizer(opt_name,params,LR,OPT_ARGS+(" chunk_memory_mib=128" if opt_name=="muon_me" else ""))
    records=[]
    model.train()
    try:
        for step in range(2):
            gen=torch.Generator().manual_seed(381+step)
            lat=torch.randn(1,16,4,4,generator=gen).to(device,torch.bfloat16)
            cond={"hidden_states":torch.randn(1,7,2,128,generator=gen).to(device,torch.bfloat16),
                  "attention_mask":torch.tensor([[1,1,1,1,1,0,0]],device=device,dtype=torch.bool)}
            optimizer.zero_grad(set_to_none=True)
            loss,info=driver.training_loss(model,lat,cond,gen)
            if info.get("block_local_phase")!="global_replay": raise RuntimeError("wrong replay mode")
            driver.backward_training_loss()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise RuntimeError("invalid replay gradients")
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            row={"loss":loss.detach().cpu().reshape(1)}
            for key,p in net.named_parameters(): row[key+".grad"]=p.grad.detach().cpu().clone()
            optimizer.step()
            for key,p in net.named_parameters():
                row[key+".factor"]=p.detach().cpu().clone()
                row[key+".momentum"]=optimizer.state[p]["momentum_buffer"].detach().cpu().clone()
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError("frozen gradient")
            records.append(row)
    finally:
        if swaps:
            model.offloader.set_forward_only(True)
            model.offloader.remove_hooks()
            pool=getattr(model.offloader,"thread_pool",None)
            if pool: pool.shutdown(wait=True)
        if device.type=="cuda": torch.cuda.synchronize()
    return records


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--cpu",action="store_true")
    a=ap.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.repo.resolve()/"src"))
    device=torch.device("cpu" if a.cpu else "cuda")
    torch.set_num_threads(1 if a.cpu else 4)
    report={"status":"running","device":str(device),"cases":{}}
    try:
        for base in (("q4-had","qh-overlay3") if a.cpu else ("int8","q4-had","qh-overlay3")):
            for opt in ("muon","muon_me"):
                key=base+"-"+opt
                print("[compression preflight]",key,flush=True)
                def run(swaps):
                    value=trial(base,opt,swaps,device,layers=2 if a.cpu else 28)
                    gc.collect()
                    if not a.cpu: torch.cuda.empty_cache()
                    return value
                first=run(0); repeat=compare_runs(run(0),first)
                swapped=compare_runs(run(22),first) if not a.cpu else repeat
                failures=decide(repeat,swapped)
                if a.cpu and any(not x["bitwise"] for step in repeat for x in step.values()):
                    raise RuntimeError("CPU repeat mismatch")
                report["cases"][key]={"status":"failed" if failures else "passed","failures":failures,
                    "comparisons":sum(map(len,swapped)),
                    "bitwise":sum(v["bitwise"] for step in swapped for v in step.values())}
                atomic_json(a.out,report)
                if failures: raise RuntimeError("resident/H2D mismatch: "+key)
        report["status"]="passed"
    except BaseException as exc:
        report.update(status="error",error=str(exc)); raise
    finally:
        atomic_json(a.out,report)

if __name__=="__main__":
    main()
