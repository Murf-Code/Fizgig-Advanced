"""Process-isolated compression/ME trainer, explicit packed base and replay contract."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback
import torch
from safetensors import safe_open
import native_codec as codec
import qh_overlay_runtime as overlay
import q4_fast
import q4_execution as execution
import speed_runtime
from research_trace import Trace,fingerprint
from fit_queue import atomic_json,arg,OOM_EXIT
from wddm_memory import WddmMemory

BASES=("int8","q4-had",overlay.NAME)
OPTIMIZERS=("muon","muon_me")
class CapacityStop(RuntimeError):
    pass

LR=.00045
OPT_ARGS="adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5"


def strict_stream(model,swap,actual):
    if actual!=swap:
        raise RuntimeError("actual swap count differs")
    if swap:
        off=getattr(model,"offloader",None)
        if not hasattr(off,"copier"):
            raise RuntimeError("H2D-only ring declined; no classic fallback allowed")
        return {"mode":"h2d-only","streamed_blocks":int(off.S),"ring_slots":int(off.B)}
    return {"mode":"resident","streamed_blocks":0,"ring_slots":0}


def packed_loader(archive,base,expected_raw,expected_archive,metrics,speed_mode=None):
    def load(driver,path,device,precision="bf16",blocks_to_swap=0,supports_backward=True,send_only=False):
        from fizgig.families import quant
        swap=int(blocks_to_swap)
        if (driver.__class__.__name__!="Krea2Driver" or precision!="int8" or not supports_backward
            or not 0<=swap<=driver.max_blocks_to_swap() or bool(send_only)!=bool(swap)):
            raise ValueError("packed loader requires fixed Krea2 INT8 fallback and requested H2D ring")
        if codec.sha256(path)!=expected_raw or codec.sha256(archive)!=expected_archive:
            raise ValueError("packed source/archive hash mismatch")
        with safe_open(str(archive),framework="pt",device="cpu") as packed:
            specs=codec.manifest(packed)
            if set(specs)!=codec.ELIGIBLE or set(packed.keys())!=codec.ELIGIBLE or packed.metadata().get("raw_sha256" if base==execution.NAME else "source_sha256")!=expected_raw:
                raise ValueError("full compact archive/source mismatch")
            if base==execution.NAME and packed.metadata().get("protocol")!=execution.NAME:
                raise ValueError("execution archive protocol mismatch")
            layouts=[{k.split(".",2)[2]:v for k,v in specs.items() if k.startswith(f"blocks.{i}.")} for i in range(28)]
            if any(l!=layouts[0] for l in layouts) or any(s["codec"]!=base for s in specs.values()):
                raise ValueError("incompatible ring layouts")
            got=driver.stream_dit(path)
            if got is None: raise ValueError("raw streaming loader unavailable")
            model,reader,dtype=got
            targets=dict(quant._targets(model,driver))
            if not set(specs)<={n+".weight" for n in targets}: raise ValueError("compact target mismatch")
            total=0
            with reader as raw:
                keys=set(raw.keys())
                if keys!=set(model.state_dict()): raise ValueError("raw model layout mismatch")
                rest={k:raw.get_tensor(k,device=torch.device("cpu"),dtype=dtype)
                      for k in keys if k.rpartition(".")[0] not in targets}
                model.load_state_dict(rest,strict=False,assign=True)
                del rest
                for name,module in targets.items():
                    key=name+".weight"
                    if key in specs:
                        if name+".bias" in keys:
                            module.bias=torch.nn.Parameter(raw.get_tensor(name+".bias",device=torch.device("cpu"),dtype=dtype),requires_grad=False)
                        p=packed.get_tensor(key).clone()
                        total+=p.nbytes
                        if speed_mode:
                            speed_runtime.install(module,p,specs[key],speed_mode)
                        elif base==overlay.NAME:
                            overlay.install(module,p,specs[key])
                        else:
                            q4_fast.install_fast(module,p,specs[key],key,fp32_partial=False)
                        if not swap: module.to(device)
                    else:
                        values={k.rpartition(".")[2]:raw.get_tensor(k,device=torch.device("cpu"),dtype=dtype)
                                for k in (key,name+".bias") if k in keys}
                        module.load_state_dict(values,strict=True,assign=True)
                        quant._quantize_one(module,driver,"int8",torch.device(device),"cpu" if swap else None)
                if any(v.is_meta for v in model.state_dict().values()): raise ValueError("incomplete model")
        model.eval().requires_grad_(False)
        model._int8_quantized=True
        if swap: driver.enable_block_swap(model,swap,device,supports_backward,send_only=True)
        else: quant.move(model,device)
        metrics.update(stream=strict_stream(model,swap,swap),packed_projections=len(specs),packed_bytes=total)
        print(f"[compression] {base}: {len(specs)} packed projections; {metrics['stream']}",flush=True)
        return model,swap
    return load


class CombinedTrace:
    seed=Trace.seed

    def __init__(self,reference=None,limit=0,phase11=False,capacity=False,rotation_study=False,grid_side=1024,grid_rank=32,quality=False):
        self.reference=reference
        self.limit=limit
        self.steps=[]
        self.updates=0
        self.validation=[]
        self.pending=None
        self.minimum_free=None
        self.phase11=phase11
        self.capacity=capacity
        self.quality=quality
        self.rotation_study=rotation_study
        self.grid_side=grid_side
        self.grid_rank=grid_rank
        self.first_update=None

    def start(self,net,out,seed):
        from fizgig.families.lora import TRAINABLE
        self.net=net; self.out=Path(out); self.device=net.device
        targets={k:w.adapters[TRAINABLE] for k,w in net.wrapped.items() if TRAINABLE in w.adapters}
        expected={k[:-7] for k in codec.ELIGIBLE}
        if set(targets)!=expected or any(len(a)!=2 or a[1].weight.count_nonzero().item()!=0 for a in targets.values()):
            raise RuntimeError("expected fresh zero-up LoRA on all 224 main projections")
        if any(a[0].weight.shape[0]!=self.grid_rank or a[1].weight.shape[1]!=self.grid_rank for a in targets.values()):
            raise ValueError("actual LoRA rank mismatch")
        self.params=[p for a in targets.values() for p in a.parameters()]
        if self.phase11: self.targets=targets
        if any(p.dtype!=torch.float32 for p in self.params): raise ValueError("FP32 factors required")
        self.initial=fingerprint(net.state_dict(torch.float32))
        self.modules=sorted(targets)
        if self.reference and self.reference["initial_sha256"]!=self.initial:
            raise RuntimeError("paired initialization mismatch")
        self.write()

    def begin(self,batch,latents,cond,gen):
        if self.pending is not None: raise RuntimeError("unsettled step")
        sig=fingerprint({"keys":list(map(str,batch.get("item_keys") or [])),
                         "latents":latents,"cond":cond,"noise_rng":gen.get_state()})
        i=len(self.steps)
        if self.reference and (i>=len(self.reference["steps"]) or self.reference["steps"][i]["input_sha256"]!=sig):
            raise RuntimeError("paired input mismatch at "+str(i+1))
        # Latent spatial size * 8x8 (Krea2 VAE); reject silent small buckets.
        pixels=int(latents.shape[-1]*latents.shape[-2]*64)
        lo,hi=(800000,1200000) if self.grid_side==1024 else (self.grid_side**2*.8,self.grid_side**2*1.2)
        if not lo<=pixels<=hi:
            raise ValueError(f"unexpected realized {self.grid_side}px target bucket: {pixels} pixels")
        torch.cuda.synchronize(self.device)
        self.pending={"step":i+1,"input_sha256":sig,"pixels":pixels,
                      "items":list(map(str,batch.get("item_keys") or []))}
        if self.rotation_study: speed_runtime.observer_snapshot()
        self.started=time.perf_counter()

    def pre_update(self):
        if self.pending is None or self.updates!=len(self.steps):
            raise RuntimeError("expected one optimizer update per batch")
        if any(p.grad is None for p in self.params): raise RuntimeError("missing adapter gradients")
        self.updates+=1

    def end(self,info,loss):
        if self.pending is None or self.updates!=len(self.steps)+1: raise RuntimeError("incomplete update")
        torch.cuda.synchronize(self.device)
        sec=time.perf_counter()-self.started
        t=float(info.get("t",.5)); v=float(loss.detach())
        if not math.isfinite(t) or not math.isfinite(v): raise ValueError("nonfinite trajectory")
        if self.reference and self.reference["steps"][len(self.steps)]["timestep"]!=t:
            raise ValueError("paired timestep mismatch")
        free,total=torch.cuda.mem_get_info(self.device)
        self.minimum_free=free if self.minimum_free is None else min(self.minimum_free,free)
        self.pending.update(timestep=t,loss=v,seconds=sec,free_bytes=free,total_bytes=total)
        if self.rotation_study: self.pending['operations']=speed_runtime.observer_snapshot()
        self.steps.append(self.pending); self.pending=None
        if self.phase11 and self.first_update is None:
            self.capture_first_update()
        self.write()
        print(f"[compression] update {len(self.steps)}: {sec:.2f}s, sampled free {free/2**20:.0f} MiB",flush=True)
        if self.capacity or self.quality:
            from phase13_capacity import step_guard
            reason=step_guard(self.steps)
            if reason: raise CapacityStop(reason)
        return bool(self.limit and len(self.steps)>=self.limit)

    @torch.no_grad()
    def capture_first_update(self):
        # Alpha/rank=1. Compute exact low-rank Frobenius norm without forming B@A,
        # plus a deterministic sparse coordinate panel. Outside measured step time.
        rows={}
        for key,adapter in sorted(self.targets.items()):
            a=adapter[0].weight.detach().to(device="cpu",dtype=torch.float64)
            b=adapter[1].weight.detach().to(device="cpu",dtype=torch.float64)
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("nonfinite first-update factors: "+key)
            n2=float(((a@a.T)*(b.T@b)).sum())
            if not math.isfinite(n2) or n2< -1e-12: raise ValueError("invalid update norm")
            ii=torch.linspace(0,b.shape[0]-1,4).long()
            jj=torch.linspace(0,a.shape[1]-1,4).long()
            rows[key]={"frobenius":math.sqrt(max(0.,n2)),"coordinates":(b[ii]@a[:,jj]).tolist()}
        if any(r["frobenius"]>0 for r in rows.values()):
            self.first_update={"step":len(self.steps),"modules":rows}

    def write(self):
        atomic_json(self.out/"combined-trace.json",{"initial_sha256":self.initial,"modules":self.modules,
                    "steps":self.steps,"completed_updates":self.updates,"validation":self.validation,
                    "minimum_step_end_free_bytes":self.minimum_free,
                    **({"first_update":self.first_update} if self.phase11 else {})})

    def finish(self):
        if not self.steps or self.pending is not None or self.updates!=len(self.steps):
            raise RuntimeError("empty/incomplete training trace")
        if self.phase11 and self.first_update is None: raise RuntimeError("no informative adapter update")
        if self.limit and len(self.steps)!=self.limit: raise RuntimeError("probe did not reach required updates")
        if self.reference and not self.limit and len(self.steps)!=len(self.reference["steps"]):
            raise RuntimeError("paired training lengths differ")
        self.write()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--base",choices=(*BASES,execution.NAME),required=True)
    ap.add_argument("--speed-mode",choices=speed_runtime.EXECUTION_MODES)
    ap.add_argument("--cache-mib",type=int,default=256)
    ap.add_argument("--optimizer",choices=OPTIMIZERS,required=True)
    ap.add_argument("--raw-sha",required=True)
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--archive-sha")
    ap.add_argument("--result",type=Path,required=True)
    ap.add_argument("--reference",type=Path)
    ap.add_argument("--limit",type=int,default=0)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--phase11",action="store_true")
    mode.add_argument("--phase12",action="store_true")
    mode.add_argument("--final-quality",action="store_true")
    mode.add_argument("--capacity",action="store_true")
    ap.add_argument("--rotation-study",action="store_true")
    ap.add_argument("--profile-operations",action="store_true")
    ap.add_argument("--capacity-grid",action="store_true")
    ap.add_argument("--grid-rank",type=int,default=32)
    ap.add_argument("--grid-side",type=int,default=1024)
    argv=sys.argv[1:]; cut=argv.index("--"); a=ap.parse_args(argv[:cut]); tail=argv[cut+1:]
    sys.path.insert(0,str(a.repo.resolve()/"src"))
    from fizgig.families import train,quant
    from fizgig.training import optimizers
    from fizgig.training.muon import BatchedMuon
    from fizgig.training.muon_me import MuonME
    from fizgig.training.val_loss import FixedValidation
    from fizgig.krea2.driver import Krea2Driver
    out=Path(arg(tail,"--output_dir"))
    swap=int(arg(tail,"--blocks_to_swap"))
    if a.capacity_grid:
        from phase15_combined_capacity import CONFIGS
        if not a.capacity or not a.rotation_study or a.profile_operations or (a.grid_rank,a.grid_side) not in CONFIGS or swap!=26 or (a.base==execution.NAME and a.speed_mode!="reuse_rotation"):
            raise ValueError("invalid combined capacity grid contract")
    elif (a.grid_rank,a.grid_side)!=(32,1024): raise ValueError("grid settings require explicit capacity grid")
    if (arg(tail,"--family")!="krea2" or arg(tail,"--precision")!="int8" or arg(tail,"--optimizer_type")!=a.optimizer
        or arg(tail,"--optimizer_args")!=OPT_ARGS+(" chunk_memory_mib=128" if a.optimizer=="muon_me" else "")
        or float(arg(tail,"--learning_rate"))!=LR or float(arg(tail,"--ema_decay"))!=.98
        or int(arg(tail,"--network_dim"))!=a.grid_rank or float(arg(tail,"--network_alpha"))!=a.grid_rank
        or arg(tail,"--max_train_epochs")!=("10" if a.final_quality else "5" if a.phase12 else "2") or not 0<=swap<=26 or a.limit<0
        or [tail[i+1] for i,x in enumerate(tail) if x=="--family_option"]!=["training_method=global_replay"]
        or any(x in tail for x in ("--resume","--finetune","--train_blocks","--adaptive_lr","--batch_size_auto",
            "--training_adapter","--context_lora_path","--slider_pairs","--slider_prompts","--stage_dataset_config","--share_worker"))):
        raise ValueError("invalid fixed compression trainer contract")
    if (a.base=="int8")!=(a.archive is None) or bool(a.archive)!=bool(a.archive_sha):
        raise ValueError("archive/base mismatch")
    if a.cache_mib<0 or (a.speed_mode and (not a.limit or a.optimizer!="muon_me" or a.base not in (execution.NAME,overlay.NAME))) or (a.base==execution.NAME and not a.speed_mode):
        raise ValueError("speed mode requires isolated Muon-ME probe and matching archive")
    if a.phase11 and (a.limit!=32 or swap!=26 or a.optimizer!="muon_me" or a.base not in ("int8",execution.NAME) or (a.base==execution.NAME and (a.speed_mode!="reuse" or a.cache_mib!=256))):
        raise ValueError("invalid Phase 11 worker contract")
    if a.phase12 and (a.limit!=250 or swap!=26 or a.optimizer!="muon_me" or a.base not in ("int8",execution.NAME) or (a.base==execution.NAME and (a.speed_mode!="reuse" or a.cache_mib!=256))):
        raise ValueError("invalid Phase 12 worker contract")
    if a.final_quality and (a.limit!=500 or swap!=26 or a.optimizer!="muon_me" or a.base not in ("int8",execution.NAME) or "--validation_loss" not in tail or arg(tail,"--validation_images")!="10" or (a.base==execution.NAME and (a.speed_mode!="reuse_rotation" or a.cache_mib!=256)) or a.rotation_study or a.profile_operations):
        raise ValueError("invalid final quality worker contract")
    if (a.rotation_study and (not a.capacity or swap!=26 or a.base not in ("int8",execution.NAME) or (a.base==execution.NAME and a.speed_mode not in ("reuse","reuse_rotation")))) or (a.profile_operations and not a.rotation_study) or (a.speed_mode=="reuse_rotation" and not (a.rotation_study or a.final_quality)):
        raise ValueError("invalid rotation study contract")
    if a.capacity and (a.limit!=12 or swap not in (26,22,18,14) or a.optimizer!="muon_me" or a.base not in ("int8",execution.NAME) or "--validation_loss" not in tail or (a.base==execution.NAME and (a.speed_mode not in (("reuse","reuse_rotation") if a.rotation_study else ("reuse",)) or a.cache_mib!=256))):
        raise ValueError("invalid capacity worker contract")
    if a.base==overlay.NAME and a.speed_mode in speed_runtime.TILES: raise ValueError("hybrid direct unsupported")
    out.mkdir(parents=True,exist_ok=True)
    metrics={"status":"running","base":a.base,"optimizer":a.optimizer,"swaps":swap,"limit":a.limit,
             "speed_mode":a.speed_mode,"cache_mib":a.cache_mib,
             "raw_sha256":a.raw_sha,"archive_sha256":a.archive_sha,
             "peak_allocated_bytes":0,"peak_reserved_bytes":0}
    if a.capacity_grid: metrics.update(grid_rank=a.grid_rank,grid_side=a.grid_side)
    start=time.monotonic()
    monitor=None
    old_load=quant.load_base
    old_opt=optimizers.create_optimizer
    old_reset=torch.cuda.reset_peak_memory_stats
    old_val=FixedValidation.run
    old_vae=Krea2Driver.load_vae
    old_decode=Krea2Driver.decode
    old_scope=getattr(Krea2Driver,"_littlebit_replay_scope",None)
    old_loss=Krea2Driver.training_loss
    old_backward=Krea2Driver.backward_training_loss
    trace=CombinedTrace(json.loads(a.reference.read_text(encoding="utf-8")) if a.reference else None,a.limit,a.phase11 or a.phase12 or a.final_quality,capacity=a.capacity,rotation_study=a.rotation_study,grid_side=a.grid_side,grid_rank=a.grid_rank,quality=a.final_quality)
    def collect(device=None):
        if torch.cuda.is_initialized():
            metrics["peak_allocated_bytes"]=max(metrics["peak_allocated_bytes"],torch.cuda.max_memory_allocated(device))
            metrics["peak_reserved_bytes"]=max(metrics["peak_reserved_bytes"],torch.cuda.max_memory_reserved(device))
    def reset(device=None):
        collect(device)
        return old_reset(device)
    def load(*args,**kwargs):
        if a.base!="int8":
            model,actual=packed_loader(a.archive,a.base,a.raw_sha,a.archive_sha,metrics,a.speed_mode)(*args,**kwargs)
        else:
            if codec.sha256(args[1])!=a.raw_sha: raise ValueError("stock source hash mismatch")
            model,actual=old_load(*args,**kwargs)
            metrics["stream"]=strict_stream(model,swap,actual)
        if a.capacity:
            from phase13_capacity import residency
            metrics['residency']=residency(metrics['stream'],swap)
        if a.speed_mode=='reuse_rotation':
            for block in model.blocks:
                speed_runtime.wrap_group(block.attn)
                speed_runtime.wrap_group(block.mlp)
        def observe(module,args):
            if trace.pending is not None:
                count=int(args[0].shape[1])
                prior=trace.pending.setdefault("tokens",count)
                if prior!=count or count%256: raise RuntimeError("unexpected main-block token shape")
        model.blocks[0].register_forward_pre_hook(observe)
        return model,actual
    def optimizer(*args,**kwargs):
        opt,label=old_opt(*args,**kwargs)
        if type(opt) is not (MuonME if a.optimizer=="muon_me" else BatchedMuon):
            raise RuntimeError("optimizer substitution rejected")
        metrics["optimizer_class"]=type(opt).__name__
        metrics["optimizer_groups"]=[{k:v for k,v in g.items() if k!="params" and isinstance(v,(str,int,float,bool,tuple,type(None)))} for g in opt.param_groups]
        return opt,label
    def validation(self,*args,**kwargs):
        result=old_val(self,*args,**kwargs)
        if result is None or not math.isfinite(result[0]): raise RuntimeError("invalid fixed holdout")
        trace.validation.append({"update":len(trace.steps),"loss":result[0],"per_timestep":result[1],
                                 "per_image":self.last_per_image})
        trace.write()
        return result
    def load_vae(self,path,device):
        return old_vae(self,path,torch.device("cpu"))
    def decode(self,vae,latents,width,height):
        # Only the isolated worker changes placement. No persistent GPU VAE.
        try:
            vae.to("cuda")
            return old_decode(self,vae,latents,width,height)
        finally:
            vae.to("cpu")
            torch.cuda.empty_cache()
    def measured_loss(self,dit,latents,*args,**kwargs):
        with speed_runtime.timed('loss_forward_inclusive',latents):
            return old_loss(self,dit,latents,*args,**kwargs)
    def measured_backward(self,*args,**kwargs):
        # Replay state is internal; the public API takes only scale.
        marker=torch.empty(0,device='cuda')
        with speed_runtime.timed('loss_backward_inclusive',marker):
            return old_backward(self,*args,**kwargs)
    rc=0
    try:
        free,total=torch.cuda.mem_get_info()
        metrics.update(initial_free_bytes=free,physical_vram_bytes=total,device_name=torch.cuda.get_device_name(),torch_version=str(torch.__version__))
        if os.environ.get("FIZGIG_SIM_VRAM_GB"):
            raise ValueError("simulated VRAM cannot qualify this queue")
        budget=free-512*2**20
        if budget<=0: raise RuntimeError("insufficient initial GPU headroom")
        torch.cuda.set_per_process_memory_fraction(min(1.0,budget/total))
        metrics["allocator_budget_bytes"]=budget
        monitor=WddmMemory()
        quant.load_base=load; optimizers.create_optimizer=optimizer
        torch.cuda.reset_peak_memory_stats=reset
        FixedValidation.run=validation
        Krea2Driver.load_vae=load_vae; Krea2Driver.decode=decode
        if a.rotation_study:
            speed_runtime.configure_observers(count=True,profile=a.profile_operations)
            metrics.update(rotation_study=True,profile_operations=a.profile_operations)
            if a.profile_operations:
                Krea2Driver.training_loss=measured_loss
                Krea2Driver.backward_training_loss=measured_backward
        if a.speed_mode in ("reuse","reuse_rotation"):
            Krea2Driver._littlebit_replay_scope=lambda self: speed_runtime.replay_scope(a.cache_mib)
        train._LITTLEBIT_COMBINED=True; train._LITTLEBIT_TRACE=trace
        sys.argv=[sys.argv[0],*tail]
        train.main()
        trace.finish()
        if not metrics.get("stream") or not metrics.get("optimizer_class"): raise RuntimeError("missing runtime evidence")
        if not a.limit and len(trace.validation)<3: raise RuntimeError("missing baseline/two epoch validations")
        final=out/(arg(tail,"--output_name")+".safetensors")
        if not final.is_file(): raise RuntimeError("missing final adapter")
        timed=[r["seconds"] for r in trace.steps[2:]] or [r["seconds"] for r in trace.steps]
        metrics.update(status="finished",completed_updates=trace.updates,median_step_seconds=statistics.median(timed),
                       minimum_step_end_free_bytes=trace.minimum_free,final_sha256=codec.sha256(final))
    except CapacityStop as exc:
        metrics.update(status='capacity_guard',error=str(exc)); rc=87
        traceback.print_exc()
    except torch.cuda.OutOfMemoryError as exc:
        metrics.update(status="cuda_oom",error=str(exc)); rc=OOM_EXIT
        traceback.print_exc()
    except BaseException as exc:
        metrics.update(status="error",error=str(exc)); raise
    finally:
        collect()
        quant.load_base=old_load; optimizers.create_optimizer=old_opt; torch.cuda.reset_peak_memory_stats=old_reset
        speed_runtime.configure_observers()
        Krea2Driver.training_loss=old_loss; Krea2Driver.backward_training_loss=old_backward
        FixedValidation.run=old_val; Krea2Driver.load_vae=old_vae; Krea2Driver.decode=old_decode
        if old_scope is None:
            if hasattr(Krea2Driver,"_littlebit_replay_scope"): del Krea2Driver._littlebit_replay_scope
        else: Krea2Driver._littlebit_replay_scope=old_scope
        train._LITTLEBIT_COMBINED=False; train._LITTLEBIT_TRACE=None
        if monitor: metrics["wddm_memory"]=monitor.stop()
        metrics["seconds"]=time.monotonic()-start
        atomic_json(a.result,metrics)
    return rc

if __name__=="__main__":
    sys.exit(main())
