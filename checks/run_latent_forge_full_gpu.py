"""Full-size Krea 2 research qualification, NOT the production trainer.

Explicit hardware and file choices; no auto fallback to classic swap or
unquantized weights. Synthetic challenges test execution and memory only.
Real image/caption learning, optimizer comparisons and quality require a
separate held-out dataset study.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch

from fizgig.families.registry import get
from fizgig.families.lora import LoRALinear
from fizgig.families.quant import load_base
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.latent_forge.session import ForgeSession,SessionConfig


def validate_config(c):
    if not isinstance(c,dict):
        raise ValueError("expected configuration object")
    allowed={"raw","archive","precision","swap","pixels","rank","block","cycles","seed","output","resume","vram_gib"}
    if set(c)-allowed:
        raise ValueError("unknown full-model qualification setting")
    for key in ("raw","output"):
        if not isinstance(c.get(key),str) or not c[key].strip():
            raise ValueError(f"{key} path required")
    p=c.get("precision","int8")
    if p not in ("int8","refined_int4"):
        raise ValueError("select INT8 or Refined INT4")
    if p=="refined_int4" and not c.get("archive"):
        raise ValueError("Refined INT4 archive required")
    for key,default,lo,hi in (("swap",26,1,26),("rank",4,2,32),("block",24,0,27),
                              ("cycles",1,1,8),("seed",42,0,2**31-1000)):
        v=c.get(key,default)
        if type(v)!=int or not lo<=v<=hi:
            raise ValueError(f"invalid {key}")
    if c.get("pixels",512) not in (512,768,1024):
        raise ValueError("select 512, 768 or 1024 square pixels")
    limit=c.get("vram_gib",10.0)
    if type(limit) not in (float,int) or not 1<=limit<=128:
        raise ValueError("invalid allocator limit")
    if not all(isinstance(c.get(k,""),str) for k in ("archive","resume")):
        raise ValueError("invalid optional path")
    return dict(raw=c["raw"],archive=c.get("archive",""),precision=p,swap=c.get("swap",26),
          pixels=c.get("pixels",512),rank=c.get("rank",4),block=c.get("block",24),
          cycles=c.get("cycles",1),seed=c.get("seed",42),output=c["output"],
          resume=c.get("resume",""),vram_gib=float(limit))


def _identity(c):
    # Content identity, not a pathname or unverified user label.
    hashes={}
    for key in ("raw","archive"):
        if key=="archive" and c["precision"]!="refined_int4":
            continue
        with open(c[key],"rb") as f:
            hashes[key]=hashlib.file_digest(f,"sha256").hexdigest()
    return json.dumps(dict(hashes=hashes,precision=c["precision"],rank=c["rank"],
                           block=c["block"],pixels=c["pixels"],seed=c["seed"]),sort_keys=True)


def _bank(b,c,cycle):
    model=b.model
    g=torch.Generator().manual_seed(c["seed"]+cycle*1000)
    cfg=model.config
    h=c["pixels"]//8
    template=torch.linspace(-.5,.5,cfg.channels).reshape(1,cfg.channels,1,1).expand(1,cfg.channels,h,h)
    bank=[]
    # One fixed synthetic text context; not a real caption or quality claim.
    cond={"hidden_states":torch.randn(1,8,cfg.txtlayers,cfg.txtdim,generator=g).bfloat16(),
          "attention_mask":torch.ones(1,8,dtype=torch.bool)}
    for i in range(16):
        clean=template+.3*torch.randn(template.shape,generator=g)
        bank.append(b.make_case(clean,cond,source_id=f"synthetic:{cycle}:{i}",
                     seed=c["seed"]+cycle*1000+i,min_t=.02,max_t=.8))
    return bank


def qualify(config,emit=print):
    c=validate_config(config)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("NVIDIA CUDA with BF16 support required")
    device=torch.device("cuda",torch.cuda.current_device())
    if torch.version.hip is not None:
        raise RuntimeError("this qualification is NVIDIA CUDA only")
    free,total=torch.cuda.mem_get_info(device)
    limit=int(c["vram_gib"]*2**30)
    if limit>free-512*2**20:
        raise RuntimeError("requested allocator limit exceeds currently free VRAM minus 512 MiB")
    torch.cuda.set_per_process_memory_fraction(min(limit/total,1.),device)
    output=Path(c["output"])
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/"latent-forge-resume.safetensors"
    export=output/"latent-forge-adapter.safetensors"
    if checkpoint.exists() or export.exists() or (output/"qualification.json").exists():
        if not c["resume"] or Path(c["resume"]).resolve()!=checkpoint.resolve() or not checkpoint.is_file():
            raise FileExistsError("choose a new output folder or resume this folder's own checkpoint")
    emit("Hashing model files for strict checkpoint identity.")
    identity=_identity(c)
    driver=get("krea2").load_driver()
    emit("Loading actual Krea 2 base; close other GPU workloads. Allocator cap is not a WDDM spill guarantee.")
    torch.cuda.reset_peak_memory_stats(device)
    if c["precision"]=="int8":
        model,swap=load_base(driver,c["raw"],device,"int8",c["swap"],
                             supports_backward=False,send_only=True,native_load_mode="stream")
    else:
        from fizgig.krea2.refined_int4_loader import load_refined_base
        model,swap=load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                     supports_backward=False,send_only=True,research_forward_only=True)
    from fizgig.krea2.offloading import LoRAStreamOffloader
    off=model.offloader
    try:
        if len(model.blocks)!=28 or model.config.features!=6144 or swap!=c["swap"] or not isinstance(off,LoRAStreamOffloader):
            raise RuntimeError("full-size model/explicit H2D plan mismatch")
        name=f"blocks.{c['block']}.mlp.down"
        block=model.blocks[c["block"]]
        layer=LoRALinear(block.mlp.down)
        layer.home=device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c["seed"])
            layer.add("lora",c["rank"],c["rank"],True)
        block.mlp.down=layer
        model.eval()
        b=FamilyBackend(SimpleNamespace(dit=model,driver=driver,wrapped={name:layer}),device=device)
        group=FactorGroup.both(b,[name])
        cfg=SessionConfig(seed=c["seed"],directions=4,reuse=1,
                max_basis_elements=8_000_000,max_response_elements=4_000_000)
        session=(ForgeSession.load(c["resume"],b,group,identity=identity) if c["resume"]
                 else ForgeSession(b,group,identity=identity,config=cfg))
        if session.config!=cfg:
            raise ValueError("resume solver configuration differs")
        report=dict(version=1,scope="full-size synthetic execution only",device=torch.cuda.get_device_name(device),
                    torch=torch.__version__,cuda=torch.version.cuda,precision=c["precision"],swap=swap,
                    pixels=c["pixels"],rank=c["rank"],block=c["block"],cycles=[],
                    copier=type(off.copier).__name__,streamed_blocks=off.S,ring_slots=off.B,
                    load_peak_allocated=torch.cuda.max_memory_allocated(device),
                    load_peak_reserved=torch.cuda.max_memory_reserved(device),allocator_limit=limit)
        def publish(status):
            report["status"]=status
            tmp=output/"qualification.json.tmp"
            tmp.write_text(json.dumps(report,indent=2,sort_keys=True),encoding="utf-8")
            os.replace(tmp,output/"qualification.json")
        publish("running")
        for _ in range(c["cycles"]):
            emit(f"Cycle {session.cycle+1}: checking native prefix parity")
            bank=_bank(b,c,session.cycle)
            # Check a different B candidate on the retained prefix, not just
            # a duplicate evaluation of the capture factor.
            ordinary=group.predictor(b)(session.factor,bank[0])
            edited=session.factor.clone()
            edited[-group.sizes[-1]:]+=.03125
            expected=group.predictor(b)(edited,bank[0])
            with group.prefix_predictor(b,max_cache_bytes=cfg.max_cache_bytes) as p:
                capture=p(session.factor,bank[0])
                reused=p(edited,bank[0])
                if not (torch.equal(ordinary,capture) and torch.equal(expected,reused) and p.prefix.hits==1):
                    raise RuntimeError("full-size native prefix parity failed")
            off.fence_epoch_ring()
            torch.cuda.reset_peak_memory_stats(device)
            transfers=dict(off.transfers)
            t=time.perf_counter()
            result=session.advance(bank[:4],bank[4:10],bank[10:])
            off.fence_epoch_ring()
            row=dict(cycle=session.cycle,accepted=result.accepted,seconds=time.perf_counter()-t,
                     peak_allocated=torch.cuda.max_memory_allocated(device),peak_reserved=torch.cuda.max_memory_reserved(device),
                     transfers={k:v-transfers[k] for k,v in off.transfers.items()},
                     selection=result.selection,confirmation=result.confirmation)
            session.save(checkpoint)
            session.export(export)
            # Verify exact on-disk continuation before another cycle.
            restored=ForgeSession.load(checkpoint,b,group,identity=identity)
            if not torch.equal(restored.factor,session.factor) or restored.used!=session.used:
                raise RuntimeError("full-size resume parity failed")
            session=restored
            report["cycles"].append(row)
            publish("running")
            emit(json.dumps(row,sort_keys=True))
        report["accepted_total"]=session.accepted
        publish("completed")
        return report
    finally:
        if isinstance(off,LoRAStreamOffloader):
            off.retire()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    args=parser.parse_args()
    qualify(json.loads(args.config.read_text(encoding="utf-8-sig")),emit=lambda s:print(s,flush=True))


if __name__=="__main__":
    main()
