"""Real-image Krea 2 fixed-A readout research, using native dataset caches.

Not the production Latent Forge trainer. Selection and confirmation rotate
among training images; the four separately cached validation images are
never used for fitting or acceptance.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import random
import sys
from multiprocessing import Value
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from fizgig.dataset.config import (BlueprintGenerator,ConfigSanitizer,
                                   generate_dataset_group_by_blueprint,load_user_config)
from fizgig.families.registry import get
from fizgig.families.lora import LoRALinear
from fizgig.families.cache import encoder_stamp,vae_stamp
from fizgig.families.sample_prompts import seed_at
from fizgig.families.train import _record_prompts,_record_round,_give_back_holdout
from fizgig.krea2.refined_int4_loader import load_refined_base
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.latent_forge.learning_qualification import loss_mean
from fizgig.training.latent_forge.readout import fit_readout_cycle
from fizgig.training.lora_edit import LossGate
from fizgig.training.numerical_safety import save_finite_safetensors
from fizgig.training import holdout


def split_indices(n, seed, epoch):
    if n<12:
        raise ValueError("Need at least 12 distinct training images after holdout")
    indices=list(range(n))
    random.Random(seed+epoch).shuffle(indices)
    return indices[8:],indices[:4],indices[4:8]


def cached_rows(config, desc, driver, *, held=False):
    user=load_user_config(config["dataset_config"])
    bp=BlueprintGenerator(ConfigSanitizer()).generate(
        user,argparse.Namespace(),architecture=desc.arch_id,holdout_only=held)
    group=generate_dataset_group_by_blueprint(bp.dataset_group,training=True,
             num_timestep_buckets=None,shared_epoch=Value("i",0))
    text_stamp=encoder_stamp(config["te"],strict=True)
    latent_stamp=vae_stamp(config["vae"],strict=True)
    for ds in group.datasets:
        ds.batch_manager.krea2_text_stamp=text_stamp
        ds.batch_manager.krea2_vae_stamp=latent_stamp
    rows={}
    for i in range(len(group)):
        batch=group[i]
        lat=batch["latents"]
        if lat.ndim==5 and lat.shape[2]==1:
            lat=lat.squeeze(2)
        if lat.ndim!=4 or lat.shape[0]!=1 or len(batch["item_keys"])!=1:
            raise ValueError("Readout probe requires plain batch-one image caches")
        key=str(batch["item_keys"][0])
        if key not in rows:
            rows[key]=(lat.cpu(),driver.batch_cond(batch,torch.device("cpu")))
    return sorted(rows.items())


def bank_for(backend, rows, seed, epoch, *, label):
    return [backend.make_case(lat,cond,source_id=f"{label}:{key}",
                 seed=seed+epoch*100003+i,min_t=0.,max_t=1.)
            for i,(key,(lat,cond)) in enumerate(rows)]


def atomic_json(path, report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


@torch.no_grad()
def render(driver, model, layer, factor, vae, encoded, config, epoch):
    out=Path(config["output"])/"sample"
    out.mkdir(parents=True,exist_ok=True)
    _record_round(str(out),config["name"],epoch,config["prompts"])
    b=layer.adapters["lora"][1].weight
    old=b.detach().cpu().clone()
    paths=[]
    try:
        model.offloader.fence_epoch_ring()
        b.copy_(factor)
        ts=datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        for i,cond in enumerate(encoded):
            seed=seed_at(config["sample_seed"],i)
            lat=driver.generate(model,cond,config["width"],config["height"],
                       steps=config["steps"],seed=seed,cfg=1.0)
            model.offloader.fence_epoch_ring()
            image=driver.decode(vae,lat.cpu(),config["width"],config["height"])
            path=out/f"{config['name']}_e{epoch:06d}_{i:02d}_{ts}_{seed}.png"
            paths.extend(driver.save_preview(image,str(path)))
        _record_prompts(str(out),config["name"],epoch,config["prompts"])
    finally:
        model.offloader.fence_epoch_ring()
        b.copy_(old)
    print(f"[sample] epoch {epoch}: {len(paths)} preview(s) -> {out}",flush=True)
    return [str(p) for p in paths]


def export(backend, group, factor, path):
    from fizgig.families.lorafile import family_keys
    name=group.names[0]
    a=backend.read_factor((name,"A"))
    b=group.unpack(factor)[name]
    ka,kb,kal=family_keys(backend.driver.description,name)
    sd={ka:a.contiguous(),kb:b.contiguous(),kal:torch.tensor(float(a.shape[0]))}
    if backend.driver.description.lora.save_fused:
        sd=backend.driver.export_lora_state_dict(sd)
    save_finite_safetensors(sd,str(path),metadata={"ss_training_method":"latent_forge_readout_research"})


@torch.no_grad()
def run(c):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.version.hip is not None:
        raise RuntimeError("Real-data probe requires NVIDIA CUDA with BF16")
    device=torch.device("cuda",torch.cuda.current_device())
    desc=get("krea2")
    driver=desc.load_driver()
    user=load_user_config(c["dataset_config"])
    held=holdout.read((user.get("general") or {}).get("holdout_file"))
    if held.get("paths")!=c["holdout_paths"] or len(held["paths"])!=4:
        raise ValueError("Holdout manifest changed")
    rows=cached_rows(c,desc,driver)
    validation=cached_rows(c,desc,driver,held=True)
    if len(validation)!=4 or set(k for k,_ in rows)&set(k for k,_ in validation):
        raise ValueError("Missing holdout caches or source overlap")
    split_indices(len(rows),c["seed"],0)
    if len(rows)>60:
        raise ValueError("Use a small real-data probe (at most 60 training pictures)")
    output=Path(c["output"])
    report_path=output/"latent-forge-real-report.json"
    if report_path.exists():
        raise FileExistsError("Choose a new comparison output folder")
    report=dict(scope="real images/captions; fixed-A output-head only",status="running",
                config=c,train_sources=[k for k,_ in rows],holdout_sources=[k for k,_ in validation],
                epochs=[])
    atomic_json(report_path,report)
    print(f"[dataset] {len(rows)} training images, {len(validation)} untouched validation images",flush=True)
    te=driver.load_text_encoder(c["te"],device)
    try:
        encoded=driver.encode_text(te,c["prompts"])
    finally:
        driver.unload_text_encoder(te)
        del te
        torch.cuda.empty_cache()
    # Existing low-memory CPU VAE decode; no extra GPU model alongside DiT.
    vae=driver.load_vae(c["vae"],torch.device("cpu"))
    model,swap=load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                         supports_backward=False,send_only=True,research_forward_only=True)
    off=model.offloader
    try:
        layer=LoRALinear(model.last.linear)
        layer.home=device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c["seed"])
            layer.add("lora",c["rank"],c["alpha"],True)
        model.last.linear=layer
        model.eval()
        name="last.linear"
        backend=FamilyBackend(SimpleNamespace(dit=model,driver=driver,wrapped={name:layer}),device=device)
        group=FactorGroup.create(backend,[name])
        original=group.pack(backend)
        factor=original.clone()
        predict=group.predictor(backend)
        # Fixed noise/timestep draws on actual holdout images, four per image.
        hold=[]
        for j in range(4):
            hold.extend(bank_for(backend,validation,42+j*997,0,label=f"holdout{j}"))
        report["baseline_loss"]=loss_mean(predict,factor,hold)
        report["baseline_samples"]=render(driver,model,layer,group.unpack(factor)[name],vae,encoded,c,0)
        atomic_json(report_path,report)
        for epoch in range(1,c["epochs"]+1):
            print(f"Latent Forge real-data epoch {epoch}/{c['epochs']}",flush=True)
            bank=bank_for(backend,rows,c["seed"],epoch,label="train")
            d,s,v=split_indices(len(bank),c["seed"],epoch)
            base=group.unpack(factor)[name]
            result=fit_readout_cycle(backend,name,base,[bank[i] for i in d],
                       [bank[i] for i in s],[bank[i] for i in v],
                       damping=1e-5,radius=16.,gate=LossGate(.002,.10))
            if result.accepted:
                factor=result.factor.reshape(-1).clone()
            row=dict(epoch=epoch,accepted=result.accepted,selection=result.selection,
                     confirmation=result.confirmation,holdout_loss=loss_mean(predict,factor,hold),
                     changed_elements=int(torch.count_nonzero(factor-original)),
                     factor_change_norm=float((factor.double()-original.double()).norm()))
            path=output/f"{c['name']}_e{epoch:06d}.safetensors"
            export(backend,group,factor,path)
            row["checkpoint"]=str(path)
            report["epochs"].append(row)
            atomic_json(report_path,report)
            print(json.dumps(row,sort_keys=True),flush=True)
            row["samples"]=render(driver,model,layer,group.unpack(factor)[name],vae,encoded,c,epoch)
            atomic_json(report_path,report)
        report["status"]="completed"
        atomic_json(report_path,report)
    finally:
        off.retire()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path)
    args=p.parse_args()
    config=json.loads(args.config.read_text(encoding="utf-8-sig"))
    try:
        run(config)
    finally:
        _give_back_holdout(config["dataset_config"])


if __name__=="__main__":
    main()
