"""Exploratory cumulative supervised-A readout; native forward-only execution.

A is learned once on discovery, then fixed. Four predeclared cycles use fresh
noise draws but the same development image partitions; repeated confirmation
is exploratory, not independent evidence of generalization. Final holdout is
opened for paired scoring only after the endpoint is locked.
"""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from run_latent_forge_real_data import (
    atomic_json, cached_rows, get, holdout, load_user_config, load_refined_base,
    LoRALinear, FamilyBackend, FactorGroup, export, render, _give_back_holdout, torch)
from run_latent_forge_capacity import (
    NAME, AKEY, fingerprint, split_sources, make_bank, case_record, capture,
    project, per_case_stats, aggregate, native_metrics)
from fizgig.training.latent_forge.head_capacity import supervised_basis
from fizgig.training.latent_forge.accumulation import source_summary, provisional_gate, next_radius
from fizgig.training.val_loss import fixed_timesteps

CYCLES=4


def compare(backend, bank, before, after):
    cases=[]
    for i,(key,case) in enumerate(bank):
        if i%4==0:
            print(f"[accumulation] paired native scoring {i+1}/{len(bank)}",flush=True)
        p=backend.predict(case,target_name=NAME,candidate=before)
        q=p if torch.equal(before,after) else backend.predict(case,target_name=NAME,candidate=after)
        cases.append(dict(source=key,seed=case.seed,t=case.state["t"].tolist(),
                          **native_metrics(p,q,case.target)))
    return dict(**source_summary(cases),cases=cases)


def collect(backend, layer, bank, a, b, device, scale):
    records=[]
    for i,(key,case) in enumerate(bank):
        if i%4==0:
            print(f"[accumulation] native statistics {i+1}/{len(bank)}",flush=True)
        h,p=capture(backend,layer,case,{NAME:b})
        q=project(h,a,p,device,scale)
        records.append((key,case,per_case_stats(q,p,case)))
    return aggregate(records)


def final_bank(backend, rows, seed):
    return [(key,backend.make_case(lat,cond,source_id=key,
              seed=seed*1000003+j*1009+i,min_t=t,max_t=t))
            for j,(key,(lat,cond)) in enumerate(rows)
            for i,t in enumerate(fixed_timesteps(4))]


@torch.no_grad()
def run(c):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.version.hip is not None:
        raise RuntimeError("Accumulation experiment requires NVIDIA CUDA BF16")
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
    splits=split_sources(rows,c["seed"])
    output=Path(c["output"])
    path=output/"latent-forge-accumulation-report.json"
    if path.exists():
        raise FileExistsError("Choose a new accumulation output folder")
    report=dict(status="running",scope="exploratory fixed supervised-A head; no optimizer or backward",
        config=c, splits={k:[x[0] for x in v] for k,v in splits.items()},
        holdout_sources=[x[0] for x in validation],cycles=[],accepted_count=0,
        policy=dict(cycles=CYCLES,min_gain=.0001,max_source_regression=.01,
                    required_positive_fraction=2/3,initial_radius=.25,
                    relative_damping=1e-5,confirmation_looks=CYCLES,
                    confirmation_reuses_sources=True))
    start=time.perf_counter()
    def save():
        report["elapsed_seconds"]=time.perf_counter()-start
        atomic_json(path,report)
    save()
    model=None
    try:
        # Encode ahead of loading the DiT so the two models never compete for VRAM.
        print("[accumulation] encoding three fixed endpoint prompts",flush=True)
        te=driver.load_text_encoder(c["te"],device)
        try:
            encoded=driver.encode_text(te,c["prompts"])
        finally:
            driver.unload_text_encoder(te)
            del te
            torch.cuda.empty_cache()
        print("[accumulation] loading Refined INT4 H2D-only model",flush=True)
        model,_=load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                                 supports_backward=False,send_only=True,research_forward_only=True)
        layer=LoRALinear(model.last.linear)
        layer.home=device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c["seed"])
            layer.add("lora",c["rank"],c["alpha"],True)
        model.last.linear=layer
        model.eval()
        backend=FamilyBackend(SimpleNamespace(dit=model,driver=driver,wrapped={NAME:layer}),device=device)
        group=FactorGroup.create(backend,[NAME])
        a0=backend.read_factor(AKEY)
        zero=backend.read_factor(NAME)
        if torch.count_nonzero(zero):
            raise ValueError("expected zero starting B")
        b=zero.clone()
        scale=layer.scales["lora"]
        basis_bank=make_bank(backend,splits["discovery"],c["seed"]+100,draws=2)
        report["basis_manifest"]=[case_record(k,x) for k,x in basis_bank]
        cross=torch.zeros(a0.shape[1],zero.shape[0],dtype=torch.float64)
        for i,(key,case) in enumerate(basis_bank):
            print(f"[accumulation] supervised basis discovery {i+1}/{len(basis_bank)}",flush=True)
            h,p=capture(backend,layer,case)
            x=h[:,:p.shape[1]].reshape(-1,a0.shape[1]).double()
            e=(case.target.double()-p.double()).reshape(-1,zero.shape[0])
            cross.addmm_(x.T,e,alpha=case.loss_weight/e.numel())
        a=supervised_basis(cross,a0)
        # Isolated session: fixed A is installed once. Keep FP32 trainable
        # factor storage to preserve the previously qualified native BF16 path.
        layer.adapters["lora"][0].weight.copy_(a)
        report["basis_sha256"]=fingerprint(a)
        # Fixed development monitor: fresh draws, same confirmation sources.
        # Never used in acceptance or adaptation.
        monitor=make_bank(backend,splits["confirmation"],c["seed"]+900,draws=2)
        report["monitor_manifest"]=[case_record(k,x) for k,x in monitor]
        report["monitor_baseline"]=compare(backend,monitor,zero,zero)
        radius=.25
        save()
        learning_started=time.perf_counter()
        for cycle in range(1,CYCLES+1):
            print(f"[accumulation] cycle {cycle}/{CYCLES}, response radius={radius:.4f}",flush=True)
            banks={k:make_bank(backend,v,c["seed"]+100+10*(cycle-1)+i,draws=2)
                   for i,(k,v) in enumerate(splits.items())}
            # Discovery and selection determine the proposed increment only.
            d=collect(backend,layer,banks["discovery"],a,b,device,scale)
            s=collect(backend,layer,banks["selection"],a,b,device,scale)
            direction,diag=d.solve()
            direction,clip=d.bounded(direction,residual_fraction=radius/2)
            fraction,grid=s.choose_fraction(direction,max_fraction=2.)
            candidate=(b.double()+fraction*direction).to(b.dtype)
            delta=candidate.double()-b.double()
            predicted=s.gain(delta)
            row=dict(cycle=cycle,radius=radius,clip_fraction=clip,fraction=fraction,
                     candidate_grid=grid,diagnostics=diag,predicted_selection_gain=predicted,
                     accepted=False,selection=None,confirmation=None,
                     manifest=[dict(split=k,**case_record(key,case))
                               for k,bank in banks.items() for key,case in bank])
            if not torch.equal(candidate,b) and torch.isfinite(candidate).all():
                selection=compare(backend,banks["selection"],b,candidate)
                row["selection"]=dict(**provisional_gate(selection["cases"]),cases=selection["cases"])
                if row["selection"]["passed"]:
                    # One locked candidate only; no fallback search after opening confirmation.
                    confirm=compare(backend,banks["confirmation"],b,candidate)
                    row["confirmation"]=dict(**provisional_gate(confirm["cases"]),cases=confirm["cases"])
                    if row["confirmation"]["passed"]:
                        b=candidate.clone()
                        row["accepted"]=True
                        report["accepted_count"]+=1
                radius=next_radius(radius,predicted,selection["relative_gain"],clip<1.)
            else:
                row["reason"]="native factor no-op or nonfinite proposal"
                radius=next_radius(radius,predicted,0.,False)
            row["next_radius"]=radius
            row["factor_sha256"]=fingerprint(b)
            row["effective_update_norm"]=float((b.double()@a.double()).norm()*abs(scale))
            row["changed_elements"]=int(torch.count_nonzero(b))
            if row["accepted"]:
                checkpoint=output/f"{c['name']}_cycle{cycle:02d}.safetensors"
                export(backend,group,b.reshape(-1),checkpoint)
                row["checkpoint"]=str(checkpoint)
                row["monitor"]=compare(backend,monitor,zero,b)
            else:
                row["monitor"]=report["cycles"][-1]["monitor"] if report["cycles"] else report["monitor_baseline"]
            report["cycles"].append(row)
            save()
            print(f"[accumulation] cycle {cycle} accepted={row['accepted']}; cumulative accepted={report['accepted_count']}; monitor gain={row['monitor']['relative_gain']*100:.5f}%",flush=True)
        report["learning_elapsed_seconds"]=time.perf_counter()-learning_started
        if not torch.equal(backend.read_factor(AKEY),a) or not torch.equal(backend.read_factor(NAME),zero):
            raise RuntimeError("Unexpected native factor mutation outside transaction")
        # Lock endpoint before making or scoring external holdout challenges.
        report["locked_endpoint_sha256"]=fingerprint({"A":a,"B":b})
        report["endpoint_locked"]=True
        save()
        hold=final_bank(backend,validation,c["seed"])
        report["holdout_manifest"]=[case_record(k,x) for k,x in hold]
        report["final_holdout"]=compare(backend,hold,zero,b)
        save()
        if report["accepted_count"]:
            checkpoint=output/f"{c['name']}_final.safetensors"
            export(backend,group,b.reshape(-1),checkpoint)
            report["final_checkpoint"]=str(checkpoint)
        # Only baseline and changed endpoint previews; no repeated epoch samples.
        vae=driver.load_vae(c["vae"],torch.device("cpu"))
        report["baseline_samples"]=render(driver,model,layer,zero,vae,encoded,c,0)
        save()
        if torch.equal(b,zero):
            report["final_samples"]=report["baseline_samples"]
            report["final_samples_reused"]=True
        else:
            report["final_samples"]=render(driver,model,layer,b,vae,encoded,c,CYCLES)
        report["status"]="completed"
    except Exception as exc:
        report["status"]="failed"
        report["error"]=str(exc)
        save()
        raise
    finally:
        if model is not None:
            model.offloader.retire()
        report["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
        report["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved(device)
        save()
    print("[accumulation] completed; inspect endpoint holdout and samples",flush=True)


if __name__=="__main__":
    config=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    try:
        run(config)
    finally:
        _give_back_holdout(config["dataset_config"])
