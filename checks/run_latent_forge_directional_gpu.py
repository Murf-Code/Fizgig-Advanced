"""Real cached-image CUDA qualification of directional internal LoRA execution.

Eight development cases, one explicit packed model load, one rank-one planted
edit. No character learning, no held-out forwards, no denoising previews.
The random direction is a numerical fixture, NOT an identity direction.
"""
import json
from pathlib import Path
import sys
import time

from run_latent_forge_real_data import (
    atomic_json, cached_rows, get, holdout, load_user_config, load_refined_base,
    FamilyBackend, _give_back_holdout, torch)
from run_latent_forge_capacity import make_bank, case_record, fingerprint, rms, split_sources
from fizgig.families.lora import FamilyLoRA
from fizgig.krea2.latent_forge_directional import effective_transpose_action, profile_case
from fizgig.training.latent_forge.directional import directional_factors
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.latent_forge.session import ForgeSession
from safetensors.torch import save_file

BLOCK=24
SITE=f"blocks.{BLOCK}.mlp.down"
STRENGTH=.5
CASES=8


def response_metrics(baseline,repeat,hooked,edited,cached,reloaded=None):
    base=baseline.double()
    noise=rms(repeat.double()-base)
    signal=rms(hooked.double()-base)
    error=rms(edited.double()-hooked.double())
    prefix=rms(cached.double()-edited.double())
    floor=max(1e-6,2*noise)
    result=dict(repeat_rms=noise,hook_response_rms=signal,adapter_response_rms=rms(edited.double()-base),
                hook_adapter_error_rms=error,prefix_error_rms=prefix,
                response_relative_error=error/max(signal,1e-30),repeat_floor=floor,
                passed=signal>max(1e-5,10*floor) and error<=.5*signal and prefix<=floor)
    if reloaded is not None:
        reload_error=rms(reloaded.double()-edited.double())
        result["reload_error_rms"]=reload_error
        result["passed"]=result["passed"] and reload_error<=max(floor,.25*signal)
    return result


@torch.no_grad()
def run(c):
    output=Path(c["output"])
    output.mkdir(parents=True,exist_ok=True)
    path=output/"latent-forge-directional-report.json"
    if path.exists():
        raise FileExistsError("Choose a new directional qualification folder")
    start=time.perf_counter()
    report=dict(status="running",scope="native directional execution and profiling only",
                config=c,site=SITE,strength=STRENGTH,cases=[],external_holdout_scored=False,
                training_commits=0,previews=0)
    def save():
        report["elapsed_seconds"]=time.perf_counter()-start
        atomic_json(path,report)
    save()
    model=None
    device=None
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.version.hip is not None:
            raise RuntimeError("Directional qualification requires NVIDIA CUDA BF16")
        device=torch.device("cuda",torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(device)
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
        del validation
        discovery=split_sources(rows,c["seed"])["discovery"]
        if len(discovery)<CASES:
            raise ValueError("Need at least eight discovery sources")
        print("[directional] loading one Refined INT4 model; H2D-only swap",flush=True)
        model,swap=load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                                     supports_backward=False,send_only=True,research_forward_only=True)
        off=model.offloader
        if len(model.blocks)!=28 or swap!=26 or off.S!=28 or off.B!=2:
            raise RuntimeError("Expected explicit 28-block/two-slot stream")
        base=model.get_submodule(SITE)
        # Resolve the CPU master by module identity, never read a live GPU ring slot.
        modules=off._modules(BLOCK)
        idx=next(i for i,m in enumerate(modules) if m is base)
        payload=off.cpu_master[BLOCK][idx].detach()
        spec=base._refined_int4_spec
        report["packed_payload_sha256"]=fingerprint(payload)
        initial_transfers=dict(off.transfers)
        u=torch.randn(base.out_features,1,generator=torch.Generator().manual_seed(c["seed"]+31),
                      dtype=torch.float64)
        u/=u.norm()
        print("[directional] CPU chunked effective-weight contraction",flush=True)
        a,b=directional_factors(u,torch.tensor([STRENGTH],dtype=torch.float64),
            lambda q:effective_transpose_action(payload,spec,q,chunk_rows=64))
        # Use the real family loader for export/reload. Its wrappers retain the
        # original projection objects referenced by the already-prepared ring.
        network=FamilyLoRA(model,driver,device=device)
        layer=network.wrapped[SITE]
        if layer.base is not base or off._modules(BLOCK)[idx] is not base:
            raise RuntimeError("Adapter wrapping changed streamed base identity")
        layer.add("lora",1,1.,True)
        model.eval()
        backend=FamilyBackend(network,device=device)
        group=FactorGroup.both(backend,[SITE])
        original=group.pack(backend)
        candidate=torch.cat((a.flatten(),b.flatten())).to(group.dtype)
        session=ForgeSession(backend,group,identity="native-directional-planted-edit")
        session.factor=candidate.clone()
        export_path=output/"directional-planted-edit.safetensors"
        session.export(export_path)
        report["adapter"]=str(export_path)
        bank=make_bank(backend,discovery[:CASES],c["seed"],draws=1)
        report["manifest"]=[case_record(k,x) for k,x in bank]
        save()
        # Random numerical fixture only. Profile every write from the
        # unedited native forward; summaries are compact FP32 CPU tensors.
        summaries={}
        records=[]
        gpu_u=u.to(device,dtype=torch.float32)
        def output_projection(_module,_args,out):
            # Evaluate the reference projector in FP32, not autocast BF16.
            # This is a numerical reference, not a bitwise-equivalent kernel.
            with torch.autocast(device_type=out.device.type,enabled=False):
                centered=out.float()
                if base.bias is not None:
                    centered=centered-base.bias.to(out.dtype).float()
                delta=(centered@gpu_u)@gpu_u.T
                return (out.float()+STRENGTH*delta).to(out.dtype)
        for i,(key,case) in enumerate(bank):
            print(f"[directional] case {i+1}/{CASES}: profile, repeat, hook, LoRA, prefix",flush=True)
            baseline,profile=profile_case(backend,case)
            if len(profile)!=56:
                raise RuntimeError("Expected 56 pre-gate projection sites")
            for site,regions in profile.items():
                for region,stats in regions.items():
                    summaries[f"{i:02d}.{site}.{region}.mean"]=stats["mean"].contiguous()
            repeat=backend.predict(case)
            handle=layer.register_forward_hook(output_projection)
            try:
                hooked=backend.predict(case)
            finally:
                handle.remove()
            edited=group.predictor(backend)(candidate,case)
            with group.prefix_predictor(backend) as predict:
                capture=predict(original,case)
                cached=predict(candidate,case)
                if predict.prefix.hits!=1:
                    raise RuntimeError("Expected one internal prefix cache hit")
            if not torch.equal(group.pack(backend),original):
                raise RuntimeError("Factor transaction did not restore baseline")
            metrics=response_metrics(baseline,repeat,hooked,edited,cached)
            metrics.update(source=key,seed=case.seed,t=case.state["t"].tolist(),
                profile_sites=len(profile),profile_summary_bytes=sum(s["mean"].numel()*s["mean"].element_size() for regions in profile.values() for s in regions.values()),profile_regions={site:{r:{"rms":s["rms"],"tokens":s["tokens"]}
                  for r,s in regions.items()} for site,regions in profile.items()},
                prefix_capture_error_rms=rms(capture.double()-baseline.double()))
            metrics["passed"]=metrics["passed"] and metrics["prefix_capture_error_rms"]<=metrics["repeat_floor"]
            report["cases"].append(metrics)
            records.append((case,baseline,repeat,hooked,edited,cached))
            save()
        save_file(summaries,str(output/"directional-profile.safetensors"))
        report["profile_summary_bytes"]=sum(t.numel()*t.element_size() for t in summaries.values())
        report["profile_summary_file"]="directional-profile.safetensors"
        save()
        print("[directional] reload through ordinary frozen family adapter loader",flush=True)
        if network.add_file(str(export_path),"directional-reload")!=1:
            raise RuntimeError("Export did not reload exactly one projection")
        model.eval()
        layer.scales["lora"]=0.
        try:
            for i,(case,baseline,repeat,hooked,edited,cached) in enumerate(records):
                print(f"[directional] frozen reload {i+1}/{CASES}",flush=True)
                reloaded=backend.predict(case)
                m=response_metrics(baseline,repeat,hooked,edited,cached,reloaded)
                report["cases"][i]["reload_error_rms"]=m["reload_error_rms"]
                report["cases"][i]["passed"] &= m["passed"]
                save()
        finally:
            network.remove("directional-reload")
            layer.scales["lora"]=1.
        report["base_transfers"]={k:int(v-initial_transfers[k]) for k,v in off.transfers.items()}
        report["packed_payload_unchanged"]=fingerprint(payload)==report["packed_payload_sha256"]
        report["factors_restored"]=torch.equal(group.pack(backend),original)
        if (not all(x["passed"] for x in report["cases"]) or report["base_transfers"]["d2h_bytes"]!=0
                or not report["packed_payload_unchanged"] or not report["factors_restored"]):
            raise RuntimeError("Directional native qualification failed; inspect per-case parity and transfer report")
        report["status"]="completed"
    except Exception as exc:
        report["status"]="failed"
        report["error"]=str(exc)
        save()
        raise
    finally:
        try:
            if model is not None:
                report["stream_transfers_total"]=dict(model.offloader.transfers)
                model.offloader.retire()
                report["ring_retired"]=True
        finally:
            if device is not None:
                report["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
                report["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved(device)
            save()
    print("[directional] completed; planted numerical edit only, no character training or previews",flush=True)


if __name__=="__main__":
    c=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    try:
        run(c)
    finally:
        _give_back_holdout(c["dataset_config"])
