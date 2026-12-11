"""Inference-only locked visual comparison of the three existing arms."""
import json
from pathlib import Path
import sys
import time

from run_latent_forge_real_data import atomic_json,decode_preview,get,load_refined_base,torch
from fizgig.families.lora import FamilyLoRA
from fizgig.training.latent_forge.identity_comparison import ARMS,blind_manifest,scoring_files,sha

@torch.no_grad()
def run(c):
    out=Path(c["output"]); out.mkdir(parents=True,exist_ok=True)
    report_path=out/"identity-report.json"
    if report_path.exists(): raise FileExistsError("Use a new research batch; old results are immutable")
    if c["manifest"]!=blind_manifest() or (c["width"],c["height"],c["steps"],c["cfg"],c["swap"])!=(768,768,32,1.,26):
        raise ValueError("Locked comparison settings changed")
    private=out/"private"; private.mkdir(exist_ok=False)
    images=out/"blind"/"images"; images.mkdir(parents=True,exist_ok=False)
    scoring_files(out,c["manifest"],c["references"])
    atomic_json(private/"unblind-key.json",{"manifest":c["manifest"],"muon":c["muon"],"forge":c["forge"]})
    start=time.perf_counter()
    report=dict(status="running",scope="inference only; not a training benchmark",
                provenance_limit=c["provenance_limit"],provenance_warnings=c.get("provenance_warnings",[]),arms={},completed=0,total=len(c["manifest"]),training_steps=0)
    def save():
        report["elapsed_seconds"]=time.perf_counter()-start
        atomic_json(report_path,report)
    save(); model=None; device=None
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.version.hip is not None:
            raise RuntimeError("This locked test requires NVIDIA CUDA BF16")
        device=torch.device("cuda",torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(device)
        # Hash actual current inputs once, not claimed historical hashes.
        print("[identity] hashing existing adapters and source records",flush=True)
        atomic_json(private/"provenance.json",{"config":c,"sha256":{k:sha(c[k]) for k in ("muon","forge")},
                    "record_sha256":{p:sha(p) for p in c["records"]},
                    "reference_sha256":{p:sha(p) for p in c["references"]}})
        driver=get("krea2").load_driver()
        prompts=list(dict.fromkeys(r["prompt"] for r in c["manifest"]))
        print("[identity] encoding locked prompts once",flush=True)
        te=driver.load_text_encoder(c["te"],device)
        try: encoded=dict(zip(prompts,driver.encode_text(te,prompts)))
        finally:
            driver.unload_text_encoder(te)
            del te
            torch.cuda.empty_cache()
        vae=driver.load_vae(c["vae"],torch.device("cpu"))
        print("[identity] loading one verified Refined INT4 base",flush=True)
        model,swap=load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                       supports_backward=False,send_only=True,research_forward_only=True)
        off=model.offloader
        if swap!=26 or off.S!=28 or off.B!=2:
            raise RuntimeError("Unexpected native stream configuration")
        network=FamilyLoRA(model,driver,device=device)
        model.eval()
        # Load only one frozen adapter at once; no adapter during base arm.
        for arm in ARMS:
            rows=[r for r in c["manifest"] if r["arm"]==arm]
            loaded=False
            try:
                if arm!="base":
                    # Compare loader's parsed inventory with applied inventory;
                    # The conventional checkpoint can cover the whole block map
                    # (Standard) or exactly the main stack (replay). Record actual scope.
                    parsed=network.read_file(c[arm])
                    expected=set(parsed)
                    main={k for k in network.targets if k.startswith("blocks.")}
                    valid=(expected in (main,set(network.targets)) and len(main)==224) if arm=="muon" else expected=={"last.linear"}
                    if not valid or any(v[0]!="lora" for v in parsed.values()):
                        raise RuntimeError(f"{arm}: adapter projection inventory differs from the historical run")
                    if not any(torch.count_nonzero(v[2]).item() for v in parsed.values()):
                        raise RuntimeError(f"{arm}: zero adapter, identity comparison invalid")
                    del parsed
                    n=network.add_file(c[arm],"identity")
                    loaded=True
                    if n!=len(expected):
                        raise RuntimeError(f"{arm}: not all adapter projections loaded")
                    model.eval()
                    report.setdefault("loaded_modules",{})[arm]=n
                    report.setdefault("loaded_module_names",{})[arm]=sorted(expected)
                    save()
                for row in rows:
                    i=row["id"]; started=time.perf_counter()
                    print(f"[identity] sample {report['completed']+1}/{report['total']} ({i})",flush=True)
                    def progress(step,total):
                        if step==0 or (step+1)%8==0 or step+1==total:
                            print(f"[identity] {i}: denoising {step+1}/{total}",flush=True)
                    lat=driver.generate(model,encoded[row["prompt"]],768,768,
                                        steps=32,seed=row["seed"],cfg=1.,on_step=progress)
                    off.fence_epoch_ring()
                    image=decode_preview(driver,vae,lat,768,768,device,emit=lambda m:print("[identity] "+m,flush=True))
                    # Strip metadata and never embed model name or arm in PNG.
                    from PIL import Image
                    if not isinstance(image,Image.Image):
                        raise RuntimeError("Unexpected preview image type")
                    clean=image.convert("RGB")
                    clean.info.clear()
                    clean.save(images/(i+".png"),format="PNG")
                    report["completed"]+=1
                    report["last_sample"]=i
                    report["last_sample_seconds"]=time.perf_counter()-started
                    save()
                report["arms"][arm]=len(rows)
            finally:
                if loaded:
                    off.fence_epoch_ring()
                    network.remove("identity")
                    torch.cuda.empty_cache()
        report["status"]="completed"
    except Exception as exc:
        report["status"]="failed";report["error"]=str(exc)
        raise
    finally:
        try:
            if model is not None:
                report["base_transfers"]=dict(model.offloader.transfers)
                model.offloader.retire()
                report["ring_retired"]=True
        finally:
            if device is not None:
                report["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
                report["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved(device)
            save()
    print("[identity] complete. Open blind/index.html and score before opening private/unblind-key.json.",flush=True)

if __name__=="__main__":
    run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")))
