"""Research-only queue adapter. No changes to the compression speed suite."""
import hashlib
import json
from pathlib import Path
import tomllib

COUNT=32
CASE="compression-accuracy"
IMPLEMENTATION="compression-accuracy-v1"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def source_snapshot(folder):
    """User attests independence; hash and bind exact representatives/captions."""
    from fizgig.dataset.image_dataset import glob_images
    folder=Path(folder).resolve()
    paths=[Path(p).resolve() for p in glob_images(str(folder),caption_extension=".txt")]
    paths=[p for p in paths if p.parent==folder]
    if len(paths)<COUNT:
        raise ValueError("Accuracy test needs at least 32 reviewed, captioned original images in one folder.")
    # Deterministic bounded subset, independent of source timestamps.
    paths=sorted(paths,key=lambda p:hashlib.sha256(("qh-refit-ui-v1:"+p.name).encode()).digest())[:COUNT]
    if len({p.stem.casefold() for p in paths})!=COUNT:
        raise ValueError("Duplicate cache stems in accuracy dataset.")
    rows=[{"source":str(p),"source_sha256":digest(p),
           "caption_sha256":digest(p.with_suffix(".txt"))} for p in paths]
    if len({r["source_sha256"] for r in rows})!=COUNT:
        raise ValueError("Exact duplicate source images; review dataset before requeueing.")
    return rows


def validate_snapshot(folder,rows):
    if not isinstance(rows,list) or len(rows)!=COUNT or source_snapshot(folder)!=rows:
        raise ValueError("Reviewed accuracy sources or captions changed; review and requeue.")


def adjust(desc,values,plan,repo,resume,inputs):
    from fizgig.web import littlebit_benchmark as lb
    from fizgig.families import launch
    try:
        if resume or desc.key!="krea2" or values.get("__littlebit_case")!=CASE or not inputs:
            raise ValueError("Accuracy queue is a fresh Krea2-only research test.")
        out=Path(values["LORA_OUTPUT_DIR"]).resolve()
        rows=values.get("__littlebit_accuracy_sources")
        fixed=lb.settings(out.parent,accuracy=True,accuracy_sources=rows)[0]
        if any(values.get(k)!=v for k,v in fixed.items()):
            raise ValueError("Accuracy settings changed; requeue.")
        if out.name!=CASE or out.parent.name+"-"+CASE!=values["LORA_NAME"]:
            raise ValueError("Unexpected accuracy output identity.")
        ds=tomllib.loads(plan.dataset_toml)
        general=ds.get("general",{})
        sets=ds.get("datasets",[])
        if (len(sets)!=1 or general.get("holdout_file") or general.get("caption_extension")!=".txt"
            or any(general.get(k) or sets[0].get(k) for k in ("control_directory","extra_reference_directory",
                 "caption_replace","tag_shuffle","tag_dropout","caption_dropout","caption_variants","caption_variant_cap"))
            or not sets[0].get("cache_directory")):
            raise ValueError("Use one plain still-image folder with ordinary .txt captions and cache directory.")
        folder=Path(sets[0]["image_directory"]).resolve()
        validate_snapshot(folder,rows)
        stages=[s for s in plan.stages if s.name=="Training"]
        if len(stages)!=1 or any(s.name not in ("Cache Preparation","Text Encoder Caching","Training") for s in plan.stages):
            raise ValueError("Unexpected native stage in accuracy queue.")
        stage=stages[0]; cmd=list(stage.cmd)
        if lb.arg(cmd,"--family")!="krea2" or "--resume" in cmd or "--finetune" in cmd:
            raise ValueError("Unexpected native training configuration.")
        raw=Path(lb.arg(cmd,"--dit")).resolve()
        repo=Path(repo).resolve()
        base=repo/"output_loras"
        prepared=base/"compression-closeout-models"/"prepare-report.json"
        execution=base/"q4-execution-v2"/"execution-report.json"
        q4=execution.parent/"q4-execution.safetensors"
        hybrid=prepared.parent/"qh-overlay3.safetensors"
        vae=Path(launch._model(inputs,desc,"vae"))
        te=Path(launch._model(inputs,desc,"text_encoder"))
        for p in (raw,prepared,execution,q4,hybrid,vae,te):
            if not p.is_file(): raise ValueError("Required saved model/cache source missing: "+str(p))
        snapshot=out/"reviewed-sources.json"
        plan.files.append((str(snapshot),json.dumps({"source_clusters_reviewed":True,"sources":rows},indent=2)))
        stage.cmd=[cmd[0],"-u",str(repo/"scripts/research/krea2_littlebit/fixed_refit_queue.py"),
                   "--repo",str(repo),"--raw",str(raw),"--prepared",str(prepared),
                   "--execution",str(execution),"--dataset",lb.arg(cmd,"--dataset_config"),
                   "--snapshot",str(snapshot),"--vae",str(vae),"--te",str(te),"--out",str(out),"--selection-only"]
        plan.console.append("[Q4 + Hybrid Accuracy] SCALE SCREEN: 64 fit + 32 selection teacher captures; 12 projections per format, up to 30 scale iterations. Fixed codes and mask. Stops before code sweep and confirmation. Use fresh reviewed originals, not the pilot dataset. Existing models unchanged. Results: accuracy-suite-results.zip.")
    except (OSError,ValueError,TypeError,KeyError) as e:
        plan.problems.append(str(e))
    return plan
