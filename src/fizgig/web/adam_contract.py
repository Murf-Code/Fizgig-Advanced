"""Frozen input identities and strict evidence for the fresh-start Adam experiment."""
import hashlib
import json
import math
import os
import re
from pathlib import Path

MODEL_FLAGS = ("dit","vae","text_encoder","training_adapter","speed_lora","preview_lora",
               "context_lora_path","preview_checkpoint")
SOURCE_EXTS = {".png",".jpg",".jpeg",".webp",".bmp",".tif",".tiff",".gif",".avif",".jxl",".txt",".caption"}


def file_identity(path):
    p=Path(path).resolve()
    before=p.stat()
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            h.update(chunk)
    after=p.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise RuntimeError("Adam input changed during hashing: "+str(p))
    return {"path":str(p),"size":after.st_size,"sha256":h.hexdigest()}


def freeze(folder,models,holdout,recipe=None):
    from importlib.metadata import version
    if version("bitsandbytes")!="0.50.2":
        raise RuntimeError("Adam research requires bitsandbytes 0.50.2")
    folder=Path(folder).resolve()
    files=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SOURCE_EXTS)
    if not files or not holdout:
        raise RuntimeError("Adam research requires frozen dataset and holdout")
    return {"version":1,"folder":str(folder),"sources":[file_identity(p) for p in files],
            "models":{k:file_identity(v) for k,v in sorted(models.items()) if v},
            "holdout":sorted(str(Path(p).resolve()) for p in holdout),
            "recipe":recipe}


def plan_inputs(plan):
    import toml
    cmd=next(s.cmd for s in plan.stages if s.name=="Training")
    models={k:cmd[cmd.index("--"+k)+1] for k in MODEL_FLAGS if "--"+k in cmd}
    holdout_path=toml.loads(plan.dataset_toml).get("general",{}).get("holdout_file")
    text=next((s for p,s in plan.files if holdout_path and Path(p).resolve()==Path(holdout_path).resolve()),None)
    if text is None:
        raise RuntimeError("Adam research requires planned holdout file")
    return models,json.loads(text)["paths"]


# Only comparison-common settings belong here; optimizer/rank/LR are
# independently pinned by ADAM_CASES. Include effective defaults from argparse.
RECIPE_KEYS = ("seed","validation_loss","validation_holdout","validation_images",
               "validation_timesteps","validation_seed","validation_every_steps",
               "validation_groups","validation_picked","validation_early_stop",
               "sample_seed","sample_width","sample_height","sample_steps","sample_cfg_scale",
               "sample_negative","sample_at_first","sample_every_n_epochs","sample_until_epoch",
               "sample_every_n_epochs_after","sample_strengths","sample_reference","sample_image",
               "preview_small_card_cap","speed_lora_strength","preview_lora_strength",
               "training_adapter_strength","context_lora_strength","min_timestep","max_timestep")


def effective_recipe(values):
    """Canonical JSON representation shared by parsed launch and trainer."""
    return json.loads(json.dumps({k:values[k] for k in (*RECIPE_KEYS,"sample_prompts")},
                                 allow_nan=False))


def plan_recipe(plan):
    from fizgig.families.train import setup_parser
    cmd=next(s.cmd for s in plan.stages if s.name=="Training")
    a=vars(setup_parser().parse_args(cmd[2:]))
    path=a["sample_prompts"]
    body=next((s for p,s in plan.files if path and Path(p).resolve()==Path(path).resolve()),None)
    if body is None:
        raise RuntimeError("Adam research requires planned preview prompt file")
    a["sample_prompts"]=[ln.strip() for ln in body.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    a["validation_picked"]=a["validation_pick"]
    a["sample_strengths"]=[float(x) for x in a["sample_strengths"].split(",") if x.strip()]
    return effective_recipe(a)


def validation_digest(validator):
    """Hash the actual retained batches in FixedValidation.run's order."""
    if not validator.ready or set(validator.batches)!=set(validator.wanted):
        raise RuntimeError("Adam validation cache is incomplete")
    h=hashlib.sha256()
    update_batch_digest(h,{"wanted":list(validator.wanted),"seed":validator.seed,
                           "ts":list(validator.ts),"groups":validator.groups,
                           "every_steps":validator.every_steps})
    for key in validator.wanted:
        update_batch_digest(h,{"key":key,"batch":validator.batches[key]})
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode("utf8")).hexdigest()


def update_batch_digest(h,batch):
    """Hash actual cached tensor contents and ordered keys before device transfer."""
    import torch
    def walk(x):
        if torch.is_tensor(x):
            t=x.detach().cpu().contiguous()
            h.update(json.dumps([str(t.dtype),list(t.shape)]).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):
                h.update(str(k).encode());walk(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(str(len(x)).encode())
            for v in x: walk(v)
        elif x is None or isinstance(x,(str,int,float,bool)):
            h.update(json.dumps(x,ensure_ascii=False).encode())
    walk(batch)


def evidence_problem(run,root,expected):
    from PIL import Image
    def positive(x):
        return type(x) in (int,float) and math.isfinite(x) and x>0
    def sha(x):
        return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None
    inp,identity,epochs=run.get("adam_input",[]),run.get("adam_identity",[]),run.get("adam_epoch",[])
    if len(inp)!=1 or len(identity)!=1:
        return "Missing Adam input or optimizer identity"
    a,b=inp[0],identity[0]
    n=a.get("steps_per_epoch")
    prompts=a.get("prompts")
    if (type(n) is not int or n<2 or not a.get("holdout_keys") or not a.get("holdout_paths")
            or len(a["holdout_keys"])!=len(a["holdout_paths"]) or not a.get("buckets")
            or not sha(a.get("training_item_manifest")) or not sha(a.get("frozen_contract"))
            or not isinstance(prompts,list) or not prompts or any(not isinstance(p,str) or not p.strip() for p in prompts)
            or type(a.get("sample_seed")) is not int or a["sample_seed"]<=0
            or b.get("case")!=run["case"] or b.get("recipe",{}).get("id")!=expected
            or b.get("recipe",{}).get("bnb")!="0.50.2" or not sha(b.get("initial_fingerprint"))
            or b.get("optimizer_class")!=("BoundedOptimizer" if expected.endswith("_me") else "Lion" if "lion" in expected else "AdEMAMix")):
        return "Incomplete Adam frozen input or optimizer identity"
    settings=run["settings"]
    if prompts!=[p.strip() for p in settings["SAMPLE_PROMPT"].splitlines() if p.strip()] or a["sample_seed"]!=int(settings["SAMPLE_SEED"]):
        return "Adam previews differ from frozen recipe"
    if [e.get("epoch") for e in epochs]!=[1,2,3] or [e.get("updates") for e in epochs]!=[n,2*n,3*n]:
        return "Missing Adam epoch boundaries"
    for e in epochs:
        peaks=e.get("cuda_peaks_bytes",[])
        if (not positive(e.get("training_seconds")) or not sha(e.get("realized_input_digest"))
                or len(peaks)!=2 or any(type(x) is not int or x<=0 for x in peaks) or peaks[0]>peaks[1]):
            return "Invalid Adam epoch timing, memory or realized input evidence"
    timing=run.get("optimizer_timing",[])
    if [t.get("update") for t in timing]!=list(range(1,3*n+1)):
        return "Incomplete synchronized optimizer timing"
    if any(not positive(t.get("ms")) or type(t.get("allocated_bytes")) is not int
           or type(t.get("reserved_bytes")) is not int or not 0<t["allocated_bytes"]<=t["reserved_bytes"] for t in timing):
        return "Invalid synchronized optimizer timing or memory"
    checks=run.get("adam_validation",[])
    if ([v.get("epoch") for v in checks]!=[0,1,2,3]
            or any(not sha(v.get("digest")) for v in checks)
            or len({v["digest"] for v in checks})!=1):
        return "Missing or changed retained Adam validation input digest"
    validation=run.get("validation",[])
    if ([v.get("step") for v in validation]!=[0,n,2*n,3*n]
            or [v.get("phase") for v in validation]!=["baseline","epoch 1","epoch 2","epoch 3"]
            or any(type(v.get("loss")) not in (int,float) or not math.isfinite(v["loss"]) or v["loss"]<0 for v in validation)):
        return "Missing distinct Adam baseline and epoch validation"
    expected_images={(e,i,a["sample_seed"]+i) for e in range(4) for i in range(len(prompts))}
    found=set()
    for name in run.get("samples",[]):
        p=Path(root)/name
        m=re.fullmatch(re.escape(run["name"])+r"_e(\d+)_(\d+)_(\d{14})_(\d+)\.png",p.name)
        if not m:
            continue
        key=(int(m[1]),int(m[2]),int(m[4]))
        if key in found:
            return "Duplicate Adam preview"
        try:
            with Image.open(p) as im:
                im.load()
                if im.format!="PNG" or im.size!=(512,512):
                    return "Invalid Adam preview format or dimensions"
        except (OSError,ValueError):
            return "Undecodable Adam preview"
        found.add(key)
    if found!=expected_images:
        return "Missing or extra Adam scheduled previews"
    return None
