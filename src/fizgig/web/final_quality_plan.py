"""Queue the existing approved Ferwilder comparison without rebuilding a separate GUI trainer plan."""
import json
from pathlib import Path
import sys
from fizgig.families.launch import LaunchPlan,Stage
from fizgig.web.littlebit_benchmark import sha,read_json

CASE="final-quality"
IMPLEMENTATION="ferwilder-native-preview-v1"
FROZEN=("reviewed-sources.json","panel-selection.json","panel-inventory.json")

def experiment(repo):
    return Path(repo).resolve()/"output_loras/littlebit_comparisons/q4-expanded-v1/final-quality-ferwilder-v1"

def approved(repo,folder):
    out=experiment(repo)
    for name in FROZEN:
        if not (out/name).is_file(): raise ValueError("Prepare and approve the existing Ferwilder panel first: "+str(out/name))
    panel=read_json(out/"panel-selection.json")
    if panel.get("approved") is not True or panel.get("near_duplicates_reviewed") is not True:
        raise ValueError("The Ferwilder sample selection is not approved")
    frozen=read_json(out/"reviewed-sources.json")
    if frozen.get("source_policy")!="development-reuse" or len(frozen.get("sources",[]))!=27 or len(frozen.get("unused",[]))!=3:
        raise ValueError("Expected approved 22/5/3 Ferwilder development-reuse split")
    if any(Path(r["source"]).resolve().parent!=Path(folder).resolve() for r in frozen["sources"]+frozen["unused"]):
        raise ValueError("Choose the same Ferwilder Small dataset used in the approved panel")
    return {n:sha(out/n) for n in FROZEN}

def settings(repo,root,folder,mode,turbo):
    if mode not in ("turbo","raw"): raise ValueError("Unknown preview recipe")
    if mode=="turbo" and (not turbo or not Path(turbo).is_file()):
        raise ValueError("Set Krea 2 Turbo LoRA in Preferences or select guided RAW previews")
    return {"__littlebit_case":CASE,"__littlebit_impl":IMPLEMENTATION,
            "__final_quality_inputs":approved(repo,folder),"__final_quality_preview":mode,
            "__final_quality_turbo":str(Path(turbo).resolve()) if mode=="turbo" else "",
            "LORA_NAME":Path(root).name,"LORA_OUTPUT_DIR":str(Path(root).resolve()),"MAX_TRAIN_EPOCHS":"10"}

def plan(desc,values,folder,repo,resume=False):
    p=LaunchPlan()
    out=Path(values["LORA_OUTPUT_DIR"]).resolve()
    inputs={"LORA_NAME":values["LORA_NAME"],"LORA_OUTPUT_DIR":str(out)}
    try:
        if resume or desc.key!="krea2" or values.get("__littlebit_case")!=CASE or values.get("__littlebit_impl")!=IMPLEMENTATION:
            raise ValueError("Use the fixed Krea2 final quality queue; no ordinary resume")
        expected=settings(repo,out,folder,values.get("__final_quality_preview"),values.get("__final_quality_turbo"))
        if any(values.get(k)!=v for k,v in expected.items()): raise ValueError("Approved input or queue recipe changed; requeue")
        target=experiment(repo)
        if out==target or target in out.parents or out in target.parents: raise ValueError("Queue history folder must be separate from experiment")
        cmd=[sys.executable,"-u",str(Path(repo)/"scripts/research/krea2_littlebit/phase16_final_quality.py"),
             "--images",str(Path(folder).resolve()),"--out",str(target),"--reuse-development-sources",
             "--reviewed-fresh-originals","--continue-completed","--preview-mode",values["__final_quality_preview"],
             "--expected-inputs",json.dumps(values["__final_quality_inputs"],sort_keys=True)]
        if values["__final_quality_turbo"]: cmd+=["--turbo",values["__final_quality_turbo"]]
        p.dirs.append(str(out))
        p.stages.append(Stage("Training",cmd))
        p.console.extend(["[Final quality] 22 train / 5 holdout / 3 visual-only; 10 epochs; 3 matched arms.",
                          "[Final quality] Complete arms may be reused after verification; partial arms are archived and restarted.",
                          "[Final quality] Common RAW BF16, Fizgig native "+values["__final_quality_preview"]+" previews; results: "+str(target/"final-quality-results.zip")])
    except (OSError,ValueError,TypeError,KeyError) as exc: p.problems.append(str(exc))
    return desc,inputs,p

def completion(values,repo,status):
    report=read_json(experiment(repo)/"final-quality-report.json")
    if status=="finished":
        if (not report or report.get("status")!="completed" or report.get("preview_mode")!=values["__final_quality_preview"]
            or report.get("selection_sha256")!=values["__final_quality_inputs"]["reviewed-sources.json"]
            or report.get("prompt_sha256")!=values["__final_quality_inputs"]["panel-selection.json"]
            or report.get("inventory_sha256")!=values["__final_quality_inputs"]["panel-inventory.json"]
            or set(report.get("arms",{}))!={"native-int8","original-int4","refined-int4"}
            or len(report.get("visual",{}).get("images",{}))!=56
            or report.get("visual",{}).get("renderer")!="fizgig.families.train._render_previews"):
            return "failed"
    return status
