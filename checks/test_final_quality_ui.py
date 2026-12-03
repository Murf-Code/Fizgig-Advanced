"""CPU tests of native preview recipe and approved UI queue launch."""
import json
import sys
from pathlib import Path
import pytest
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fizgig_quality_visual as visual
from fizgig.families.registry import get
from fizgig.web import final_quality_plan as fq

def test_actual_family_preview_recipe():
    d=get("krea2")
    cap=lambda w,h,c:(min(w,c),min(h,c))
    turbo=visual.recipe(d,"turbo",True,cap)
    assert (turbo["steps"],turbo["cfg"],turbo["turbo_strength"])==(10,1.0,.7)
    assert turbo["options"]=={"mu":1.15} and turbo["width"]==768
    raw=visual.recipe(d,"raw",True,cap)
    assert (raw["steps"],raw["cfg"],raw["turbo_strength"])==(28,4.5,0.0)
    assert raw["negative"] and raw["width"]==768

def test_approved_queue_and_mutation(tmp_path):
    repo=tmp_path; out=fq.experiment(repo); out.mkdir(parents=True)
    images=tmp_path/"dataset"; images.mkdir()
    frozen={"source_policy":"development-reuse","sources":[{"source":str(images/f"{i}.png")} for i in range(27)],
            "unused":[{"source":str(images/f"{i}.png")} for i in range(27,30)]}
    (out/"reviewed-sources.json").write_text(json.dumps(frozen))
    (out/"panel-selection.json").write_text(json.dumps({"approved":True,"near_duplicates_reviewed":True}))
    (out/"panel-inventory.json").write_text("{}")
    root=tmp_path/"job"
    turbo=tmp_path/"turbo.safetensors";turbo.write_bytes(b"fixture")
    vals=fq.settings(repo,root,images,"turbo",str(turbo))
    _,inputs,p=fq.plan(SimpleNamespace(key="krea2"),vals,images,repo)
    assert not p.problems and len(p.stages)==1 and p.stages[0].name=="Training"
    assert "--continue-completed" in p.stages[0].cmd and "--turbo" in p.stages[0].cmd
    assert json.loads(p.stages[0].cmd[p.stages[0].cmd.index("--expected-inputs")+1])==vals["__final_quality_inputs"]
    assert fq.plan(SimpleNamespace(key="krea2"),vals,images,repo,True)[2].problems
    assert fq.completion(vals,repo,"finished")=="failed"
    (out/"panel-selection.json").write_text(json.dumps({"approved":True,"near_duplicates_reviewed":True,"changed":True}))
    assert fq.plan(SimpleNamespace(key="krea2"),vals,images,repo)[2].problems
    with pytest.raises(ValueError): fq.settings(repo,root,images,"turbo","missing")
