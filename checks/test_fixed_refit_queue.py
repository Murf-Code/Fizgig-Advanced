"""Accuracy queue integration, compact text cache, report-only bundle."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import zipfile
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from fizgig.dataset import compact_text
from fizgig.web import littlebit_benchmark as lb
from fizgig.web import fixed_refit_plan as plan
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fixed_refit_bank as bank
import fixed_refit_queue as queue


def dataset(tmp_path):
    folder=tmp_path/"photos"; folder.mkdir()
    for i in range(32):
        p=folder/f"img-{i:02d}.png"
        Image.new("RGB",(16,16),(i,i*2,i*3)).save(p)
        p.with_suffix(".txt").write_text(f"caption {i}")
    return folder

def test_snapshot_and_fixed_settings(tmp_path):
    folder=dataset(tmp_path); rows=plan.source_snapshot(folder)
    assert len(rows)==32
    plan.validate_snapshot(folder,rows)
    v=lb.settings(tmp_path/"run",accuracy=True,accuracy_sources=rows)[0]
    assert v["__littlebit_case"]==lb.ACCURACY_CASE and not v["VALIDATION_HOLDOUT"]
    assert v["FAMILY_PRECISION"]=="bf16 (full precision)"
    with pytest.raises(ValueError): lb.settings(tmp_path/"run",accuracy=True,accuracy_sources=rows,combined=True)
    p=Path(rows[0]["source"]).with_suffix(".txt"); p.write_text("changed")
    with pytest.raises(ValueError): plan.validate_snapshot(folder,rows)

def test_accuracy_plan_preserves_cache_stages(tmp_path,monkeypatch):
    folder=dataset(tmp_path); rows=plan.source_snapshot(folder)
    v=lb.settings(tmp_path/"run",accuracy=True,accuracy_sources=rows)[0]
    paths=["raw.safetensors","vae.safetensors","te.safetensors",
           "output_loras/compression-closeout-models/prepare-report.json",
           "output_loras/compression-closeout-models/qh-overlay3.safetensors",
           "output_loras/q4-execution-v2/execution-report.json",
           "output_loras/q4-execution-v2/q4-execution.safetensors"]
    for name in paths:
        p=tmp_path/name; p.parent.mkdir(parents=True,exist_ok=True); p.touch()
    from fizgig.families import launch
    monkeypatch.setattr(launch,"_model",lambda inputs,desc,key:str(tmp_path/("vae.safetensors" if key=="vae" else "te.safetensors")))
    from fizgig.families.launch import LaunchPlan,Stage
    native=LaunchPlan(dataset_toml='[general]\ncaption_extension=".txt"\n[[datasets]]\nimage_directory='+json.dumps(str(folder))+'\ncache_directory='+json.dumps(str(tmp_path/"cache"))+'\n')
    cache=Stage("Cache Preparation",["python","cache.py"])
    native.stages=[cache,Stage("Training",["python","train.py","--family","krea2","--dit",str(tmp_path/"raw.safetensors"),"--dataset_config","dataset.toml"])]
    plan.adjust(SimpleNamespace(key="krea2"),v,native,tmp_path,False,{"models":{}})
    assert not native.problems
    assert native.stages[0] is cache
    assert native.stages[1].cmd[2].endswith("fixed_refit_queue.py")
    assert "--snapshot" in native.stages[1].cmd
    assert "--full" not in native.stages[1].cmd
    assert "--selection-only" in native.stages[1].cmd
    assert len(native.files)==1
    assert lb.settings(tmp_path/"speed",combined=True)[0]["__littlebit_case"]==lb.COMBINED_CASE

def test_native_compacted_text_cache(tmp_path):
    p=tmp_path/"image.png"; p.write_bytes(b"image")
    latent=tmp_path/"latent.safetensors"; save_file({"latent_8x8":torch.randn(16,8,8).bfloat16()},str(latent))
    text=tmp_path/"text.safetensors"
    h=torch.randn(4,2,8).bfloat16(); mask=torch.tensor([True,True,False,False])
    sd,md=compact_text.compact({"cond__hidden_states":h,"cond__attention_mask":mask})
    save_file(sd,str(text),metadata=md)
    item={}
    for key,path in (("source",p),("latent",latent),("text",text)):
        item[key]=str(path); item[key+"_sha256"]=bank.sha(path)
    x,cond=bank.load_inputs(item,"cpu")
    assert x.shape==(1,16,8,8)
    assert torch.equal(cond["hidden_states"][0,:2],h[:2])
    assert torch.count_nonzero(cond["hidden_states"][0,2:])==0
    assert torch.equal(cond["attention_mask"][0],mask)

def test_bundle_excludes_payload(tmp_path):
    (tmp_path/"result.json").write_text("{}")
    (tmp_path/"run.log").write_text("log")
    (tmp_path/"candidate.safetensors").write_bytes(b"large")
    queue.bundle(tmp_path)
    with zipfile.ZipFile(tmp_path/"accuracy-suite-results.zip") as z:
        assert set(z.namelist())=={"result.json","run.log"}

def test_completion_and_no_restart(tmp_path):
    folder=dataset(tmp_path); root=tmp_path/"run"
    v=lb.settings(root,accuracy=True,accuracy_sources=plan.source_snapshot(folder))[0]
    lb.create(root,str(folder),[v])
    assert not lb.precision_queue_problem(v)
    out=Path(v["LORA_OUTPUT_DIR"]); out.mkdir()
    (out/"reviewed-sources.json").write_text("{}")
    assert lb.precision_queue_problem(v)
    assert lb.update(v,"finished")=="failed"
    assert (out/"accuracy-suite-results.zip").is_file()

def test_pilot_fit_source_only(tmp_path,monkeypatch):
    items=[]
    for c,n in (("fit-small",8),("fit-big",32),("sealed",64)):
        p=tmp_path/(c+"-latent.safetensors")
        t=tmp_path/(c+"-text.safetensors")
        save_file({"latent":torch.zeros(1),"latent_image":torch.zeros(16,n,n)},str(p))
        save_file({"cond__attention_mask":torch.ones(4,dtype=torch.bool)},str(t))
        items.append({"cluster":c,"latent":str(p),"text":str(t)})
    frozen={"items":items,"splits":{"fit":["fit-small","fit-big"],"confirmation":["sealed"]}}
    assert bank.pilot_cluster(frozen)=="fit-big"

def test_queue_stops_after_pilot(tmp_path,monkeypatch):
    out=tmp_path/"run"
    hashes={"raw":"r","q4":"q","hybrid":"h"}
    monkeypatch.setattr(queue,"archived_controls",lambda a:(hashes,tmp_path/"q4",tmp_path/"hybrid"))
    monkeypatch.setattr(queue,"manifest",lambda a:tmp_path/"manifest")
    monkeypatch.setattr(queue,"freeze_plan",lambda m,r,p:p.write_text("{}"))
    monkeypatch.setattr(queue.subprocess,"check_output",lambda *a,**kw:"revision")
    calls=[]
    def stream(cmd,log,repo,timeout=None):
        calls.append((Path(cmd[2]).name,timeout))
        assert "--full" not in cmd
        if Path(cmd[2]).name=="fixed_refit_bank.py":
            assert "--pilot" in cmd and cmd[cmd.index("--split")+1]=="fit"
        elif Path(cmd[2]).name=="fixed_refit_pilot.py":
            (out/"pilot.json").write_text(json.dumps({"status":"completed","protocol":"fixed-refit-pilot-v1",
                "controls":hashes,"promotion_allowed":False,"formats":{"q4":{},"hybrid":{}}}))
        else: pytest.fail("pilot must not launch a full screen")
        return 0
    monkeypatch.setattr(queue,"stream",stream)
    queue.run(SimpleNamespace(out=out,repo=tmp_path,raw=tmp_path/"raw",full=False))
    assert calls==[("fixed_refit_bank.py",900),("fixed_refit_pilot.py",1200)]
    assert json.loads((out/"accuracy-suite-report.json").read_text())["outcome"]=="pilot_complete"
    assert (out/"accuracy-suite-results.zip").is_file()

def test_pilot_timeout(tmp_path):
    with pytest.raises(TimeoutError):
        queue.stream([sys.executable,"-c","import time; time.sleep(10)"],tmp_path/"timeout.log",tmp_path,timeout=.2)


@pytest.mark.parametrize("index",[0,2])
def test_capture_allocator_uses_index(monkeypatch,index):
    calls=[]
    monkeypatch.setattr(torch.cuda,"current_device",lambda:index)
    def mem(device):
        assert device==index
        return 10*2**30,12*2**30
    def limit(fraction,device):
        assert isinstance(device,int) and device==index
        calls.append(fraction)
    monkeypatch.setattr(torch.cuda,"mem_get_info",mem)
    monkeypatch.setattr(torch.cuda,"set_per_process_memory_fraction",limit)
    assert bank.configure_capture_device()==torch.device("cuda",index)
    assert calls==[pytest.approx(9.5/12)]


def test_capture_allocator_rejects_low_headroom(monkeypatch):
    monkeypatch.setattr(torch.cuda,"current_device",lambda:0)
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda index:(512*2**20,12*2**30))
    monkeypatch.setattr(torch.cuda,"set_per_process_memory_fraction",lambda *args:pytest.fail("must not change allocator"))
    with pytest.raises(RuntimeError,match="insufficient GPU headroom"):
        bank.configure_capture_device()


def test_scale_screen_stops_before_confirmation(tmp_path,monkeypatch):
    out=tmp_path/"run"
    hashes={"raw":"r","q4":"q","hybrid":"h"}
    monkeypatch.setattr(queue,"archived_controls",lambda a:(hashes,tmp_path/"q4",tmp_path/"hybrid"))
    monkeypatch.setattr(queue,"manifest",lambda a:tmp_path/"manifest")
    monkeypatch.setattr(queue,"freeze_plan",lambda m,r,p:p.write_text("{}"))
    monkeypatch.setattr(queue.subprocess,"check_output",lambda *a,**kw:"revision")
    calls=[]
    def stream(cmd,log,repo,timeout=None):
        script=Path(cmd[2]).name
        calls.append(script)
        if script=="fixed_refit_bank.py":
            assert "--pilot" not in cmd
            assert cmd[cmd.index("--split")+1] in ("fit","selection")
        elif script=="fixed_refit_screen.py":
            assert cmd[3]=="select" and "--code-sweep" not in cmd
            dest=Path(cmd[cmd.index("--out")+1]); dest.mkdir()
            (dest/"selection-lock.json").write_text(json.dumps({"code_sweep":False,
                "formats":{"q4":{"chosen":"scale_only","selection":{}},
                           "hybrid":{"chosen":"scale_only","selection":{}}}}))
        else: pytest.fail("unexpected stage")
        return 0
    monkeypatch.setattr(queue,"stream",stream)
    queue.run(SimpleNamespace(out=out,repo=tmp_path,raw=tmp_path/"raw",full=False,selection_only=True))
    assert calls==["fixed_refit_bank.py","fixed_refit_bank.py","fixed_refit_screen.py"]
    report=json.loads((out/"accuracy-suite-report.json").read_text())
    assert report["status"]=="completed" and report["outcome"]=="scale_selection_complete"
    assert report["confirmation_sealed"] and report["provisional_selection"]
    assert report["promotion_allowed"] is False
    assert not (out/"confirmation").exists()
    assert all(v["seconds"]>=0 for v in report["stages"].values())


def test_fresh_confirmation_queue_no_fit(tmp_path,monkeypatch):
    import fixed_refit_screen as screen
    out=tmp_path/"run"; parent=tmp_path/"parent"
    folder=parent/"code-refinement"; folder.mkdir(parents=True)
    lock=folder/"selection-lock.json"; lock.write_text("{}")
    dev=parent/"capture-plan.json"; dev.write_text("{}")
    hashes={"raw":"r","q4":"q","hybrid":"h"}
    monkeypatch.setattr(queue,"archived_controls",lambda a:(hashes,tmp_path/"q4",tmp_path/"hybrid"))
    monkeypatch.setattr(queue,"manifest",lambda a:tmp_path/"manifest")
    def freeze(m,r,p,confirmation_lock=None):
        assert confirmation_lock==bank.sha(lock)
        p.write_text("{}")
        return {}
    monkeypatch.setattr(queue,"freeze_plan",freeze)
    monkeypatch.setattr(bank,"load_plan",lambda p:{})
    monkeypatch.setattr(screen,"verify_fresh_binding",lambda *a:None)
    monkeypatch.setattr(screen,"verify_locked_files",lambda *a:None)
    monkeypatch.setattr(queue.subprocess,"check_output",lambda *a,**kw:"revision")
    calls=[]
    def stream(cmd,log,repo,timeout=None):
        assert (folder/"fresh-confirmation-started.json").exists()
        script=Path(cmd[2]).name; calls.append(script)
        if script=="fixed_refit_bank.py":
            assert cmd[cmd.index("--split")+1]=="confirmation"
        elif script=="fixed_refit_screen.py":
            assert cmd[3]=="confirm" and "--development-plan" in cmd
            (out/"confirmation.json").write_text(json.dumps({
                "status":"completed","lock_sha256":bank.sha(lock),
                "fresh_source_qualification":True,
                "confirmation_plan_sha256":bank.sha(out/"capture-plan.json"),
                "promotion_allowed":False}))
        else: pytest.fail("unexpected fitting stage")
        return 0
    monkeypatch.setattr(queue,"stream",stream)
    a=SimpleNamespace(out=out,repo=tmp_path,raw=tmp_path/"raw",full=False,
                      confirm_parent=parent,confirm_lock_sha=bank.sha(lock),
                      development_plan_sha=bank.sha(dev))
    queue.run(a)
    assert calls==["fixed_refit_bank.py","fixed_refit_screen.py"]
    report=json.loads((out/"accuracy-suite-report.json").read_text())
    assert report["outcome"]=="fresh_confirmation_complete"
    assert report["status"]=="completed" and not report["promotion_allowed"]
    assert not (out/"fit").exists() and not (out/"selection").exists()
    a.out=tmp_path/"repeat"
    with pytest.raises(FileExistsError): queue.run(a)
    assert len(calls)==2


def test_fresh_confirmation_ui_plan(tmp_path,monkeypatch):
    folder=dataset(tmp_path); rows=plan.source_snapshot(folder,16)
    assert len(rows)==16
    v=lb.settings(tmp_path/"run",accuracy=True,accuracy_sources=rows,accuracy_confirm=True)[0]
    assert v["__littlebit_accuracy_confirm"] is True
    paths=["raw.safetensors","vae.safetensors","te.safetensors",
           "output_loras/compression-closeout-models/prepare-report.json",
           "output_loras/compression-closeout-models/qh-overlay3.safetensors",
           "output_loras/q4-execution-v2/execution-report.json",
           "output_loras/q4-execution-v2/q4-execution.safetensors"]
    for name in paths:
        p=tmp_path/name; p.parent.mkdir(parents=True,exist_ok=True); p.touch()
    parent=tmp_path/"output_loras"/"littlebit_comparisons"/plan.CONFIRM_PARENT/plan.CASE
    lock=parent/"code-refinement"/"selection-lock.json"; lock.parent.mkdir(parents=True)
    lock.write_text("{}")
    dev=parent/"capture-plan.json"; dev.write_text(json.dumps({"items":[{"source_sha256":"historical"}]}))
    monkeypatch.setattr(plan,"CONFIRM_LOCK",bank.sha(lock))
    monkeypatch.setattr(plan,"DEVELOPMENT_PLAN_SHA",bank.sha(dev))
    from fizgig.families import launch
    monkeypatch.setattr(launch,"_model",lambda inputs,desc,key:str(tmp_path/("vae.safetensors" if key=="vae" else "te.safetensors")))
    from fizgig.families.launch import LaunchPlan,Stage
    native=LaunchPlan(dataset_toml='[general]\ncaption_extension=".txt"\n[[datasets]]\nimage_directory='+json.dumps(str(folder))+'\ncache_directory='+json.dumps(str(tmp_path/"cache"))+'\n')
    cache=Stage("Cache Preparation",["python","cache.py"])
    native.stages=[cache,Stage("Training",["python","train.py","--family","krea2","--dit",str(tmp_path/"raw.safetensors"),"--dataset_config","dataset.toml"])]
    plan.adjust(SimpleNamespace(key="krea2"),v,native,tmp_path,False,{"models":{}})
    assert not native.problems
    assert native.stages[0] is cache
    cmd=native.stages[1].cmd
    assert "--confirm-parent" in cmd and "--selection-only" not in cmd
    assert cmd[cmd.index("--confirm-lock-sha")+1]==bank.sha(lock)
