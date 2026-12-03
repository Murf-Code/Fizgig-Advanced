"""CPU-only regression tests for the Phase 11 coordinator and first update evidence."""
import copy
import json
from pathlib import Path
import sys
import zipfile

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import phase11_portable_lora as p

def make_sources(tmp_path,n=25):
    for i in range(n):
        (tmp_path/f"item.{i}.png").write_bytes(f"image-{i}".encode())
        (tmp_path/f"item.{i}.txt").write_text(f"caption {i}")
    return tmp_path

def test_deterministic_fresh_selection_and_stage(tmp_path):
    src=tmp_path/"src"; src.mkdir(); make_sources(src)
    excluded={p.sha(src/"item.0.png"),p.sha(src/"item.1.png")}
    rows=p.select_sources(src,excluded)
    assert rows==p.select_sources(src,excluded)
    assert len(rows)==20 and sum(r["role"]=="holdout" for r in rows)==4
    assert not {r["source_sha256"] for r in rows}&excluded
    out=tmp_path/"out"; out.mkdir()
    p.validate_sources(rows,[{"items":[{"source_sha256":x} for x in excluded]}])
    staged=p.stage_sources(out,rows)
    assert len(list(staged.iterdir()))==40 and len(list(src.iterdir()))==50
    assert p.stage_sources(out,rows)==staged
    (Path(rows[0]["source"]).with_suffix(".txt")).write_text("changed")
    with pytest.raises(ValueError,match="identity changed"): p.validate_sources(rows,[])

def test_selection_rejects_duplicate_and_short_pool(tmp_path):
    make_sources(tmp_path,20)
    (tmp_path/"item.1.png").write_bytes((tmp_path/"item.0.png").read_bytes())
    with pytest.raises(ValueError,match="20 distinct"): p.select_sources(tmp_path,set())

def test_cache_hash_overlap_and_extra_cache(tmp_path):
    src=tmp_path/"src"; src.mkdir(); make_sources(src,20)
    rows=p.select_sources(src,set())
    cache=tmp_path/"cache"; cache.mkdir(); (cache/"_fizgig_holdout").mkdir()
    for i,r in enumerate(rows):
        folder=cache/("_fizgig_holdout" if r["role"]=="holdout" else "")
        stem=Path(r["source"]).stem
        (folder/(stem+"_0100x0100_krea2drv.safetensors")).write_bytes(f"latent {i}".encode())
        (folder/(stem+"_krea2drv_te.safetensors")).write_bytes(f"text {i}".encode())
    files=p.cache_inventory(cache,rows,[])
    assert len(files)==40
    h=next(v for k,v in files.items() if not k.endswith("_te.safetensors"))
    with pytest.raises(ValueError,match="latent overlap"): p.cache_inventory(cache,rows,[{"items":[{"latent_sha256":h}]}])
    (cache/"extra.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError,match="unexpected cache"): p.cache_inventory(cache,rows,[])

def fake_trace():
    modules=[f"module-{i}" for i in range(224)]
    return {"completed_updates":32,"modules":modules,"initial_sha256":"init",
            "first_update":{"step":1,"modules":{m:{"frobenius":1.,"coordinates":[[1.]*4]*4} for m in modules}},
            "validation":[{"loss":.1}],
            "steps":[{"step":i+1,"items":[f"item.{i%16}"],"input_sha256":str(i),"loss":.1,"timestep":.5,
                      "seconds":1.,"pixels":1048576,"tokens":4096} for i in range(32)]}

def check(t,ref=None):
    p.check_trace(t,ref,{f"item.{i}" for i in range(16)},{"held"})

def test_valid_matched_trace():
    t=fake_trace(); check(t); check(copy.deepcopy(t),t)

@pytest.mark.parametrize("change",["short","init","noise","timestep","holdout","count","nan","first","tokens"])
def test_bad_trace_fails(change):
    ref=fake_trace(); t=copy.deepcopy(ref)
    if change=="short": t["steps"].pop()
    if change=="init": t["initial_sha256"]="other"
    if change=="noise": t["steps"][1]["input_sha256"]="different"
    if change=="timestep": t["steps"][1]["timestep"]=.75
    if change=="holdout": t["steps"][0]["items"]=["held"]
    if change=="count": t["steps"][0]["items"]=["item.1"]
    if change=="nan": t["steps"][1]["loss"]=float("nan")
    if change=="first": t["first_update"]["modules"].pop("module-0")
    if change=="tokens": t["steps"][1]["tokens"]=513
    with pytest.raises(ValueError): check(t,ref if change!="count" else None)

def test_transfer_and_adapter_hash(tmp_path):
    adapters={name:tmp_path/name for name in p.ARMS}
    for name,path in adapters.items(): path.write_bytes(name.encode())
    scores={name:{"loss":.1,"per_timestep":[.1]*4,"per_image":{str(i):[.1]*4 for i in range(4)}} for name in ("no_adapter",*p.ARMS)}
    for name,path in adapters.items(): scores[name]["adapter_sha256"]=p.sha(path)
    r={"status":"finished","precision":"bf16","raw_sha256":p.RAW_SHA,"snapshot_fingerprint":"snap","scores":scores,"holdout":list(map(str,range(4)))}
    p.check_transfer(r,adapters,"snap")
    bad=copy.deepcopy(r); bad["scores"].pop("refined-int4")
    with pytest.raises(ValueError): p.check_transfer(bad,adapters,"snap")
    adapters["original-int4"].write_bytes(b"changed")
    with pytest.raises(ValueError): p.check_transfer(r,adapters,"snap")

def test_bundle_excludes_private_originals_and_cache(tmp_path):
    for folder in ("selected-images","cache","previews"): (tmp_path/folder).mkdir()
    for name in ("selected-images/private.png","cache/private.json","previews/no_adapter.png","phase11-report.json","run.log","adapter.safetensors"):
        (tmp_path/name).write_bytes(b"data")
    with zipfile.ZipFile(p.bundle(tmp_path)) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={"previews/no_adapter.png","phase11-report.json","run.log"}

def test_first_update_exact_low_rank_norm_and_coordinates():
    from combined_worker import CombinedTrace
    torch.manual_seed(1)
    adapter=torch.nn.Sequential(torch.nn.Linear(7,3,bias=False),torch.nn.Linear(3,9,bias=False))
    trace=CombinedTrace(phase11=True)
    trace.steps=[{}]; trace.targets={"module":adapter}
    with torch.no_grad(): adapter[1].weight.zero_()
    trace.capture_first_update()
    assert trace.first_update is None
    with torch.no_grad(): adapter[1].weight.normal_()
    trace.capture_first_update()
    row=trace.first_update["modules"]["module"]
    full=adapter[1].weight.double()@adapter[0].weight.double()
    assert row["frobenius"]==pytest.approx(float(full.norm()),rel=1e-12)
    i=torch.linspace(0,8,4).long(); j=torch.linspace(0,6,4).long()
    assert torch.allclose(torch.tensor(row["coordinates"],dtype=torch.float64),full[i][:,j],atol=1e-12,rtol=1e-12)
    with torch.no_grad(): adapter[0].weight[0,0]=float("nan")
    with pytest.raises(ValueError,match="nonfinite"): trace.capture_first_update()


@pytest.mark.parametrize("fault",[None,"short","transfer","holdout","worker_failure","preview_crash"])
def test_coordinator_mocked_pipeline(tmp_path,monkeypatch,fault):
    from types import SimpleNamespace
    import compression_suite as suite
    import fixed_refit_q4_confirm as confirm
    from fizgig.families import cache_preflight
    src=tmp_path/"src"; src.mkdir(); make_sources(src,24)
    expanded=tmp_path/"expanded"; expanded.mkdir()
    out=tmp_path/"out"
    raw=tmp_path/"raw"; q4=tmp_path/"q4"; candidate=tmp_path/"candidate"; lp=expanded/"expanded-lock.json"
    vae=tmp_path/"vae"; te=tmp_path/"te"
    for f in (raw,q4,candidate,lp,vae,te): f.write_bytes(f.name.encode())
    for name,f in (("RAW_SHA",raw),("Q4_SHA",q4),("REFINED_SHA",candidate),("LOCK_SHA",lp)):
        monkeypatch.setattr(p,name,p.sha(f))
    monkeypatch.setattr(p,"parent_plans",lambda _:[])
    monkeypatch.setattr(confirm,"inputs",lambda _:({"controls":{"raw":p.RAW_SHA,"q4":p.Q4_SHA},"archive_sha256":p.REFINED_SHA},candidate,{}))
    monkeypatch.setattr(cache_preflight,"scan",lambda *a,**k:{"checked":20,"latents":0,"text":0})
    monkeypatch.setattr(p.subprocess,"check_output",lambda *a,**k:"test-revision")
    a=SimpleNamespace(raw=raw,q4=q4,expanded=expanded,images=src,vae=vae,te=te,out=out,
                      prepare_only=True,reviewed_fresh_originals=False)
    assert p.run(a)==0
    rows=p.read(out/"reviewed-sources.json")["sources"]
    held=[Path(r["source"]).stem for r in rows if r["role"]=="holdout"]
    train=[Path(r["source"]).stem for r in rows if r["role"]=="train"]
    calls=[]
    def val(cmd,key):
        return cmd[cmd.index(key)+1]
    def fake_stream(cmd,log,cwd):
        log.write_text("CPU mock")
        script=Path(cmd[2]).name
        if script=="cache.py":
            stage=val(cmd,"--stage"); calls.append(stage)
            for i,r in enumerate(rows):
                folder=out/"cache"/("_fizgig_holdout" if r["role"]=="holdout" else "")
                folder.mkdir(exist_ok=True)
                stem=Path(r["source"]).stem
                path=folder/(stem+("_0100x0100_krea2drv.safetensors" if stage=="latents" else "_krea2drv_te.safetensors"))
                path.write_bytes(f"{stage} {i}".encode())
        elif script=="combined_worker.py":
            target=Path(val(cmd,"--result")); label=target.parent.name
            calls.append(label)
            assert val(cmd,"--limit")=="32" and "--phase11" in cmd
            if label!="native-int8":
                assert val(cmd,"--speed-mode")==p.MODE and val(cmd,"--archive-sha")== (p.Q4_SHA if label=="original-int4" else p.REFINED_SHA)
                assert "--reference" in cmd
            if fault=="worker_failure" and label=="original-int4": return 1
            trace=fake_trace()
            for i,r in enumerate(trace["steps"]): r["items"]=[train[i%16]]
            if fault=="short" and label=="original-int4": trace["steps"].pop()
            p.write(target.parent/"combined-trace.json",trace)
            wanted=held if fault!="holdout" or label!="original-int4" else [*held[:3],train[0]]
            torch.save({"wanted":wanted,"batches":{k:{"latents":torch.zeros(1)} for k in wanted},
                        "ts":[.125,.375,.625,.875],"seed":42},target.parent/".fizgig_val_adapter.pt")
            adapter=target.parent/"adapter.safetensors"; adapter.write_bytes(label.encode())
            p.write(target,{"status":"finished","completed_updates":32,"optimizer_class":"MuonME",
                            "optimizer_groups":[],"stream":{"mode":"h2d-only"},"final_sha256":p.sha(adapter)})
        elif script=="combined_transfer.py":
            calls.append("transfer")
            if fault=="preview_crash": return 1
            m=p.read(val(cmd,"--manifest")); scores={name:{"loss":.1,"per_timestep":[.1]*4,
                "per_image":{k:[.1]*4 for k in held}} for name in ("no_adapter",*p.ARMS)}
            for name,path in m["adapters"].items(): scores[name]["adapter_sha256"]=p.sha(path)
            if fault=="transfer": scores.pop("refined-int4")
            latent=Path(val(cmd,"--out")).parent/"phase11-preview-latents.pt"; latent.write_bytes(b"mock")
            p.write(val(cmd,"--out"),{"status":"finished","precision":"bf16","raw_sha256":p.RAW_SHA,
                    "snapshot_fingerprint":m["snapshot_fingerprint"],"scores":scores,"holdout":held,
                    "preview_latents_sha256":p.sha(latent)})
        elif script=="phase11_preview_decode.py":
            calls.append("decode")
            folder=Path(val(cmd,"--out")); folder.mkdir()
            for name in ("no_adapter",*p.ARMS): (folder/(name+".png")).write_bytes(b"mock preview")
        else: raise AssertionError(script)
        return 0
    monkeypatch.setattr(suite,"stream",fake_stream)
    a.prepare_only=False; a.reviewed_fresh_originals=True
    if fault is None:
        assert p.run(a)==0
        assert calls==["latents","text",*p.ARMS,"transfer","decode"]
        assert p.read(out/"phase11-report.json")["status"]=="completed"
    else:
        with pytest.raises((RuntimeError,ValueError)): p.run(a)
        assert p.read(out/"phase11-report.json")["status"]=="error"
        assert "decode" not in calls
        if fault not in ("transfer","preview_crash"): assert "refined-int4" not in calls
    with zipfile.ZipFile(out/"phase11-results.zip") as z: assert z.testzip() is None
    with pytest.raises(FileExistsError): p.run(a)

    if fault=="preview_crash":
        import phase11_recover_transfer as recovery
        original_hash=p.sha(out/"phase11-report.json")
        adapter=out/"refined-int4/adapter.safetensors"
        saved=adapter.read_bytes()
        adapter.write_bytes(b"changed")
        with pytest.raises(ValueError,match="identity changed"):
            recovery.evidence(out,vae)
        adapter.write_bytes(saved)
        calls.clear()
        fault=None
        assert recovery.recover(out,vae)==0
        assert calls==["transfer","decode"]
        assert p.sha(out/"phase11-report.json")==original_hash
        dest=next(out.glob("transfer-recovery-*"))
        assert p.read(dest/"phase11-recovery-report.json")["status"]=="completed"
        with zipfile.ZipFile(dest/"phase11-recovery-results.zip") as z:
            assert z.testzip() is None
            assert "native-int8/combined-trace.json" in z.namelist()
            assert not any("selected-images/" in k for k in z.namelist())
