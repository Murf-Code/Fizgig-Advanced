"""CPU mocked Phase 12 pipeline: no models, no GPU."""
import copy
import sys
import zipfile
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import phase12_extended_learning as p
import phase11_portable_lora as shared
import phase12_visual as visual
from test_phase11_portable_lora import make_sources,fake_trace

def test_prompt_contract():
    with pytest.raises(ValueError): visual.validate_prompts(visual.PROMPT_TEMPLATE)
    v=copy.deepcopy(visual.PROMPT_TEMPLATE)
    v["approved"]=True
    v["prompts"]["trained"]="A known training character in a garden"
    visual.validate_prompts(v)
    assert len(visual.keys())==len(set(visual.keys()))==36
    v["prompts"]["trained"]=v["prompts"]["familiar"]
    with pytest.raises(ValueError): visual.validate_prompts(v)

@pytest.mark.parametrize("fault",[None,"short","transfer","holdout","worker_failure","visual_failure"])
def test_phase12_mocked_pipeline(tmp_path,monkeypatch,fault):
    from types import SimpleNamespace
    import compression_suite as suite
    import fixed_refit_q4_confirm as confirm
    from fizgig.families import cache_preflight
    src=tmp_path/"src"; src.mkdir(); make_sources(src,64)
    expanded=tmp_path/"expanded"; expanded.mkdir()
    out=tmp_path/"out"
    raw=tmp_path/"raw"; q4=tmp_path/"q4"; candidate=tmp_path/"candidate"; lp=expanded/"expanded-lock.json"
    vae=tmp_path/"vae"; te=tmp_path/"te"
    for f in (raw,q4,candidate,lp,vae,te): f.write_bytes(f.name.encode())
    for name,f in (("RAW_SHA",raw),("Q4_SHA",q4),("REFINED_SHA",candidate),("LOCK_SHA",lp)):
        monkeypatch.setattr(p,name,p.sha(f))
        monkeypatch.setattr(shared,name,p.sha(f))
    monkeypatch.setattr(p,"parent_plans",lambda _:[])
    monkeypatch.setattr(confirm,"inputs",lambda _:({"controls":{"raw":p.RAW_SHA,"q4":p.Q4_SHA},"archive_sha256":p.REFINED_SHA},candidate,{}))
    monkeypatch.setattr(cache_preflight,"scan",lambda *a,**k:{"checked":60,"latents":0,"text":0})
    monkeypatch.setattr(p.subprocess,"check_output",lambda *a,**k:"test-revision")
    a=SimpleNamespace(raw=raw,q4=q4,expanded=expanded,images=src,vae=vae,te=te,out=out,
                      prepare_only=True,reviewed_fresh_originals=False)
    assert p.run(a)==0
    prompts=copy.deepcopy(visual.PROMPT_TEMPLATE); prompts["approved"]=True; prompts["prompts"]["trained"]="A known training subject in a garden"
    p.write(out/"visual-prompts.json",prompts)
    rows=p.read(out/"reviewed-sources.json")["sources"]
    assert len(rows)==60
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
            assert val(cmd,"--limit")=="250" and "--phase12" in cmd
            if label!="native-int8":
                assert val(cmd,"--speed-mode")==p.MODE and val(cmd,"--archive-sha")== (p.Q4_SHA if label=="original-int4" else p.REFINED_SHA)
                assert "--reference" in cmd
            if fault=="worker_failure" and label=="original-int4": return 1
            trace=fake_trace(); base=trace["steps"]
            trace["steps"]=[{**base[i%32],"step":i+1,"items":[train[i%50]],"input_sha256":str(i)} for i in range(250)]
            trace["completed_updates"]=250
            trace["validation"]=[{"update":i,"loss":.1} for i in (0,50,100,150,200)]
            if fault=="short" and label=="original-int4": trace["steps"].pop()
            p.write(target.parent/"combined-trace.json",trace)
            wanted=held if fault!="holdout" or label!="original-int4" else [*held[:-1],train[0]]
            torch.save({"wanted":wanted,"batches":{k:{"latents":torch.zeros(1)} for k in wanted},
                        "ts":[.125,.375,.625,.875],"seed":42},target.parent/".fizgig_val_adapter.pt")
            adapter=target.parent/"adapter.safetensors"; adapter.write_bytes(label.encode())
            for epoch in (1,3): (target.parent/f"adapter-{epoch:06d}.safetensors").write_bytes(f"{label}:{epoch}".encode())
            p.write(target,{"status":"finished","completed_updates":250,"optimizer_class":"MuonME",
                            "optimizer_groups":[],"stream":{"mode":"h2d-only"},"final_sha256":p.sha(adapter)})
        elif script=="combined_transfer.py":
            calls.append("transfer")
            m=p.read(val(cmd,"--manifest")); scores={name:{"loss":.1,"per_timestep":[.1]*4,
                "per_image":{k:[.1]*4 for k in held}} for name in ("no_adapter",*m["adapters"])}
            for name,path in m["adapters"].items(): scores[name]["adapter_sha256"]=p.sha(path)
            if fault=="transfer": scores.pop("epoch5-refined-int4")
            latent=Path(val(cmd,"--out")).parent/"phase11-preview-latents.pt"; latent.write_bytes(b"mock")
            p.write(val(cmd,"--out"),{"status":"finished","precision":"bf16","raw_sha256":p.RAW_SHA,
                    "snapshot_fingerprint":m["snapshot_fingerprint"],"scores":scores,"holdout":held,
                    "preview_latents_sha256":p.sha(latent)})
        elif script=="phase12_visual.py":
            calls.append("visual")
            if fault=="visual_failure": return 1
            folder=Path(val(cmd,"--out")); folder.mkdir()
            images={}
            for key in visual.keys():
                name=key+".png"; f=folder/name; f.write_bytes(b"mock preview"); images[name]=p.sha(f)
            p.write(folder/"visual-report.json",{"status":"completed","images":images})
        else: raise AssertionError(script)
        return 0
    monkeypatch.setattr(suite,"stream",fake_stream)
    a.prepare_only=False; a.reviewed_fresh_originals=True
    if fault is None:
        assert p.run(a)==0
        assert calls==["latents","text",*p.ARMS,"transfer","visual"]
        assert p.read(out/"phase12-report.json")["status"]=="completed"
    else:
        with pytest.raises((RuntimeError,ValueError)): p.run(a)
        assert p.read(out/"phase12-report.json")["status"]=="error"
        if fault=="visual_failure": assert len(p.read(out/"phase12-report.json")["transfer"])==3
        else: assert "visual" not in calls
        if fault not in ("transfer","visual_failure"): assert "refined-int4" not in calls
    with zipfile.ZipFile(out/"phase12-results.zip") as z: assert z.testzip() is None
    with pytest.raises(FileExistsError): p.run(a)

