"""Synthetic CPU tests of frozen-bank and locked-screen orchestration."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fixed_refit_bank as bank
import fixed_refit_screen as screen
import fixed_refit_code_continue as continuation
import fixed_format_refit as core
import native_codec as nc
import q4_execution as ex
import qh_overlay_runtime as ov

def test_source_split_and_plan_tamper(tmp_path):
    clusters=[f"source-{i}" for i in range(32)]
    split=bank.split_clusters(clusters)
    assert [len(split[k]) for k in bank.SPLITS]==[16,8,8]
    assert split==bank.split_clusters(list(reversed(clusters)))
    assert len(set(sum(split.values(),[])))==32
    with pytest.raises(ValueError): bank.split_clusters(clusters[:-1])
    with pytest.raises(ValueError): bank.split_clusters(clusters+[clusters[0]])
    raw=tmp_path/"raw"; raw.write_bytes(b"raw")
    manifest=tmp_path/"manifest.json"
    rows=[]
    for c in clusters:
        row={"cluster":c}
        for k in ("source","latent","text"):
            p=tmp_path/(c+"-"+k); p.write_text(c+k); row[k]=p.name
        rows.append(row)
    manifest.write_text(json.dumps({"source_clusters_reviewed":True,"items":rows}))
    plan=tmp_path/"plan.json"
    bank.freeze_plan(manifest,raw,plan)
    d=bank.load_plan(plan); assert d["splits"]==split
    d["splits"]["fit"][0]=d["splits"]["confirmation"][0]
    plan.write_text(json.dumps(d))
    with pytest.raises(ValueError): bank.load_plan(plan)

def test_observer_only_replay(monkeypatch):
    key="projection.weight"
    monkeypatch.setattr(bank,"KEYS",(key,))
    model=torch.nn.Module()
    model.projection=torch.nn.Linear(64,32,bias=False).bfloat16().requires_grad_(False)
    model.config=SimpleNamespace(patch=2)
    driver=SimpleNamespace(_text=lambda cond,device:(None,torch.tensor([[True,False]])))
    o=bank.Observer(model)
    o.start(driver,model,torch.zeros((1,16,8,8)),{})
    x=torch.randn(1,256,64).bfloat16().requires_grad_()
    model.projection(x).sum().backward()
    assert not o.values
    x.grad=None
    with o.scope():
        y=model.projection(x)
        y.backward(torch.ones_like(y))
    vals=o.finish()
    assert torch.equal(vals[key+".x"],x.detach().reshape(-1,64)[o.layout[0]])
    assert torch.equal(vals[key+".dy"],torch.ones_like(vals[key+".dy"]))
    assert model.projection.weight.grad is None
    o.close()

def test_paired_cluster_bootstrap_and_component_gate(monkeypatch):
    monkeypatch.setattr(core,"KEYS",("blocks.0.attn.wk.weight","blocks.14.mlp.up.weight"))
    def row(scale,fwd=1.):
        a=np.ones((8,4,2,2))
        a[...,0]=scale
        a[:,:,0,0]*=fwd
        return {"weight":scale,"energy":a.tolist()}
    result=screen.compare([row(1.),row(1.)],[row(.9),row(.9)],bootstrap=True)
    assert result["numerical_pass"] and result["relative_gain"]==pytest.approx(.1)
    bad=screen.compare([row(1.),row(1.)],[row(.1,12.),row(.1)],bootstrap=True)
    assert not bad["component_gate"] and not bad["numerical_pass"]

def test_select_then_confirm_immutable_controls(tmp_path,monkeypatch):
    key="blocks.0.attn.wk.weight"
    monkeypatch.setattr(bank,"KEYS",(key,))
    monkeypatch.setattr(core,"KEYS",(key,))
    monkeypatch.setattr(nc,"ELIGIBLE",{key})
    monkeypatch.setattr(screen,"check_workspace",lambda *a:123)
    torch.manual_seed(23)
    w=torch.randn(128,128).bfloat16()
    raw=tmp_path/"raw.safetensors"; save_file({key:w},str(raw))
    paths={}
    for kind in screen.FORMATS:
        if kind=="q4":
            p,s=nc.encode(w,"q4-had"); p,s=ex.repack(p,s),ex.execution_spec(s)
            meta={"raw_sha256":bank.sha(raw),"protocol":ex.NAME}
        else:
            p,s=ov.encode(w,nc._pack,nc._unpack); meta={"source_sha256":bank.sha(raw)}
        q,sc,h=core.unpack_payload(p,s)
        p=core.pack_payload(p,s,q,(sc*.5).bfloat16(),h)
        paths[kind]=tmp_path/(kind+".safetensors")
        save_file({key:p},str(paths[kind]),metadata={**meta,nc.FORMAT:json.dumps({key:s})})
    clusters=[f"c{i}" for i in range(32)]
    plan={"protocol":bank.PROTOCOL,"raw_sha256":bank.sha(raw),
          "items":[{"cluster":c,"source_sha256":c,"latent_sha256":c} for c in clusters],
          "splits":bank.split_clusters(clusters),"timesteps":list(bank.TIMESTEPS),
          "keys":[key],"rows":bank.ROWS,"source_clusters_reviewed":True}
    plan["plan_sha256"]=bank.digest(plan)
    planpath=tmp_path/"plan.json"; planpath.write_text(json.dumps(plan))
    dirs={}
    for split in bank.SPLITS:
        folder=tmp_path/split; folder.mkdir(); dirs[split]=folder
        rows=[]
        for c in plan["splits"][split]:
            for t,ts in enumerate(bank.TIMESTEPS):
                p=folder/(str(len(rows))+".safetensors")
                save_file({key+".x":torch.randn(4,128).bfloat16(),key+".dy":torch.randn(4,128).bfloat16()},str(p))
                rows.append({"cluster":c,"stratum":t,"timestep":ts,"file":p.name,"sha256":bank.sha(p)})
        (folder/"bank.json").write_text(json.dumps({"status":"completed","protocol":bank.PROTOCOL,
            "split":split,"plan_sha256":plan["plan_sha256"],"raw_sha256":plan["raw_sha256"],
            "keys":[key],"teacher":"frozen-raw-bf16-no-adapters","records":rows}))
    args=dict(raw=raw,q4=paths["q4"],hybrid=paths["hybrid"],q4_sha=bank.sha(paths["q4"]),
              hybrid_sha=bank.sha(paths["hybrid"]),plan=planpath,workspace_gib=2)
    selected=tmp_path/"selected"
    screen.select(SimpleNamespace(**args,fit=dirs["fit"],selection=dirs["selection"],
                                  out=selected,code_sweep=False,maxiter=8))
    lock=selected/"selection-lock.json"
    data=json.loads(lock.read_text())
    assert all(v["chosen"]=="scale_only" for v in data["formats"].values())
    # Actual CPU continuation from already selected, saved scale payloads.
    run=tmp_path
    (run/"capture-plan.json").write_bytes(planpath.read_bytes())
    parent_sha=bank.sha(lock)
    (run/"accuracy-suite-report.json").write_text(json.dumps({
        "status":"completed","outcome":"scale_selection_complete","confirmation_sealed":True,
        "promotion_allowed":False,"selection_lock_sha256":parent_sha,
        "plan_sha256":bank.sha(run/"capture-plan.json"),"controls":data["controls"],
        "choices":{k:"scale_only" for k in screen.FORMATS}}))
    # Move the synthetic confirmation away: real continuation refuses a run
    # whose confirmation is already present.
    sealed=tmp_path/"sealed-test"
    dirs["confirmation"].rename(sealed)
    dirs["confirmation"]=sealed
    code_out=tmp_path/"code"
    ca=SimpleNamespace(run=run,lock_sha=parent_sha,raw=raw,q4=paths["q4"],
                       hybrid=paths["hybrid"],workspace_gib=2,out=code_out)
    with pytest.raises(ValueError,match="parent scale-selection"):
        continuation.refine(SimpleNamespace(**{**vars(ca),"lock_sha":"bad"}))
    assert not code_out.exists()
    result=continuation.refine(ca)
    assert result["status"]=="completed" and result["confirmation_sealed"]
    assert not result["promotion_allowed"]
    assert bank.sha(lock)==parent_sha
    assert (code_out/"code-results.zip").is_file()
    for k,v in result["formats"].items():
        if v["chosen"]=="scale_code":
            assert v["selection"]["increment_over_scale"]["relative_gain"]>=.01
            assert v["selection"]["scale_code"]["component_gate"]
        else:
            assert v["chosen"]=="scale_only"
    with pytest.raises(FileExistsError):
        continuation.refine(ca)
    report=tmp_path/"confirmed.json"
    screen.confirm(SimpleNamespace(**args,lock=lock,lock_sha=bank.sha(lock),
                                   confirmation=dirs["confirmation"],out=report))
    d=json.loads(report.read_text())
    assert not d["promotion_allowed"]
    assert all(v["numerical_pass"] for v in d["formats"].values())
    assert bank.sha(paths["q4"])==args["q4_sha"] and bank.sha(paths["hybrid"])==args["hybrid_sha"]
    with pytest.raises(FileExistsError):
        screen.confirm(SimpleNamespace(**args,lock=lock,lock_sha=bank.sha(lock),
                                       confirmation=dirs["confirmation"],out=report))
    with pytest.raises(ValueError):
        screen.read_bank(dirs["fit"],plan,"confirmation")


def test_fresh_confirmation_binding_and_overlap(tmp_path,monkeypatch):
    key="blocks.0.attn.wk.weight"
    monkeypatch.setattr(bank,"KEYS",(key,))
    monkeypatch.setattr(core,"KEYS",(key,))
    raw=tmp_path/"raw"; raw.write_bytes(b"raw")
    lock_sha="a"*64
    def make(name,n,confirmation=None):
        items=[]
        for i in range(n):
            row={}
            for k in ("source","latent","text"):
                p=tmp_path/f"{name}-{i}-{k}"; p.write_text(p.name)
                row[k]=p.name
            row["source_sha256"]=bank.sha(tmp_path/row["source"])
            row["cluster"]=row["source_sha256"]
            items.append(row)
        m=tmp_path/f"{name}-manifest.json"
        m.write_text(json.dumps({"source_clusters_reviewed":True,"items":items}))
        p=tmp_path/f"{name}-plan.json"
        return bank.freeze_plan(m,raw,p,confirmation_lock=confirmation),p
    dev,dp=make("dev",32)
    fresh,fp=make("fresh",16,lock_sha)
    assert bank.load_plan(fp)==fresh
    assert len(fresh["splits"]["confirmation"])==16
    assert fresh["splits"]["fit"]==fresh["splits"]["selection"]==[]
    hashes={"raw":bank.sha(raw),"q4":"q","hybrid":"h"}
    lock={"status":"locked","protocol":"fixed-refit-lock-v1","plan_sha256":dev["plan_sha256"],
          "controls":hashes,"code_sweep":True,
          "formats":{k:{"chosen":"scale_code","payloads":{key:{}}} for k in screen.FORMATS}}
    screen.verify_fresh_binding(fresh,dev,lock,lock_sha,hashes)
    with pytest.raises(ValueError,match="binding"):
        screen.verify_fresh_binding(fresh,dev,lock,"b"*64,hashes)
    fresh["items"][0]["source_sha256"]=dev["items"][0]["source_sha256"]
    with pytest.raises(ValueError,match="overlaps"):
        screen.verify_fresh_binding(fresh,dev,lock,lock_sha,hashes)
    with pytest.raises(ValueError,match="confirmation only"):
        bank.capture(tmp_path,raw,fp,"fit",tmp_path/"bank")
