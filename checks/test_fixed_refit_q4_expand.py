"""CPU regression tests for expanded inventory and resume safety."""
import sys
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fixed_refit_q4_expand as e
import fixed_refit_bank as bank
import fixed_refit_screen as screen
import native_codec as nc
import q4_execution as ex

def energies(v):
    a=np.ones((8,4,2,2)); a[...,0]=v
    return {"weight":v,"energy":a.tolist()}

def test_per_projection_selection():
    k="blocks.1.attn.wk.weight"
    assert e.choose(k,dict(control=energies(1),scale_only=energies(.9),scale_code=energies(.8)))[0]=="scale_code"
    assert e.choose(k,dict(control=energies(1),scale_only=energies(.9),scale_code=energies(.895)))[0]=="scale_only"
    assert e.choose(k,dict(control=energies(1),scale_only=energies(1.1),scale_code=energies(1.2)))[0]=="control"

def test_expanded_plan_sealed_and_resume(tmp_path):
    clusters=[str(i) for i in range(32)]
    dev={"protocol":bank.PROTOCOL,"raw_sha256":"r","items":[{"cluster":c,"source_sha256":c,"latent_sha256":c} for c in clusters],
         "splits":bank.split_clusters(clusters),"timesteps":list(bank.TIMESTEPS),"keys":list(bank.KEYS),
         "rows":bank.ROWS,"source_clusters_reviewed":True}
    dev["plan_sha256"]=bank.digest(dev)
    keys=e.missing_keys()
    assert len(keys)==212 and not set(keys)&set(bank.KEYS)
    plan=e.derive_plan(dev,keys)
    p=tmp_path/"plan.json"; e.ensure_json(p,plan); e.ensure_json(p,plan)
    assert bank.load_plan(p,keys)==plan and plan["splits"]==dev["splits"]
    with pytest.raises(ValueError): bank.load_plan(p)
    with pytest.raises(ValueError): e.ensure_json(p,dev)
    with pytest.raises(ValueError): e.derive_plan(dev,bank.KEYS)

def test_assemble_preserves_original_and_locked_bytes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    akey,bkey="blocks.0.attn.wk.weight","blocks.1.attn.wk.weight"
    monkeypatch.setattr(nc,"ELIGIBLE",{akey,bkey})
    torch.manual_seed(12)
    w=torch.randn(64,64).bfloat16()
    raw=tmp_path/"raw.safetensors"; save_file({akey:w,bkey:w.clone()},str(raw))
    p,s=nc.encode(w,"q4-had"); p,s=ex.repack(p,s),ex.execution_spec(s)
    candidate=p.clone()
    # Change one legal nibble, preserving size and layout.
    candidate[0]=(int(candidate[0])&240)|7
    control=tmp_path/"q4.safetensors"
    hashes={"raw":bank.sha(raw)}
    save_file({akey:p,bkey:p.clone()},str(control),metadata={nc.FORMAT:json.dumps({akey:s,bkey:s}),
              "raw_sha256":hashes["raw"],"protocol":ex.NAME})
    hashes["q4"]=bank.sha(control)
    saved=tmp_path/"preserved"; saved.mkdir()
    path=saved/"p.safetensors"; save_file({"payload":candidate},str(path))
    preserved={akey:{"file":path.name,"sha256":bank.sha(path),"bytes":p.nbytes}}
    out=tmp_path/"run"; out.mkdir()
    a=SimpleNamespace(out=out,q4=control,raw=raw)
    metrics=dict(control=energies(1),scale_only=energies(1.1),scale_code=energies(1.2))
    chosen,comparisons=e.choose(bkey,metrics)
    rows={bkey:{"key":bkey,"identity":"id","chosen":chosen,"comparisons":comparisons,"metrics":metrics,"artifact":None}}
    monkeypatch.setattr(e,"disk_guard",lambda *args:None)
    lock=out/"expanded-lock.json"
    result=e.assemble(a,hashes,preserved,saved,rows,"id",{"plan_sha256":"p"},lock)
    assert result["payload_bytes"]==2*p.nbytes and not result["promotion_allowed"]
    from safetensors.torch import load_file
    archive=load_file(str(out/result["archive"]))
    assert torch.equal(archive[akey],candidate) and torch.equal(archive[bkey],p)
    assert e.assemble(a,hashes,preserved,saved,rows,"id",{"plan_sha256":"p"},lock)==result
    assert bank.sha(control)==hashes["q4"]
    with pytest.raises(ValueError): e.assemble(a,hashes,preserved,saved,rows,"wrong",{"plan_sha256":"p"},lock)
