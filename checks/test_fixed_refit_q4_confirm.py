"""Phase 10 CPU checks: sealed sources, scores, checkpoint integrity."""
import sys
from pathlib import Path
import pytest
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fixed_refit_q4_confirm as c
import fixed_refit_bank as bank
import fixed_refit_screen as screen

def test_disjoint_both_parents():
    items=[{"source_sha256":str(i),"latent_sha256":"l"+str(i)} for i in range(16)]
    old=[{"items":[{"source_sha256":"x","latent_sha256":"y"}]},{"items":[{"source_sha256":"z","latent_sha256":"w"}]}]
    c.disjoint(items,old)
    for field,value in (("source_sha256","z"),("latent_sha256","y")):
        changed=[dict(x) for x in items]; changed[0][field]=value
        with pytest.raises(ValueError): c.disjoint(changed,old)

def test_record_identity(tmp_path):
    row={"key":"k","identity":"a","control":{"weight":1}}
    p=tmp_path/"row.json"
    c.atomic_json(p,{**row,"record_sha256":bank.digest(row)})
    assert c.read_record(p,"a","k")==row
    with pytest.raises(ValueError): c.read_record(p,"b","k")
    c.atomic_json(p,{**row,"control":{"weight":2},"record_sha256":bank.digest(row)})
    with pytest.raises(ValueError): c.read_record(p,"a","k")

def test_full_inventory_gate():
    keys=c.keys()
    assert len(keys)==224
    def row(v):
        a=np.ones((16,4,2,2)); a[...,0]=v
        return {"weight":v,"energy":a.tolist()}
    base=[row(1)]*len(keys)
    assert screen.compare(base,[row(.94)]*len(keys),True,keys)["numerical_pass"]
    assert not screen.compare(base,[row(.96)]*len(keys),True,keys)["numerical_pass"]
