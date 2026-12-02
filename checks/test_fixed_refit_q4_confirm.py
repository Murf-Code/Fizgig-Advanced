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

def test_large_folder_bounded_and_frozen(tmp_path):
    from PIL import Image
    from types import SimpleNamespace
    import tomllib
    folder=tmp_path/"images"; folder.mkdir()
    out=tmp_path/"run"; out.mkdir()
    photos=[]
    for i in range(40):
        p=folder/f"image-{i:02d}.png"
        Image.new("RGB",(16,16),(i,i*2,i*3)).save(p)
        p.with_suffix(".txt").write_text(str(i))
        photos.append(p)
    old=[{"items":[{"source_sha256":bank.sha(p)} for p in photos[:5]]}]
    duplicate=folder/"duplicate.png"
    duplicate.write_bytes(photos[0].read_bytes())
    duplicate.with_suffix(".txt").write_text("duplicate")
    a=SimpleNamespace(images=folder)
    snap=c.snapshot(a,old,out)
    assert len(snap["sources"])==16
    assert c.choose_sources(photos+[duplicate],old)==snap
    assert c.choose_sources(list(reversed(photos))+[duplicate],old)==snap
    c.atomic_json(out/"reviewed-sources.json",snap)
    staged,review=c.stage_sources(out,snap)
    assert len(list(staged.glob("*.png")))==16
    assert len(list(staged.glob("*.txt")))==16
    assert len(list(folder.glob("*.png")))==41
    assert tomllib.loads(c.make_config(staged,out))["datasets"][0]["image_directory"]==str(staged)
    assert c.stage_sources(out,snap)==(staged,review)
    p=folder/"another.png"
    Image.new("RGB",(16,16),(200,201,202)).save(p)
    p.with_suffix(".txt").write_text("new")
    assert c.snapshot(a,old,out)==snap
    Path(snap["sources"][0]["source"]).with_suffix(".txt").write_text("changed")
    with pytest.raises(ValueError): c.snapshot(a,old,out)

def test_source_count_after_exclusions(tmp_path):
    from PIL import Image
    p=tmp_path/"one.png"
    Image.new("RGB",(16,16)).save(p)
    p.with_suffix(".txt").write_text("caption")
    with pytest.raises(ValueError,match="found 1 eligible"):
        c.choose_sources([p],[])
