"""CPU-only caption-panel selection, approval, and rendering coordinator checks."""
from pathlib import Path
import sys
import copy
import pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import caption_panel as c

def source(folder,name,prompt,color):
    p=folder/(name+".png")
    Image.new("RGB",(16,16),color).save(p)
    p.with_suffix(".txt").write_text(prompt,encoding="utf-8")
    return p

def fixture(tmp_path):
    train=[c.entry(source(tmp_path,"train1","Fox, red <fur>",(1,2,3)),"train"),
           c.entry(source(tmp_path,"train2","Fox, blue coat",(2,3,4)),"train")]
    unused=[c.entry(source(tmp_path,f"unused{i}",f"Unused caption {i}",(10+i,2,3)),"unused") for i in range(3)]
    inv={**{f"T{i+1:02}":v for i,v in enumerate(train)},**{f"U{i+1:02}":v for i,v in enumerate(unused)}}
    sel={"approved":True,"near_duplicates_reviewed":True,"samples":[{"role":"train","id":"T01"},{"role":"train","id":"T02"},
           *[{"role":"unused","id":f"U{i:02}"} for i in range(1,4)],{"role":"custom","prompt":"A still life."}]}
    return train,inv,sel

def test_pool_excludes_prior_images_and_duplicate_captions(tmp_path):
    train,inv,sel=fixture(tmp_path)
    excluded=source(tmp_path,"prior","Prior image",(99,2,3))
    source(tmp_path,"duplicate_caption"," FOX,  RED <FUR> ",(99,3,4))
    dup=tmp_path/"duplicate_image.png"
    dup.write_bytes(Path(train[0]["source"]).read_bytes())
    dup.with_suffix(".txt").write_text("different caption",encoding="utf-8")
    source(tmp_path,"empty"," ",(100,3,4))
    a=c.pool(tmp_path,train,{c.sha(excluded),*[v["source_sha256"] for v in train]})
    assert {v["prompt"] for v in a}=={f"Unused caption {i}" for i in range(3)}
    assert a==c.pool(tmp_path,train,{c.sha(excluded),*[v["source_sha256"] for v in train]})

def test_approval_exact_captions_and_identity(tmp_path):
    _,inv,sel=fixture(tmp_path)
    prompts=c.validate_panel(sel,inv)
    assert prompts["sample1"]=="Fox, red <fur>"
    assert len(c.keys({"prompts":prompts,"seeds":c.SEEDS}))==24
    for key in ("approved","near_duplicates_reviewed"):
        bad=copy.deepcopy(sel);bad[key]=False
        with pytest.raises(ValueError): c.validate_panel(bad,inv)
    bad=copy.deepcopy(sel);bad["samples"][1]["id"]="T01"
    with pytest.raises(ValueError): c.validate_panel(bad,inv)
    bad=copy.deepcopy(sel);bad["samples"][2]["id"]="T02"
    with pytest.raises(ValueError): c.validate_panel(bad,inv)
    bad=copy.deepcopy(sel);bad["samples"][2]["id"]="unknown"
    with pytest.raises(ValueError): c.validate_panel(bad,inv)
    Path(inv["U01"]["source"]).with_suffix(".txt").write_text("changed")
    with pytest.raises(ValueError): c.validate_panel(sel,inv)

def test_review_html_and_thumbnails(tmp_path):
    _,inv,sel=fixture(tmp_path)
    out=tmp_path/"review";out.mkdir()
    c.make_review(out,inv,sel)
    h=(out/"review.html").read_text(encoding="utf-8")
    assert "Save approved selection" in h
    assert "Fox, red &lt;fur&gt;" in h
    assert "Fox, red <fur>" not in h
    assert h.count('class="sample"')==5
    assert len(list((out/"references").glob("*.jpg")))==5

def test_comparison_has_each_label(tmp_path):
    _,inv,sel=fixture(tmp_path)
    c.comparison(tmp_path,{"prompts":c.validate_panel(sel,inv),"selection":sel["samples"]})
    h=(tmp_path/"comparison.html").read_text(encoding="utf-8")
    assert h.count('src="previews/')==24
    assert h.count('src="../references/')==5
    assert "Fox, red &lt;fur&gt;" in h
