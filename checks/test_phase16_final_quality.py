"""CPU contracts for Ferwilder Small final qualification."""
from pathlib import Path
import sys
import copy
import pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import phase16_final_quality as q
import final_quality_visual as v

def populate(folder,count=30):
    for i in range(count):
        p=folder/f"image-{i:02}.png"
        Image.new("RGB",(12,12),(i,2,3)).save(p)
        p.with_suffix(".txt").write_text(f"Distinct caption {i}",encoding="utf-8")

def test_exact_split_and_prior_overlap(tmp_path):
    populate(tmp_path)
    rows,unused=q.select_split(tmp_path,[])
    assert len(rows)==27 and sum(r["role"]=="train" for r in rows)==22
    assert sum(r["role"]=="holdout" for r in rows)==5 and len(unused)==3
    assert len({r["source_sha256"] for r in rows+unused})==30
    assert (rows,unused)==q.select_split(tmp_path,[])
    assert q.LIMIT==q.TRAIN*10==220
    with pytest.raises(ValueError,match="Need 30"):
        q.select_split(tmp_path,[{"items":[{"source_sha256":rows[0]["source_sha256"]}]}])

def test_review_and_frozen_identity(tmp_path):
    images=tmp_path/"images";images.mkdir();populate(images)
    rows,unused=q.select_split(images,[])
    out=tmp_path/"out";out.mkdir()
    q.prepare_panel(out,rows,unused)
    selection=q.read(out/"panel-selection.json")
    with pytest.raises(ValueError): q.approved_panel(out,rows,unused)
    selection.update(approved=True,near_duplicates_reviewed=True)
    q.write(out/"panel-selection.json",selection)
    prompts,refs=q.approved_panel(out,rows,unused)
    assert len(prompts)==7 and prompts["sample7"]==q.panel.CUSTOM
    assert [r["role"] for r in refs]==["train","train","unused","unused","unused","custom","custom"]
    m={"raw_sha256":q.RAW_SHA,"adapters":{k:k for k in q.ARMS},"adapter_sha256":{k:"hash" for k in q.ARMS},
       "seeds":[42,314],"prompts":prompts,"selection":refs}
    assert len(v.keys(v.validate(m)))==56
    v.comparison(out,m)
    assert (out/"comparison.html").read_text(encoding="utf-8").count('src="previews/')==56
    bad=copy.deepcopy(m);bad["seeds"]=[42]
    with pytest.raises(ValueError):v.validate(bad)
    Path(unused[0]["source"]).with_suffix(".txt").write_text("changed")
    with pytest.raises(ValueError):q.approved_panel(out,rows,unused)


def test_explicit_development_reuse_only(tmp_path):
    populate(tmp_path,32)
    initial,_=q.select_split(tmp_path,[])
    all_items=[{"source_sha256":q.sha(p),"latent_sha256":"latent-"+p.stem} for p in sorted(tmp_path.glob("*.png"))]
    dev={"plan_sha256":"pinned","items":all_items}
    old=[dev,{"items":[]},{"items":[]},{"items":[]},{"items":[]}]
    with pytest.raises(ValueError,match="only 0 eligible"):
        q.select_split(tmp_path,q.source_policy(old,False))
    rows,unused=q.select_split(tmp_path,q.source_policy(old,True))
    assert q.overlap_report(rows,unused,old)=={"train":22,"holdout":5,"unused":3}
    # Even a development source must remain excluded if it is also in a protected prior plan.
    old[1]["items"]=all_items[:3]
    with pytest.raises(ValueError,match="only 29 eligible"):
        q.select_split(tmp_path,q.source_policy(old,True))

def test_duplicate_captions_are_not_duplicate_images(tmp_path):
    populate(tmp_path)
    (tmp_path/"image-00.txt").write_text("Repeated caption",encoding="utf-8")
    (tmp_path/"image-01.txt").write_text("Repeated caption",encoding="utf-8")
    rows,unused=q.select_split(tmp_path,[])
    assert len(rows)==27 and len(unused)==3
    assert all(r["prompt"]!="Repeated caption" for r in unused)
