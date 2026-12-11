"""CPU-only final identity comparison contracts; no model or GPU required."""
import csv
import json
from pathlib import Path
import pytest
import torch
from safetensors.torch import save_file
from fizgig.training.latent_forge import identity_comparison as ic

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj),encoding="utf-8")

@pytest.fixture
def historical(tmp_path):
    import toml
    from PIL import Image
    root=tmp_path/"output"; dataset_dir=tmp_path/"dataset"; dataset_dir.mkdir()
    images=tmp_path/"images";images.mkdir()
    hold=[str(images/(x+".png")) for x in sorted(ic.HOLDOUT_NAMES)]
    train=[f"source-{i}" for i in range(28)]
    for p in [*map(Path,hold),*(images/(x+".png") for x in train)]:
        Image.new("RGB",(2,2)).save(p)
    fdir=root/ic.FORGE/"accumulation"; fdir.mkdir(parents=True)
    mname=ic.PAIR+"-muon"; mdir=root/mname;mdir.mkdir()
    rdir=root/(ic.PAIR+"-readout");rdir.mkdir()
    def dataset(path):
        hf=path.with_suffix(".json")
        write_json(hf,dict(paths=[],returned=[Path(x).name for x in hold]))
        path.write_text(toml.dumps(dict(general=dict(resolution=[704,704],batch_size=1,num_repeats=1,holdout_file=str(hf)),datasets=[dict(image_directory=str(images))])),encoding="utf-8")
        return str(path)
    cfg={k:str(tmp_path/k) for k in ("raw","archive","vae","te")}
    for p in cfg.values(): Path(p).touch()
    fc=dict(cfg,dataset_config=dataset(fdir/"data.toml"),name=ic.FORGE+"-accumulation",holdout_paths=hold)
    dataset(dataset_dir/(mname+"_web.toml"))
    f=fdir/"final.safetensors"
    m=mdir/(mname+"-000004.safetensors")
    save_file({"test":torch.ones(1)},str(f),metadata={"ss_training_method":"latent_forge_readout_research"})
    save_file({"test":torch.ones(1)},str(m),metadata={"ss_optimizer":"Muon-ME","ss_epoch":"4","ss_network_module":"fizgig.families (krea2, lora)","ss_network_dim":"32","ss_network_alpha":"32"})
    write_json(fdir/"latent-forge-accumulation-report.json",dict(config=fc,status="completed",accepted_count=3,final_checkpoint=str(f),splits=dict(discovery=train[:16],selection=train[16:22],confirmation=train[22:])))
    write_json(rdir/"latent-forge-real-report.json",dict(config=dict(cfg,holdout_paths=hold),status="completed",train_sources=train))
    return root,dataset_dir,images,m,f

def test_locked_panel_balanced_and_blind():
    rows=ic.blind_manifest()
    assert len(rows)==120 and len({r["id"] for r in rows})==120
    assert rows==ic.blind_manifest()
    for arm in ic.ARMS:
        r=[x for x in rows if x["arm"]==arm]
        assert sum(x["kind"]=="target" for x in r)==32
        assert sum(x["kind"]=="off" for x in r)==8
    for pair in range(1,41):
        r=[x for x in rows if x["pair"]==pair]
        assert len(r)==3 and set(x["arm"] for x in r)==set(ic.ARMS)
        assert len({(x["prompt"],x["seed"]) for x in r})==1
    assert len({tuple(x["arm"] for x in rows if x["pair"]==i) for i in range(1,41)})>1

def test_historical_returned_holdout_and_inference_only_plan(historical):
    root,ds,images,m,f=historical
    p=ic.provenance(root,ds,images)
    assert Path(p["muon"])==m and Path(p["forge"])==f
    assert len(p["references"])==4 and len(p["train_sources"])==28
    out=root/"new-identity"/"identity"
    plan=ic.make_plan({"LORA_OUTPUT_DIR":str(out)},"python",".",ds,images)
    assert not plan.problems and len(plan.stages)==1
    assert plan.stages[0].name=="Latent Forge locked identity comparison"
    assert plan.stages[0].cmd[-2].endswith("run_latent_forge_identity.py")
    assert len(plan.files)==1 and not out.exists()
    cfg=json.loads(plan.files[0][1])
    assert len(cfg["manifest"])==120 and cfg["steps"]==32
    assert cfg["muon"]==str(m) and cfg["forge"]==str(f)
    m.unlink()
    plan=ic.make_plan({"LORA_OUTPUT_DIR":str(out)},"python",".",ds,images)
    assert plan.problems and not plan.stages

def test_changed_live_inventory_and_selection_do_not_block_inference(historical):
    root,ds,images,m,f=historical
    (images/"source-0.png").unlink()
    elsewhere=images.parent/"other"; elsewhere.mkdir()
    p=ic.provenance(root,ds,elsewhere)
    assert len(p["references"])==4 and len(p["train_sources"])==28
    assert any("selection differs" in w for w in p["provenance_warnings"])

def test_moved_historical_folder_and_returned_names(historical):
    import toml
    root,ds,images,m,f=historical
    mt=ds/(ic.PAIR+"-muon_web.toml")
    data=toml.loads(mt.read_text())
    data["datasets"][0]["image_directory"]=str(images.parent/"previous")
    mt.write_text(toml.dumps(data))
    p=ic.provenance(root,ds,images)
    assert len(p["references"])==4
    assert any("folder paths differ" in w for w in p["provenance_warnings"])

def test_historical_holdout_conflict_still_blocks(historical):
    import toml
    root,ds,images,m,f=historical
    mt=ds/(ic.PAIR+"-muon_web.toml")
    hf=Path(toml.loads(mt.read_text())["general"]["holdout_file"])
    write_json(hf,dict(paths=[],returned=["image (144).png","image (164).png","image (174).png","wrong.png"]))
    with pytest.raises(ValueError,match="holdout"):
        ic.provenance(root,ds,images)

def test_missing_reference_is_reported_without_blocking_inference(historical):
    root,ds,images,m,f=historical
    (images/"image (144).png").unlink()
    p=ic.provenance(root,ds,images)
    assert len(p["references"])==3
    assert any("incomplete" in w for w in p["provenance_warnings"])

def test_blind_review_contains_no_arm_names_or_paths(historical):
    root,ds,images,m,f=historical
    p=ic.provenance(root,ds,images)
    out=root/"blind-test"; out.mkdir()
    ic.scoring_files(out,ic.blind_manifest(),p["references"])
    index=(out/"blind"/"index.html").read_text()
    assert "muon" not in index.lower() and "forge" not in index.lower()
    assert len(list((out/"blind"/"references").glob("*.png")))==4
    with (out/"blind"/"scores.csv").open(newline="") as sf:
        rows=list(csv.DictReader(sf))
    assert len(rows)==120 and "arm" not in rows[0]
    assert all(not x["identity_0_or_1"] for x in rows)
