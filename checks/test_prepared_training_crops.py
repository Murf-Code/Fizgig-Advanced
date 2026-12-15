from pathlib import Path
from PIL import Image
from fizgig.dataset import prepared_crops as p


def test_reviewed_crops_use_current_files_and_deleted_stays_deleted(tmp_path):
    plan, rev, settings = p.new_plan(tmp_path, {"detail": True, "rare": True}, None)
    import json
    directory = plan.parent / "images"
    directory.mkdir()
    stem = "fgrare_" + "a"*24
    image = directory / (stem+".png")
    Image.new("RGB", (8, 8)).save(image)
    image.with_suffix(".txt").write_text("edited caption", encoding="utf-8")
    plan.with_suffix(".audit.json").write_text(json.dumps([{"source":str(tmp_path/"wolf.png"),
        "exposures":[{"key":stem,"kind":"detail","box":[0,0,8,8],"caption":"old"}]}]))
    p.publish(tmp_path, plan, rev, settings)
    data = p.read(tmp_path)
    assert p.setup_defaults(tmp_path, {})["DETAIL_CROPPING"]
    assert p.setup_defaults(tmp_path, p.setup_defaults(tmp_path, {})) == {}
    assert p.picks(data, tmp_path/"wolf.png", True, True, 1, ".txt")[0]["caption"] == "edited caption"
    assert not p.picks(data, tmp_path/"wolf.png", False, True, 1, ".txt")
    image.unlink()
    assert not p.picks(data, tmp_path/"wolf.png", True, True, 1, ".txt")


def test_prepare_training_snapshot_uses_edited_pixels_and_text(tmp_path, monkeypatch):
    import json
    from fizgig.krea2 import detail_crops
    source = tmp_path / "dataset"
    source.mkdir()
    pic = source / "wolf.png"
    Image.new("RGB", (32, 32), "blue").save(pic)
    pic.with_suffix(".txt").write_text("wolf, blue eyes")
    plan, revision, settings = p.new_plan(source, {"detail": True, "verify": False}, None)
    detail_crops.prepare(plan)
    p.publish(source, plan, revision, settings)
    data = p.read(source)
    approved = Path(data["folder"]) / (data["records"][0]["exposures"][0]["key"] + ".png")
    Image.new("RGB", (12, 10), "red").save(approved)
    approved.with_suffix(".txt").write_text("wolf, red fur")
    run = tmp_path / "run.json"
    target = tmp_path / "internal"
    run.write_text(json.dumps({
        "stages":[{"mp":1}], "detail":True, "rare":False, "verify":True,
        "rare_crop_policy":"additive-v2", "prepared_crops":data,
        "crop_recaption":{"model":None},
        "sources":[{"folder":str(source), "target":str(target), "mp":.25, "ext":".txt"}]
    }))
    def unexpected(*args, **kwargs):
        raise AssertionError("Reviewed crops must not be regenerated")
    monkeypatch.setattr(detail_crops.taggers, "research_tagger", unexpected)
    monkeypatch.setattr(detail_crops, "choose_additive", unexpected)
    detail_crops.prepare(run)
    output = next(target.glob("*.png"))
    assert Image.open(output).size == (12, 10)
    assert Image.open(output).getpixel((0, 0)) == (255, 0, 0)
    assert output.with_suffix(".txt").read_text() == "wolf, red fur"
    assert approved.with_suffix(".txt").read_text() == "wolf, red fur"
    approved.unlink()
    detail_crops.prepare(run)
    assert not list(target.glob("*.png"))
