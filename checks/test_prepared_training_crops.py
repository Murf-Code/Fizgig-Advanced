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
