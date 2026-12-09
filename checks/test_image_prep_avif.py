"""Real AVIF decoding through the Image Prep entry points."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fizgig.dataset import automask, detail_crops, prep, sammask
from fizgig.dataset.masks import MASK_SUFFIX


def avif(path, size=(256, 192), transparent=False):
    mode = "RGBA" if transparent else "RGB"
    im = Image.new(mode, size, (30, 90, 150, 120) if transparent else (30, 90, 150))
    ImageDraw.Draw(im).rectangle((32, 32, 160, 150), fill=(230, 160, 30, 255) if transparent else (230, 160, 30))
    im.save(path, format="AVIF")
    with Image.open(path) as decoded:
        assert decoded.format == "AVIF" and decoded.size == size
        decoded.load()
    return path.read_bytes()


def test_avif_photo_and_sam_mask_entrypoints(tmp_path, monkeypatch):
    photo_dir, sam_dir = tmp_path / "photo", tmp_path / "sam"
    photo_dir.mkdir()
    sam_dir.mkdir()

    class PhotoSegmenter:
        def __init__(self, path):
            pass

        def classes(self, image):
            assert image.mode == "RGB" and image.size == (256, 192)
            result = np.zeros((image.height, image.width, 6), dtype=np.float32)
            result[:, :, automask.BACKGROUND] = 1
            result[32:150, 32:160, automask.BACKGROUND] = 0
            result[32:150, 32:160, automask.BODY] = 1
            return result

    class SamSegmenter:
        def masks(self, arr, prompts, **kw):
            assert arr.shape == (192, 256, 3) and prompts == ["person"]
            m = np.zeros(arr.shape[:2], dtype=bool)
            m[32:150, 32:160] = True
            return [{"prompt": "person", "mask": m}]

    monkeypatch.setattr(automask, "ensure_model", lambda *_: "photo-test-model")
    monkeypatch.setattr(automask, "Segmenter", PhotoSegmenter)
    monkeypatch.setattr(sammask, "segmenter", lambda *_: SamSegmenter())
    for folder, run in (
        (photo_dir, lambda f: automask.make_folder(str(f), "person", "", log=lambda _: None)),
        (sam_dir, lambda f: sammask.make_folder(str(f), ["person"], [], "", log=lambda _: None)),
    ):
        path = folder / "subject.AViF"
        before = avif(path)
        # A valid AVIF mask and a directory with an image suffix are not inputs.
        stray = folder / f"not-input{MASK_SUFFIX}.avif"
        stray_before = avif(stray)
        (folder / "directory.avif").mkdir()
        assert automask.pictures(str(folder)) == [str(path)]
        assert run(folder) == {"made": 1, "kept": 0, "skipped": 0, "no_person": 0}
        dest = folder / f"subject{MASK_SUFFIX}.png"
        with Image.open(dest) as mask:
            assert mask.mode == "L" and mask.size == (256, 192)
            assert mask.getpixel((0, 0)) == 0 and mask.getpixel((64, 64)) == 255
        saved = dest.read_bytes()
        assert run(folder) == {"made": 0, "kept": 1, "skipped": 0, "no_person": 0}
        assert path.read_bytes() == before and dest.read_bytes() == saved and stray.read_bytes() == stray_before


def test_avif_detail_crop_keeps_alpha_and_crops_mask(tmp_path):
    path = tmp_path / "detail.AVIF"
    before = avif(path, transparent=True)
    source_mask = tmp_path / f"detail{MASK_SUFFIX}.png"
    Image.new("L", (256, 192), 177).save(source_mask)
    mask_before = source_mask.read_bytes()
    prep.Prep(lambda _: None).run("Detail Crops (Style)", str(tmp_path), .016384)
    out = Path(detail_crops.size_dir(str(tmp_path), .016384))
    with Image.open(out / "detail.png") as im:
        assert im.format == "PNG" and im.size == (128, 128) and im.mode == "RGBA"
        lo, hi = im.getchannel("A").getextrema()
        assert lo < hi
    with Image.open(out / f"detail{MASK_SUFFIX}.png") as mask:
        assert mask.size == (128, 128) and mask.getextrema() == (177, 177)
    assert json.loads((out / ".crops.json").read_text())["detail"]["source"] == path.name
    assert path.read_bytes() == before and source_mask.read_bytes() == mask_before


def test_avif_resize_and_png_conversion_preserve_original_and_sidecars(tmp_path):
    path = tmp_path / "resize.avif"
    avif(path, transparent=True)
    (tmp_path / "resize.txt").write_text("a caption", encoding="utf-8")
    Image.new("L", (256, 192), 177).save(tmp_path / f"resize{MASK_SUFFIX}.png")
    # Previously supported formats still get the same treatment.
    Image.new("RGB", (256, 192), "orange").save(tmp_path / "previous.tiff")
    Image.new("RGB", (256, 192), "orange").save(tmp_path / "previous2.gif")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    prep.Prep(lambda _: None).run("Resize Only", str(tmp_path), .016384)
    resized = tmp_path / "resized"
    with Image.open(resized / "resize.png") as im:
        assert im.format == "PNG" and im.mode == "RGBA"
        assert im.width < 256 and im.height < 192
        size = im.size
    with Image.open(resized / f"resize{MASK_SUFFIX}.png") as mask:
        assert mask.size == size and mask.getextrema() == (177, 177)
    assert (resized / "resize.txt").read_bytes() == before[tmp_path / "resize.txt"]
    assert (resized / "previous.png").is_file() and (resized / "previous2.png").is_file()
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before
