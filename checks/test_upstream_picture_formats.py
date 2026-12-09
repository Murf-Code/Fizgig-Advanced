"""Regression coverage for AVIF support and training-readable mask inputs.

Adapted from upstream shootthesound/Fizgig commits 3c3e95c8, 05a73a51
and 74c337df (Apache-2.0). The production fixes already exist in Advanced.
"""

import os

from PIL import Image
from fizgig.dataset import prep, detail_crops
from fizgig.dataset.automask import pictures
from fizgig.dataset.picture_formats import training_extensions

def test_resize_lists_and_reads_avif(tmp_path):
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / "a.avif")
    files = prep.image_files(str(tmp_path))
    assert [os.path.basename(f) for f in files] == ["a.avif"]
    assert prep.load_image(files[0]).size == (64, 48)


def test_detail_crops_take_avif_pictures(tmp_path):
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / "a.avif")
    Image.new("RGB", (64, 48), (10, 200, 10)).save(tmp_path / "b.png")
    (tmp_path / "a-masklabel.png").write_bytes(b"")
    assert sorted(detail_crops.pictures(str(tmp_path))) == ["a.avif", "b.png"]


def test_make_masks_lists_every_training_format(tmp_path):
    exts = sorted(training_extensions())
    for i, e in enumerate(exts):
        (tmp_path / f"p{i}{e}").write_bytes(b"")
    (tmp_path / "p0-masklabel.png").write_bytes(b"")
    (tmp_path / "p0.txt").write_bytes(b"")
    got = {os.path.basename(p) for p in pictures(str(tmp_path))}
    assert got == {f"p{i}{e}" for i, e in enumerate(exts)}


def test_caption_media_matches_training_formats(tmp_path):
    import pytest
    from fizgig.web import captions, server
    from fizgig.scripts import batch_caption

    expected = {"p" + e for e in training_extensions()}
    for name in expected | {"extra.gif", "extra.tiff", "extra.webm", "p-masklabel.png", "p.txt"}:
        (tmp_path / name).touch()
    assert captions.IMAGE_EXTS == batch_caption.IMAGE_EXTENSIONS == set(training_extensions())
    assert {os.path.basename(p) for p in captions.media_files(str(tmp_path), clips=False)} == expected
    assert set(training_extensions()) <= server.MEDIA
    for name in expected:
        assert captions.selected_media(str(tmp_path), [str(tmp_path / name)]) == [str(tmp_path / name)]
    for name in ("extra.gif", "extra.tiff", "extra.webm", "p-masklabel.png"):
        with pytest.raises(ValueError, match="not a supported"):
            captions.selected_media(str(tmp_path), [str(tmp_path / name)])


def test_missing_configured_turbo_preview_is_reported(tmp_path):
    from fizgig.families import form, launch
    from fizgig.families.registry import get

    desc = get("anima")
    speed = desc.preview_speed()
    assert speed and speed.pref_key
    missing = str(tmp_path / "missing.safetensors")
    values = {**form.DEFAULTS, "SAMPLE_ENABLED": True}
    def problems(path, enabled=True):
        st = form.inputs(desc, {**values, "SAMPLE_ENABLED": enabled},
                         models={speed.pref_key: path}, python="python", repo_dir=str(tmp_path),
                         image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path))
        return launch.start_problems(desc, st)

    assert any("file is missing" in p and missing in p for p in problems(missing))
    assert not any("file is missing" in p and missing in p for p in problems(missing, False))
    assert not any("file is missing" in p and speed.name in p for p in problems(""))
    assert missing in form.state(desc, values, speed_missing=missing)["notes"]["TURBO_MISSING"]


def test_mixed_case_training_extensions_and_literal_stems(tmp_path):
    from fizgig.dataset.image_dataset import glob_images
    from fizgig.web import captions

    names = ["plain.JpG", "bracket[1].AvIf", "mixed.PnG", "upper.WEBP"]
    for name in names + ["mixed-masklabel.PnG", ".hidden.JPG", "movie.Mp4", "other.TiF"]:
        (tmp_path / name).touch()
    (tmp_path / "directory.JpG").mkdir()
    for name in names:
        (tmp_path / (os.path.splitext(name)[0] + ".txt")).touch()
    assert glob_images(str(tmp_path), caption_extension=".txt") == sorted(str(tmp_path / n) for n in names)
    assert glob_images(str(tmp_path)) == sorted(str(tmp_path / n) for n in names)
    assert glob_images(str(tmp_path), base="bracket[1]") == [str(tmp_path / "bracket[1].AvIf")]
    assert glob_images(str(tmp_path), base="missing") == []
    assert glob_images(str(tmp_path), extra_extensions=(".mp4",)) == sorted(
        str(tmp_path / n) for n in names + ["movie.Mp4"])
    resized = tmp_path / "resized"
    resized.mkdir()
    (resized / "mixed.png").touch()
    assert str(tmp_path / "mixed.PnG") not in glob_images(str(tmp_path))
    assert set(os.path.basename(p) for p in captions.media_files(str(tmp_path), clips=False)) >= set(names)


def test_prep_stats_include_all_conversion_inputs(tmp_path):
    for name in ("a.AvIf", "b.GiF", "c.TiF", "d.PnG"):
        Image.new("RGB", (64, 48), (100, 120, 140)).save(tmp_path / name)
    (tmp_path / "e.jpg").mkdir()
    Image.new("L", (64, 48), 255).save(tmp_path / "d-masklabel.png")
    assert len(prep.image_files(str(tmp_path))) == 4
    assert prep.source_stats(str(tmp_path)) == (4, 64 * 48, (64, 48))
    assert set(training_extensions()) <= prep.IMAGE_EXTENSIONS


def test_write_all_captions_uses_training_formats(tmp_path, monkeypatch):
    from fizgig.web import server
    from fizgig.web import caption_review

    monkeypatch.setattr(server, "append_log", lambda *_: None)
    monkeypatch.setattr(caption_review, "is_caption_locked", lambda *_: False)
    stems = []
    for i, ext in enumerate(training_extensions()):
        stem = f"photo_{i}"
        stems.append(stem)
        (tmp_path / (stem + ext)).touch()
    (tmp_path / "other.gif").touch()
    (tmp_path / "not_a_photo.jpg").mkdir()
    (tmp_path / "photo_0-masklabel.png").touch()
    result = server.write_all_captions("test caption", str(tmp_path), ".txt")
    assert result["written"] == len(stems)
    assert {p.stem for p in tmp_path.glob("*.txt")} == set(stems)
    assert all((tmp_path / (stem + ".txt")).read_text() == "test caption" for stem in stems)
    assert server.write_all_captions("new caption", str(tmp_path), ".txt") == {
        "exists": len(stems), "total": len(stems)}


def test_detail_crop_listing_matches_training_extensions(tmp_path):
    for i, suffix in enumerate(training_extensions()):
        (tmp_path / (str(i) + suffix)).touch()
    (tmp_path / "extra.gif").touch()
    (tmp_path / "0-masklabel.png").touch()
    assert set(detail_crops.pictures(str(tmp_path))) == {
        str(i) + suffix for i, suffix in enumerate(training_extensions())
    }


def test_only_real_resized_images_supersede_training_originals(tmp_path):
    from fizgig.dataset.image_dataset import glob_images, superseded_stems

    resized = tmp_path / "resized"
    resized.mkdir()
    for stem in ("keep", "replace"):
        Image.new("RGB", (64, 48)).save(tmp_path / (stem + ".AvIf"))
        (tmp_path / (stem + ".txt")).write_text("original caption")
    (resized / "keep.PNG").mkdir()
    (resized / "keep-masklabel.PNG").touch()
    (resized / ".hidden.JPG").touch()
    Image.new("RGB", (32, 24)).save(resized / "replace.PnG")
    (resized / "replace.txt").write_text("resized caption")

    assert superseded_stems(str(tmp_path)) == {"replace"}
    assert glob_images(str(tmp_path), caption_extension=".txt") == [str(tmp_path / "keep.AvIf")]
    assert glob_images(str(resized), caption_extension=".txt") == [str(resized / "replace.PnG")]
