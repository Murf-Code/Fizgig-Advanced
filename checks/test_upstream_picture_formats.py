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
