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
