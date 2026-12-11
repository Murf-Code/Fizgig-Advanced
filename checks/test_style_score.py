"""Style scoring shares a training-picture bank without mixing runs or paired scores."""
import os

import numpy as np

from fizgig.web import gallery_likeness as gl
from fizgig.web import gallery_style as gs


def _png(p):
    p.write_bytes(b"x")
    return p


def test_style_images_skip_masks_and_cap(tmp_path, monkeypatch):
    for i in range(10):
        _png(tmp_path / f"{i:02d}.png")
    from fizgig.dataset.masks import MASK_SUFFIX
    _png(tmp_path / f"03{MASK_SUFFIX}.png")
    monkeypatch.setattr(gs, "MAX_IMAGES", 4)
    got = gs._images(str(tmp_path))
    assert len(got) == 4 and got[0].endswith("00.png") and got[-1].endswith("09.png")
    assert not any(MASK_SUFFIX in g for g in got)


def test_style_pass_scores_only_its_previews_once_and_keeps_paired(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "TOP_K", 1)
    monkeypatch.setattr(gs, "_cached", lambda: True)
    data, samples = tmp_path / "data", tmp_path / "sample"
    data.mkdir(), samples.mkdir()
    a, b = (_png(data / name) for name in ("a.png", "b.png"))
    first, second, other = (_png(samples / name) for name in (
        "run_e000001_00_20261210220000_77.png", "run_e000002_00_20261210220000_77.png", "other_e000001_00_20261210220000_77.png"))
    for p in (first, second, other):
        os.utime(p, (1, 1))
    gl.merge_paired(str(samples), {first.name: {"score": 0.5, "image": "a.png", "index": 0}})
    paired = gl.read(str(samples))["paired"]
    vec = {str(a): np.array([1.0, 0.0]), str(b): np.array([0.0, 1.0]),
           str(first): np.array([0.8, 0.6]), str(second): np.array([1.0, 0.0])}
    seen = []

    def embed(p):
        seen.append(p)
        return vec[p]

    monkeypatch.setattr(gs, "_embed", embed)
    # One worker pass: entry + two preview checks, then stop before waiting.
    live = iter((True, True, True, False))
    monkeypatch.setattr(gs, "_live", lambda *a: next(live))
    gs._worker(str(samples), "run", str(data), 1)
    scores = gs.read(str(samples), "run")["scores"]
    assert scores[second.name] > scores[first.name]
    assert set(scores) == {first.name, second.name} and str(other) not in seen
    assert gl.read(str(samples))["paired"] == paired
    assert len(list(samples.glob(".style_bank_*.npz"))) == 1
    assert set(seen) == set(vec)
    seen.clear()
    live = iter((True, False))
    gs._worker(str(samples), "run", str(data), 2)
    assert gs.read(str(samples), "run")["scores"] == scores
    assert not seen  # same bank and preview scores; no embeddings rebuilt


def test_style_bank_rebuilds_after_file_at_same_path_changes(tmp_path, monkeypatch):
    data, samples = tmp_path / "data", tmp_path / "sample"
    data.mkdir(), samples.mkdir()
    p = _png(data / "same.png")
    monkeypatch.setattr(gs, "_embed", lambda x: np.array([os.path.getsize(x), 0.0]))
    assert gs._bank(str(samples), str(data), lambda msg: None).tolist() == [[1.0, 0.0]]
    p.write_bytes(b"a changed picture")
    assert gs._bank(str(samples), str(data), lambda msg: None).tolist() == [[17.0, 0.0]]


def test_shown_score_bands():
    assert gs.show(0.775) < 0.3 and 0.55 < gs.show(0.878) < 0.7 and gs.show(0.93) >= 0.85
    assert gs.show(0.5) == 0 and gs.show(0.99) == 1
