"""CPU-only selected archive identity regressions; no large model required."""
import hashlib

import pytest

from fizgig.krea2 import refined_int4_archive as archive


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    path = tmp_path / "refined.safetensors"
    payload = b"test archive"
    path.write_bytes(payload)
    monkeypatch.setattr(archive, "ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(archive, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
    return path


def test_accept_exact_archive(candidate):
    assert archive.verify_refined_archive(candidate) == candidate.resolve()


def test_reject_wrong_size(candidate):
    candidate.write_bytes(b"short")
    with pytest.raises(ValueError, match="size mismatch"):
        archive.verify_refined_archive(candidate)


def test_reject_same_size_corruption(candidate):
    candidate.write_bytes(b"Test archive")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        archive.verify_refined_archive(candidate)


def test_reject_missing(candidate):
    candidate.unlink()
    with pytest.raises(FileNotFoundError):
        archive.verify_refined_archive(candidate)


def test_reject_directory(tmp_path):
    with pytest.raises(ValueError, match="regular file"):
        archive.verify_refined_archive(tmp_path)


def test_reject_mutation_during_hash(candidate, monkeypatch):
    real_digest = hashlib.file_digest
    def mutate(stream, algorithm):
        result = real_digest(stream, algorithm)
        candidate.write_bytes(b"test archive plus mutation")
        return result
    monkeypatch.setattr(hashlib, "file_digest", mutate)
    with pytest.raises(ValueError, match="changed during verification"):
        archive.verify_refined_archive(candidate)

def test_fixed_qualification_and_resume_identity():
    from fizgig.krea2.refined_int4_archive import (
        qualification_recipe, require_resume_base, ARCHIVE_SHA256,
    )
    kwargs = dict(family="krea2", precision="refined_int4", archive_path="locked.safetensors",
                  global_replay=True, selective=False, optimizer="muon_me", swap=26,
                  auto_batch=False, auto_reclaim=False)
    base = qualification_recipe(**kwargs)
    assert base["archive_sha256"] == ARCHIVE_SHA256
    require_resume_base(base, dict(base))
    for key, value in (("family", "zimage"), ("precision", "auto"), ("archive_path", None),
                       ("global_replay", False), ("selective", True), ("optimizer", "adamw"),
                       ("swap", -1), ("auto_batch", True), ("auto_reclaim", True)):
        with pytest.raises(ValueError):
            qualification_recipe(**{**kwargs, key: value})
    for saved, requested in ((None, base), (base, None),
                             (dict(base, archive_sha256="0"*64), base)):
        with pytest.raises(RuntimeError, match="base identity differs"):
            require_resume_base(saved, requested)
    assert qualification_recipe(**{**kwargs, "precision": "int8", "archive_path": None}) is None

def test_pinned_queue_and_resume_paths_survive_preferences_changes(tmp_path):
    import json
    from fizgig.krea2.refined_int4_archive import pin_launch, pinned_models, PIN_KEY
    values = {"FAMILY_PRECISION": "Refined INT4", "BLOCKS_SWAP": "26"}
    models = {"krea2_raw_dit": str(tmp_path/"raw.safetensors"),
              "krea2_refined_int4": str(tmp_path/"locked.safetensors")}
    pinned = json.loads(json.dumps(pin_launch(values, models)))
    assert PIN_KEY not in values
    new_prefs = {k: str(tmp_path/"different.safetensors") for k in models}
    resolved = {**new_prefs, **pinned_models("krea2", pinned)}
    assert resolved == models
    wrong = dict(pinned, FAMILY_PRECISION="INT8 (8-bit, fastest)")
    with pytest.raises(ValueError, match="differs"):
        pinned_models("krea2", wrong)
    corrupt = dict(pinned)
    corrupt[PIN_KEY] = dict(pinned[PIN_KEY], archive_sha256="0"*64)
    with pytest.raises(ValueError, match="differs"):
        pinned_models("krea2", corrupt)
    assert PIN_KEY not in pin_launch(wrong, models)

