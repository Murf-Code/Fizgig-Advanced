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

def test_accept_archive_with_different_handle_metadata(candidate, monkeypatch):
    """Reproduce stat(path) vs fstat(fd) discrepancies without Windows."""
    import os
    from types import SimpleNamespace
    real_fstat = os.fstat
    def handle_stat(fd):
        st = real_fstat(fd)
        return SimpleNamespace(st_dev=0, st_ino=0, st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns, st_ctime_ns=st.st_ctime_ns+100)
    monkeypatch.setattr(os, "fstat", handle_stat)
    assert archive.verify_refined_archive(candidate) == candidate.resolve()


def test_reject_archive_path_identity_change(candidate, monkeypatch):
    import os
    from types import SimpleNamespace
    real_stat = os.stat
    real_digest = hashlib.file_digest
    changed = False
    def digest(stream, algorithm):
        nonlocal changed
        result = real_digest(stream, algorithm)
        changed = True
        return result
    def path_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if changed and str(path) == str(candidate):
            return SimpleNamespace(st_dev=st.st_dev, st_ino=st.st_ino+1,
                st_size=st.st_size, st_mtime_ns=st.st_mtime_ns, st_ctime_ns=st.st_ctime_ns)
        return st
    monkeypatch.setattr(hashlib, "file_digest", digest)
    monkeypatch.setattr(os, "stat", path_stat)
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
    assert qualification_recipe(**{**kwargs, "swap": -1}, allow_auto_swap=True) == base
    assert qualification_recipe(**{**kwargs, "swap": -1, "selective": True}, allow_auto_swap=True) == base
    with pytest.raises(ValueError):
        qualification_recipe(**{**kwargs, "global_replay": False, "selective": True})
    with pytest.raises(ValueError):
        qualification_recipe(**{**kwargs, "swap": -2}, allow_auto_swap=True)
    assert qualification_recipe(**{**kwargs, "global_replay": False}) == base
    for replay in (False, True):
        assert qualification_recipe(**{**kwargs, "global_replay": replay, "auto_reclaim": True}) == base
        assert archive.auto_recipe(global_replay=replay, selective=False, optimizer="muon_me",
            rank=32, alpha=32, auto_batch=False, auto_reclaim=True)
    assert base["archive_sha256"] == ARCHIVE_SHA256
    require_resume_base(base, dict(base))
    for key, value in (("family", "zimage"), ("precision", "auto"), ("archive_path", None),
                       ("optimizer", "unknown.CustomOptimizer"),
                       ("swap", -1), ("auto_batch", True)):
        with pytest.raises(ValueError):
            qualification_recipe(**{**kwargs, key: value})
    for saved, requested in ((None, base), (base, None),
                             (dict(base, archive_sha256="0"*64), base)):
        with pytest.raises(RuntimeError, match="base identity differs"):
            require_resume_base(saved, requested)
    assert qualification_recipe(**{**kwargs, "precision": "int8", "archive_path": None}) is None

@pytest.mark.parametrize("label", ["Refined INT4", "refined_int4", "  REFINED INT4  "])
def test_pinned_queue_and_resume_paths_survive_preferences_changes(tmp_path, label):
    import json
    from fizgig.krea2.refined_int4_archive import pin_launch, pinned_models, PIN_KEY
    values = {"FAMILY_PRECISION": label, "BLOCKS_SWAP": "26"}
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



def test_server_edit_retains_authoritative_pin(tmp_path):
    from fizgig.krea2.refined_int4_archive import pin_launch, preserve_edit_pin, PIN_KEY, pinned_models
    values = {"FAMILY_PRECISION": "Refined INT4", "BLOCKS_SWAP": "26"}
    models = {"krea2_raw_dit": str(tmp_path/"raw"), "krea2_refined_int4": str(tmp_path/"packed")}
    prior = pin_launch(values, models)
    for history in (None, prior):
        edited = preserve_edit_pin("krea2", {**values, "MAX_TRAIN_EPOCHS": 4, PIN_KEY: {}},
                                   prior, history_values=history)
        assert pinned_models("krea2", edited) == models
        assert edited["MAX_TRAIN_EPOCHS"] == 4
    with pytest.raises(ValueError):
        preserve_edit_pin("krea2", {"FAMILY_PRECISION": "Auto"}, prior)


def test_resume_plan_binding_and_anchor_release():
    import torch
    from fizgig.krea2.refined_int4_archive import resolve_saved_base, release_restored_anchors
    for p in ("int8", "refined_int4"):
        saved = {"precision": p, "swap": 26}
        assert resolve_saved_base("auto", -1, saved) == (p, 26)
        with pytest.raises(ValueError):
            resolve_saved_base(p, 22, saved)
    anchors = {"0": torch.zeros(4)}
    meta = {"selective_global_replay": {"anchors": anchors, "version": 2},
            "_global_rng_state": {"selective_anchors": anchors, "other": 1}}
    release_restored_anchors(meta)
    assert meta == {"selective_global_replay": {"version": 2}, "_global_rng_state": {"other": 1}}


@pytest.mark.parametrize("rank,alpha,mp", [(0,32,1.),(32.5,32,1.),(32,-1,1.),(32,32,0.),(32,32,float("nan"))])
def test_qualification_workload_rejection(rank,alpha,mp):
    from fizgig.krea2.refined_int4_archive import qualify_workload
    with pytest.raises(ValueError):
        qualify_workload(rank,alpha,mp)
    qualify_workload(32,32,1.048576)


@pytest.mark.parametrize("rank,alpha,mp", [(16,8,.25),(64,64,1.048576),(128,64,2.),(256,0,3.)])
def test_valid_workload_not_artificially_capped(rank, alpha, mp):
    archive.qualify_workload(rank, alpha, mp, actual_bucket_mp=mp*1.1)
    assert archive.auto_recipe(global_replay=True, selective=False, optimizer="muon_me",
        rank=rank, alpha=alpha, auto_batch=False, auto_reclaim=False)


@pytest.mark.parametrize("has_archive", [False, True])
def test_auto_queue_pins_candidate_presence_and_manual_swap(tmp_path, monkeypatch, has_archive):
    raw = tmp_path/"raw"
    raw.write_bytes(b"raw")
    packed = tmp_path/"packed"
    if has_archive:
        packed.write_bytes(b"pack")
    monkeypatch.setattr(archive, "ARCHIVE_BYTES", 4)
    models = {"krea2_raw_dit": str(raw), "krea2_refined_int4": str(packed)}
    vals = {"FAMILY_PRECISION": "Auto (fits your free VRAM)", "BLOCKS_SWAP": "Auto (detect from GPU)"}
    pinned = archive.pin_launch(vals, models)
    expected = dict(models, krea2_refined_int4=str(packed) if has_archive else "")
    assert archive.pinned_models("krea2", pinned) == expected
    assert pinned[archive.PIN_KEY]["swap"] == -1
    replacement = tmp_path/"replacement"
    replacement.write_bytes(b"pack")
    edited = archive.preserve_edit_pin("krea2", dict(vals, MAX_TRAIN_EPOCHS=3), pinned)
    assert {**models, "krea2_refined_int4": str(replacement),
            **archive.pinned_models("krea2", edited)} == expected
    with pytest.raises(ValueError, match="differs"):
        archive.preserve_edit_pin("krea2", dict(vals, BLOCKS_SWAP="22"), pinned)
    # All legal resolved layouts are accepted; the actual saved swap is sealed.
    for n in (0, 18, 22, 26):
        base = archive.qualification_recipe(family="krea2", precision="refined_int4",
            archive_path=str(packed), global_replay=True, selective=False,
            optimizer="muon_me", swap=n, auto_batch=False, auto_reclaim=False)
        archive.require_resume_base(base, base)
        assert archive.resolve_saved_base("auto", -1, {"precision": "refined_int4", "swap": n}) == ("refined_int4", n)


def test_catalog_optimizers_are_not_precision_restricted():
    from fizgig.training.optimizers import _CATALOG
    for opt in _CATALOG:
        for replay,selective in ((False,False),(True,False),(True,True)):
            assert archive.packed_optimizer_supported(opt)
            assert archive.auto_recipe(global_replay=replay,selective=selective,optimizer=opt,
                rank=32,alpha=32,auto_batch=False,auto_reclaim=True)
            assert archive.qualification_recipe(family="krea2",precision="refined_int4",
                archive_path="locked",global_replay=replay,selective=selective,optimizer=opt,
                swap=26,auto_batch=False,auto_reclaim=True)
