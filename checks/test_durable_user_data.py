"""Power-loss and corrupt JSON regression tests (no CUDA or web server)."""
import json
from pathlib import Path

import pytest

from fizgig import user_data as ud


def test_rotates_three_distinct_valid_generations(tmp_path):
    path = tmp_path / "prefs.json"
    for n in range(5):
        ud.write_json(path, {"n": n})
    assert ud.read_json(path) == {"n": 4}
    assert [json.loads(Path(p).read_bytes()) for p in ud._backups(str(path))] == [
        {"n": 3}, {"n": 2}, {"n": 1}]
    ud.write_json(path, {"n": 4})
    ud.write_json(path, {"n": 4})
    assert len({Path(p).read_bytes() for p in ud._backups(str(path))}) == 3


@pytest.mark.parametrize("bad", [b"", b"\\x00", b'{"rank":', b"null", b"[]", b"not json"])
def test_bad_primary_recovers_and_preserves_bytes(tmp_path, bad):
    path = tmp_path / "web_state.json"
    ud.write_json(path, {"rank": 32})
    ud.write_json(path, {"rank": 64})
    path.write_bytes(bad)
    assert ud.read_json(path) == {"rank": 32}
    assert json.loads(path.read_bytes()) == {"rank": 32}
    assert [p.read_bytes() for p in tmp_path.glob("web_state.json.corrupt.*")] == [bad]


def test_missing_primary_recovers_and_bad_backup_is_skipped(tmp_path):
    path = tmp_path / "prefs.json"
    for n in range(4):
        ud.write_json(path, {"n": n})
    path.unlink()
    Path(str(path) + ".bak").write_text("broken")
    assert ud.read_json(path) == {"n": 1}


def test_legacy_tmp_only_used_as_last_resort(tmp_path):
    path = tmp_path / "prefs.json"
    tmp = Path(str(path) + ".tmp")
    tmp.write_text('{"n": 99}')
    assert ud.read_json(path) == {"n": 99}
    ud.write_json(path, {"n": 1})
    tmp.write_text('{"n": 100}')
    assert ud.read_json(path) == {"n": 1}
    path.write_text("")
    assert ud.read_json(path) == {"n": 99}


def test_unrecoverable_bytes_preserved_before_new_defaults(tmp_path):
    path = tmp_path / "prefs.json"
    path.write_bytes(b"damaged")
    assert ud.read_json(path, dict, {}) == {}
    ud.write_json(path, {"new": True})
    assert ud.read_json(path) == {"new": True}
    assert [p.read_bytes() for p in tmp_path.glob("prefs.json.corrupt.*")] == [b"damaged"]


def test_intentional_empty_queue_is_not_recovered(tmp_path):
    path = tmp_path / "web_queue.json"
    ud.write_json(path, [{"id": "old"}])
    ud.write_json(path, [])
    assert ud.read_json(path, list, None) == []


def test_failed_primary_replace_preserves_committed_data(tmp_path, monkeypatch):
    path = tmp_path / "prefs.json"
    ud.write_json(path, {"n": 1})
    replace = ud.os.replace

    def fail_primary(src, dest):
        if Path(dest) == path:
            raise OSError("simulated replace failure")
        return replace(src, dest)

    monkeypatch.setattr(ud.os, "replace", fail_primary)
    with pytest.raises(OSError):
        ud.write_json(path, {"n": 2})
    assert ud.read_json(path) == {"n": 1}
    assert not list(tmp_path.glob(".fizgig-save-*.tmp"))


def test_failed_flush_preserves_committed_data(tmp_path, monkeypatch):
    path = tmp_path / "prefs.json"
    ud.write_json(path, {"n": 1})

    def fail_sync(fd):
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(ud.os, "fsync", fail_sync)
    with pytest.raises(OSError):
        ud.write_json(path, {"n": 2})
    assert ud.read_json(path) == {"n": 1}
    assert not list(tmp_path.glob(".fizgig-save-*.tmp"))


def test_permission_error_does_not_read_as_defaults(tmp_path, monkeypatch):
    path = tmp_path / "prefs.json"
    def fail_read(p):
        raise PermissionError("simulated inaccessible settings")
    monkeypatch.setattr(ud, "_raw", fail_read)
    with pytest.raises(PermissionError):
        ud.read_json(path, dict, {})
    with pytest.raises(PermissionError):
        ud.write_json(path, {})


def test_unserializable_data_does_not_rotate_or_replace(tmp_path):
    path = tmp_path / "prefs.json"
    ud.write_json(path, {"n": 1})
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(TypeError):
        ud.write_json(path, {"bad": object()})
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("old", ["1.5", 1.5, "1.50", " 1.5 "])
def test_legacy_vram_margin_migrates_once(tmp_path, old):
    path = tmp_path / "prefs.json"
    original = {"vram_margin_gb": old, "sample_every": 5, "other": {"x": 1}}
    ud.write_json(path, original)
    migrated = ud.read_training_prefs(path)
    assert migrated == {**original, "vram_margin_gb": "0.3", "_vram_margin_default_v2": True}
    assert ud.read_json(path) == migrated
    assert json.loads(Path(str(path) + ".bak").read_bytes()) == original
    # Deliberately selecting 1.5 after the migration is respected.
    ud.write_json(path, {**migrated, "vram_margin_gb": "1.5"})
    assert ud.read_training_prefs(path)["vram_margin_gb"] == "1.5"


@pytest.mark.parametrize("old", ["0", "0.5", "2", 0.75, None])
def test_margin_migration_keeps_other_choices(tmp_path, old):
    path = tmp_path / "prefs.json"
    ud.write_json(path, {"vram_margin_gb": old, "x": 42})
    assert ud.read_training_prefs(path) == {
        "vram_margin_gb": old, "x": 42, "_vram_margin_default_v2": True}


def test_margin_migration_marks_new_install(tmp_path):
    path = tmp_path / "prefs.json"
    prefs = ud.read_training_prefs(path)
    assert prefs == {"_vram_margin_default_v2": True}
    ud.write_json(path, {**prefs, "vram_margin_gb": "1.5"})
    assert ud.read_training_prefs(path)["vram_margin_gb"] == "1.5"


def test_margin_migration_write_failure_preserves_saved_settings(tmp_path, monkeypatch):
    path = tmp_path / "prefs.json"
    old = {"vram_margin_gb": "1.5", "other": "keep"}
    ud.write_json(path, old)
    def fail(*args, **kwargs):
        raise OSError("simulated write failure")
    monkeypatch.setattr(ud, "write_json", fail)
    assert ud.read_training_prefs(path) == old
    assert ud.read_json(path) == old
