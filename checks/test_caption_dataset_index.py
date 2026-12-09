"""Large dataset metadata cache: correctness is more important than stale speed."""
from pathlib import Path
import os

from fizgig.web.caption_index import FolderIndex


def test_persistent_index_reuses_unchanged_and_not_changed_files(tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    db = tmp_path / "index.sqlite3"
    for i in range(1000):
        (folder / f"{i}.txt").write_text(f"caption {i}", encoding="utf-8")
    reads = []
    def reader(path):
        reads.append(path)
        return Path(path).read_text(encoding="utf-8")
    def scan():
        with FolderIndex(db, folder) as index:
            return {n: index.read(n, "caption", reader) for n in index.names}
    first = scan()
    assert len(reads) == 1000
    assert scan() == first
    assert len(reads) == 1000
    (folder / "0.txt").write_text("changed", encoding="utf-8")
    (folder / "1.txt").unlink()
    (folder / "new.txt").write_text("added", encoding="utf-8")
    result = scan()
    assert result["0.txt"] == "changed" and result["new.txt"] == "added"
    assert "1.txt" not in result
    assert len(reads) == 1002


def test_caption_change_does_not_invalidate_dimensions(tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    db = tmp_path / "index.sqlite3"
    (folder / "a.png").write_bytes(b"fake image")
    (folder / "a.txt").write_text("original", encoding="utf-8")
    with FolderIndex(db, folder) as index:
        assert index.read("a.png", "size", lambda _: [500, 600]) == [500, 600]
        assert index.read("a.txt", "caption", lambda _: "original") == "original"
    (folder / "a.txt").write_text("new longer caption", encoding="utf-8")
    def forbidden(_):
        raise AssertionError("unchanged image was reopened")
    with FolderIndex(db, folder) as index:
        assert index.read("a.png", "size", forbidden) == [500, 600]
        assert index.read("a.txt", "caption", lambda p: Path(p).read_text()) == "new longer caption"
        assert index.read("missing.txt", "caption", forbidden) is None


def test_unavailable_cache_falls_back_to_files(tmp_path):
    (tmp_path / "a.txt").write_text("source", encoding="utf-8")
    with FolderIndex(tmp_path / "missing" / "index.sqlite3", tmp_path) as index:
        assert index.read("a.txt", "caption", lambda p: Path(p).read_text()) == "source"


def test_batch_reads_keep_order_deduplicate_and_reuse_cache(tmp_path):
    from threading import Event
    import pytest

    folder = tmp_path / "dataset"
    folder.mkdir()
    db = tmp_path / "index.sqlite3"
    for i in range(80):
        (folder / f"{i}.txt").write_text(str(i), encoding="utf-8")
    calls = []
    def reader(path):
        calls.append(path)
        return Path(path).read_text(encoding="utf-8")
    requests = [(f"{i}.txt", "caption", reader) for i in range(80)]
    requests += [("0.txt", "caption", reader), ("missing.txt", "caption", reader)]
    expected = [str(i) for i in range(80)] + ["0", None]
    with FolderIndex(db, folder) as index:
        assert index.read_many(requests) == expected
        assert len(calls) == 80
    with FolderIndex(db, folder) as index:
        assert index.read_many(requests) == expected
        assert len(calls) == 80
        cancel = Event()
        cancel.set()
        with pytest.raises(InterruptedError):
            index.read_many(requests, cancel)


def test_index_same_scan_reads_atomic_replacement(tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    path = folder / "a.txt"
    path.write_text("old", encoding="utf-8")
    reader = lambda p: Path(p).read_text(encoding="utf-8")
    with FolderIndex(tmp_path / "index.sqlite3", folder) as index:
        assert index.read("a.txt", "caption", reader) == "old"
        other = folder / "replacement"
        other.write_text("new", encoding="utf-8")
        os.replace(other, path)
        assert index.read("a.txt", "caption", reader) == "new"


def test_index_retries_read_when_caption_is_replaced_mid_read(tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    path = folder / "a.txt"
    path.write_text("old", encoding="utf-8")
    seen = []
    def reader(p):
        text = Path(p).read_text(encoding="utf-8")
        seen.append(text)
        if len(seen) == 1:
            replacement = folder / "replacement"
            replacement.write_text("new", encoding="utf-8")
            os.replace(replacement, path)
        return text
    with FolderIndex(tmp_path / "index.sqlite3", folder) as index:
        assert index.read("a.txt", "caption", reader) == "new"
        assert seen == ["old", "new"]
    with FolderIndex(tmp_path / "index.sqlite3", folder) as index:
        assert index.read("a.txt", "caption", lambda _: (_ for _ in ()).throw(AssertionError("cache miss"))) == "new"


def test_index_prunes_removed_and_renamed_metadata_without_touching_other_folders(tmp_path):
    import sqlite3

    folder = tmp_path / "dataset"
    other = tmp_path / "other"
    folder.mkdir()
    other.mkdir()
    db = tmp_path / "index.sqlite3"
    for directory in (folder, other):
        (directory / "a.txt").write_text("a", encoding="utf-8")
        (directory / "b.txt").write_text("b", encoding="utf-8")
        with FolderIndex(db, directory) as index:
            for name in index.names:
                index.read(name, "caption", lambda p: Path(p).read_text())
                index.read(name, "size", lambda _: 1)
    (folder / "a.txt").unlink()
    (folder / "b.txt").rename(folder / "c.txt")
    with FolderIndex(db, folder) as index:
        key = index.key
        assert not index.rows
        assert index.read("c.txt", "caption", lambda p: Path(p).read_text()) == "b"
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT name, kind FROM metadata_v1 WHERE folder=?", (key,)).fetchall() == [("c.txt", "caption")]
        assert conn.execute("SELECT count(*) FROM metadata_v1 WHERE folder!=?", (key,)).fetchone()[0] == 4
    (folder / "a.txt").write_text("new", encoding="utf-8")
    with FolderIndex(db, folder) as index:
        assert index.read("a.txt", "caption", lambda p: Path(p).read_text()) == "new"
