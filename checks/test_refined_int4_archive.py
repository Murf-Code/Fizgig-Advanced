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
