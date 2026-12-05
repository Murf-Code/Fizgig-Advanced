from fizgig.dataset import prep_progress


def test_progress_counts_completed_and_skipped_items():
    seen = []
    with prep_progress.reporting(lambda done, total: seen.append((done, total))):
        for item in prep_progress.tracked([1, 2, 3]):
            if item == 2:
                continue
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_progress_does_not_count_stopped_item():
    seen = []
    with prep_progress.reporting(lambda done, total: seen.append((done, total))):
        for item in prep_progress.tracked([1, 2, 3]):
            if item == 2:
                break
    assert seen == [(0, 3), (1, 3)]


def test_progress_snapshot_and_phase_preserve_total(monkeypatch):
    from fizgig.web import prep_jobs as jobs
    monkeypatch.setattr(jobs, "_job", {"state": "running", "folder": "", "log": "", "kind": "mask",
                                      "progress": {"done": 0, "total": 4, "offset": 0, "extra": 4}})
    jobs._progress(4, 4)
    first = jobs.status()["progress"]
    assert first["done"] == 4 and first["total"] + first["extra"] == 8
    jobs._phase("Watermark exclusions", offset=4, total=4)
    second = jobs.status()["progress"]
    assert second["offset"] + second["done"] == 4
    assert second["offset"] + second["total"] == 8
    jobs._progress(1, 4)
    assert second["done"] == 0


def test_prep_reservation_rejects_detector_jobs(monkeypatch):
    import pytest
    from fizgig.web import prep_jobs as jobs
    from fizgig.dataset import detector_import, watermark_install
    monkeypatch.setattr(detector_import, "status", lambda: {"state": "running"})
    monkeypatch.setattr(watermark_install, "status", lambda: {"state": "idle"})
    with pytest.raises(ValueError, match="detector conversion"):
        with jobs._reserve_prep():
            pytest.fail("must not reserve prep while converting")
    monkeypatch.setattr(detector_import, "status", lambda: {"state": "idle"})
    monkeypatch.setattr(watermark_install, "status", lambda: {"state": "running"})
    with pytest.raises(ValueError, match="detector conversion"):
        with jobs._reserve_prep():
            pytest.fail("must not reserve prep while installing")
    monkeypatch.setattr(watermark_install, "status", lambda: {"state": "idle"})
    with jobs._reserve_prep():
        pass
