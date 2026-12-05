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
