import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fizgig.web import image_loss


@pytest.fixture(autouse=True)
def clean_cache():
    with image_loss._cache_lock:
        image_loss._cache.clear()
    yield
    with image_loss._cache_lock:
        image_loss._cache.clear()


def make_run(tmp_path, name):
    run = tmp_path / name
    log = run / image_loss.LOG
    log.parent.mkdir(parents=True)
    log.write_text(''.join(json.dumps(dict(key=key, epoch=ep, t=.1, loss=loss)) + '\n'
                           for ep in (1, 2) for key, loss in (('a', 1), ('b', 3))), encoding='utf-8')
    return run


def test_lru_retains_complete_history(tmp_path, monkeypatch):
    monkeypatch.setattr(image_loss, '_CACHE_MAX_RUNS', 2)
    a, b, c = [make_run(tmp_path, name) for name in 'abc']
    first = image_loss.residuals(str(a))
    image_loss.residuals(str(b))
    assert image_loss.residuals(str(a)) is first
    image_loss.residuals(str(c))
    assert list(image_loss._cache) == [str(a / image_loss.LOG), str(c / image_loss.LOG)]
    assert image_loss.residuals(str(b)) == first
    assert first['images'][0]['series'] == [[1, -1.0], [2, -1.0]]
    assert first['images'][1]['series'] == [[1, 1.0], [2, 1.0]]


def test_large_history_not_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(image_loss, '_CACHE_MAX_POINTS', 1)
    run = make_run(tmp_path, 'a')
    first = image_loss.residuals(str(run))
    assert not image_loss._cache
    assert image_loss.residuals(str(run)) == first
    assert first['epochs'] == [1, 2]


def test_report_only_update_and_log_append(tmp_path):
    run = make_run(tmp_path, 'a')
    first = image_loss.residuals(str(run))
    (run / image_loss.REPORT).write_text(json.dumps({'epoch': 2, 'images': {'a': {'verdict': 'stuck'}}}), encoding='utf-8')
    second = image_loss.residuals(str(run))
    assert second['images'][0]['verdict'] == 'stuck'
    assert second['images'][0]['series'] == first['images'][0]['series']
    with (run / image_loss.LOG).open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(key='a', epoch=3, t=.1, loss=2)) + '\n')
    assert image_loss.residuals(str(run))['epochs'] == [1, 2, 3]


def test_concurrent_cache_is_bounded(tmp_path):
    runs = [make_run(tmp_path, str(i)) for i in range(12)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda run: image_loss.residuals(str(run)), runs))
    assert all(x == results[0] for x in results)
    assert len(image_loss._cache) == image_loss._CACHE_MAX_RUNS
