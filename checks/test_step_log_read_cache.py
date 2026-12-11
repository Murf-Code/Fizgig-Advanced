import json
import os

import pytest
from fizgig.training import step_log as log


@pytest.fixture(autouse=True)
def clean_cache():
    with log._read_cache_lock:
        log._read_cache.clear()
    yield
    with log._read_cache_lock:
        log._read_cache.clear()


def make_log(path, n=20):
    rows = [{'s': i, 'e': (i-1)//4+1, 'l': i/10, **({'lr': .005} if i%3==0 else {})} for i in range(1,n+1)]
    rows += [{'k':'val','s':n,'e':5,'v':.5,'vt':[.2,.8],'vg':[.5,None,.7],'seg':2},
             {'k':'pf','s':n,'f':.4,'m':.5},
             {'k':'stop','s':n,'e':5,'bs':n-4,'be':4,'v':.3}]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    return path


def test_unchanged_is_cached_and_mutation_isolated(tmp_path, monkeypatch):
    path = make_log(tmp_path/'log')
    original = log._read_uncached(path, 5)
    calls = []
    read = log._read_uncached

    def counted(*args):
        calls.append(args)
        return read(*args)

    monkeypatch.setattr(log, '_read_uncached', counted)
    first = log.read(path, 5)
    assert first == original
    first['best_checkpoint'] = 'local'
    first['val'][0][3][0] = 999
    assert log.read(path, 5) == original and len(calls) == 1
    assert log.read(path, 10) == read(path, 10) and len(calls) == 2


def test_append_rewrite_rotation_removal(tmp_path):
    path = make_log(tmp_path/'log')
    assert log.read(path) == log._read_uncached(path)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'s':21,'e':6,'l':1.2})+'\n')
    assert log.read(path)['steps'] == 21
    make_log(path, 8)
    assert log.read(path)['steps'] == 8
    new = make_log(tmp_path/'new', 13)
    os.replace(new, path)
    assert log.read(path)['steps'] == 13
    path.unlink()
    assert log.read(path) is None


def test_cache_limits_do_not_truncate(tmp_path, monkeypatch):
    monkeypatch.setattr(log, '_READ_CACHE_MAX', 2)
    for i in range(5):
        p = make_log(tmp_path/str(i))
        assert log.read(p) == log._read_uncached(p)
    assert len(log._read_cache) == 2
    monkeypatch.setattr(log, '_READ_CACHE_MAX_POINTS', 1)
    p = make_log(tmp_path/'oversize')
    assert log.read(p) == log._read_uncached(p)
    assert not any(k[0] == os.path.normcase(str(p)) for k in log._read_cache)
