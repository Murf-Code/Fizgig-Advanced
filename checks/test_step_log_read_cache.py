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


def test_progressive_graph_fallback_and_live_updates(tmp_path):
    name = "Progressive-20261213-084518-d6b4a7"
    folder = tmp_path / name / "Progressive"
    work = folder / "work"
    work.mkdir(parents=True)
    (work / "config.json").write_text(json.dumps(dict(optimizer="MuonME", lr=.00045)))
    path = work / "steps.jsonl"
    path.write_text('{"step":1,"epoch":1,"loss":0.3}\n')
    assert log.read(log.graph_path(folder, name))["points"] == [[1, 1, .3, .00045]]
    with path.open("a") as f:
        f.write('{"step":2,"epoch":2,"loss":0.2,"lr":0.02}\n')
    assert log.read(log.graph_path(folder, name))["points"][-1] == [2, 2, .2, .02]
    assert log.read(log.graph_path(folder, "other")) is None
    normal = log.StepLog(folder, name)
    normal.add(1, 1, .1, .02)
    normal.flush()
    assert log.read(log.graph_path(folder, name))["points"] == [[1, 1, .1, .02]]


def test_stage_log_legacy_and_rank_metadata(tmp_path):
    writer = log.StepLog(tmp_path, "staged")
    writer.add_stage(1, "Stage 1 · 1 MP", "polaris_me")
    writer.add(1, 1, .2, .02)
    writer.add_stage(2, "Stage 2 · 0.5 MP", "muon_me", rank=8)
    writer.add(2, 2, .1, .00045)
    writer.flush()
    assert log.read(writer.path)["stages"] == [[1, "Stage 1 · 1 MP", "polaris_me"], [2, "Stage 2 · 0.5 MP", "muon_me", 8]]


def test_handoff_baseline_and_diagnostic_records(tmp_path):
    for legacy in (False, True):
        writer = log.StepLog(tmp_path, "handoff_" + str(legacy))
        writer.add_stage(1, "Stage 1 · 1 MP", "polaris_me")
        writer.add(1, 1, .2)
        writer.add_validation(1, 1, .151701, groups=[.15, .16])
        if not legacy:
            writer.add_handoff_validation(1, 2, "ema", .151098, [], [], snapshot="same")
        writer.add_validation(1, 1, .151098, groups=[.14, .16], phase=None if legacy else "stage_baseline")
        if not legacy:
            writer.add_handoff_validation(1, 2, "frozen", .151098, [], [], snapshot="same")
        writer.add_stage(2, "Stage 2 · 0.5 MP", "puresoap")
        writer.add(2, 2, .1)
        writer.flush()
        result = log.read(writer.path)
        assert len(result["val"]) == 2
        assert result["val"][1][5] == "stage_baseline"
        assert result["val_groups"][0][2] == [.15, .16]
        assert result["val_groups"][1][4] == "stage_baseline"
        assert [d["phase"] for d in result.get("handoff_validation", [])] == ([] if legacy else ["ema", "frozen"])


def test_difficult_images_log_and_checkpoint_rollback(tmp_path):
    writer = log.StepLog(tmp_path, "difficulty")
    writer.add(1, 1, .2)
    writer.add_difficult_images(1, 1, 1, {"average": {"value": 1.0}, "baseline_epoch": None})
    writer.add(2, 2, .1)
    writer.add_difficult_images(2, 2, 2, {"average": {"value": .9}, "baseline_epoch": 2})
    writer.flush()
    assert [r["stage"] for r in log.read(writer.path)["difficult_images"]] == [1, 2]
    restored = log.StepLog(tmp_path, "difficulty", start_step=1)
    assert [r["stage"] for r in log.read(restored.path)["difficult_images"]] == [1]
