from fizgig.web import memory_benchmark as m, geometry_benchmark as g
from fizgig.training import closeout_probe as p


def test_closeout_queue_is_separate(monkeypatch):
    monkeypatch.setattr(p, 'check_r13_sources', lambda: None)
    arms = g.closeout_settings('test', 'out')
    assert len(arms) == 18
    assert sum(int(a['MAX_TRAIN_EPOCHS']) for a in arms) == 63
    assert len(g.full_validation_settings('test', 'out')) == 32
    assert len(g.highres_settings('test', 'out', 26)) == 6
    by = {a['__geometry_compare']: a for a in arms}
    for case, recipe in m.CLOSEOUT_CASES.items():
        a = by[case]
        pre = by[m.highres_arm(case, 'preflight')]
        assert m.quality_combined(case)
        assert m.quality_control(case) is None
        assert pre['OPTIMIZER_ARGS'] == a['OPTIMIZER_ARGS']
        assert pre['NETWORK_DIM'] == a['NETWORK_DIM']
        assert pre['MAX_TRAIN_EPOCHS'] == '2'
        assert a['BLOCKS_SWAP'] == '26' and a['__geometry_park_vae'] is True
        if recipe == 'tsd-legacy':
            assert a['NETWORK_DIM'] == '16' and a['MAX_GRAD_NORM'] == '1.0'
            assert a['OPTIMIZER_ARGS'] == 'magnitude_scale=3 research_r13=legacy'
        elif recipe.startswith('tsd-r13-'):
            assert a['MAX_GRAD_NORM'] == '0' and 'tangent_clip=1.0' in a['OPTIMIZER_ARGS']
        else:
            assert 'research_state_views=False' in a['OPTIMIZER_ARGS']
            assert ('chunk_memory_mib=0' if recipe.endswith('unchunked') else 'chunk_memory_mib=128') in a['OPTIMIZER_ARGS']
    assert m.closeout_partner('hires-closeout-tsd-r13-compact-r32-combined26') == 'hires-closeout-tsd-r13-reference-r32-combined26'


def test_closeout_own_preflight():
    case = 'hires-closeout-polora-bounded-r16-combined26'
    assert 'hires-closeout-polora-bounded-r16-preflight26' in m.highres_gate(case, {})
    assert not m.quality_state_ok(case, dict(optimizer_state=4, state_by_dtype={'torch.float32':4,'torch.float64':8}))
    assert m.quality_state_ok('hires-closeout-tsd-r13-compact-r16-preflight26', dict(optimizer_state=4, state_by_dtype={'torch.float32':4,'torch.float64':8}))


def test_source_hash_guard(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(p, '__file__', str(tmp_path / 'closeout_probe.py'))
    monkeypatch.setattr(p, '_R13', {'reference': ('r', hashlib.sha256(b'correct').hexdigest())})
    import pytest
    with pytest.raises(ValueError, match='Install the exact recovered'):
        p.check_r13_sources()
    (tmp_path / 'r.py').write_bytes(b'correct')
    p.check_r13_sources()
    (tmp_path / 'r.py').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='Install the exact recovered'):
        p.check_r13_sources()

def test_historical_source_exact():
    import hashlib
    from pathlib import Path
    path = Path(p.__file__).with_name('lora_tsd_legacy.py')
    data = path.read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == '481f974d24df96354130683beda7c0e86daa4937'
    assert p.load_r13('legacy').__module__.endswith('lora_tsd_legacy')


def test_remaining_closeout_only(monkeypatch):
    monkeypatch.setattr(p, 'check_r13_sources', lambda: None)
    all_arms = g.closeout_settings('test', 'out')
    arms = g.closeout_settings('test', 'out', remaining_only=True)
    cases = ['hires-closeout-tsd-r13-compact-r32-preflight26',
             'hires-closeout-tsd-r13-compact-r32-combined26']
    assert [a['__geometry_compare'] for a in arms] == cases
    assert arms == [a for a in all_arms if a['__geometry_compare'] in cases]
    assert sum(int(a['MAX_TRAIN_EPOCHS']) for a in arms) == 7
    assert m.highres_arm(cases[1], 'preflight') == cases[0]
    assert cases[0] in m.highres_gate(cases[1], {})
    assert len(all_arms) == 18
    import pytest
    with pytest.raises(ValueError, match='remaining_only'):
        g.closeout_settings('test', 'out', remaining_only='false')
