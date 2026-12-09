"""Allocator regression checks, runnable without torch or CUDA.

Adapted from shootthesound/Fizgig checks/test_memsim_allocator.py at 3c3e95c8cc74f5dc900489ebf9b6843356039efe.
Apache-2.0. The original expandable-pool tests are preserved; classic pool
coverage is added for Advanced. Full fake-model checks are a separate phase.
"""

import random

import memsim_allocator as M

GB, MB, PAGE = M.GB, M.MB, M.PAGE


def _blocks(p):
    b, out = p.tail, []
    while b is not None:
        out.append(b)
        b = b.prev
    return out[::-1]


def _check(p, reserved):
    off = mapped = 0
    bl = _blocks(p)
    for i, b in enumerate(bl):
        assert b.off == off
        off += b.size
        if b.mapped:
            mapped += b.size
        else:
            assert b.free and b.off % PAGE == 0 and b.size % PAGE == 0     # holes are whole pages
        if i:
            assert not (bl[i - 1].free and b.free and bl[i - 1].mapped == b.mapped)   # neighbours merged
    assert off == p.end and mapped == reserved
    assert {id(e[4]) for e in p.free} == {id(b) for b in bl if b.free and b.mapped}
    assert {id(e[2]) for e in p.holes} == {id(b) for b in bl if not b.mapped}


def test_expandable_empty_cache_gives_back_free_pages_anywhere():
    """PyTorch's expandable segments unmap every whole free page on empty_cache, not only those at the end (a freed
    block in the middle of the segment stayed reserved in the old model: Flux 3's epoch peak read 5 GB high)."""
    p, res = M._Pool(False, True, lambda n: None), 0
    blocks = []
    for _ in range(3):
        b, g = p.alloc(GB)
        res += g
        blocks.append(b)
    p.release(blocks[1])
    res -= p.empty_cache()
    _check(p, res)
    assert res == 2 * GB
    b, g = p.alloc(GB // 2)                 # the lowest hole first, mapping only what it needs
    res += g
    assert (b.off, g) == (GB, GB // 2)
    b, g = p.alloc(GB)                      # too big for what is left of the hole: the end
    res += g
    assert (b.off, g) == (3 * GB, GB)
    _check(p, res)


def test_allocator_invariants_random():
    rng = random.Random(7)
    for trial in range(60):
        p, res, live = M._Pool(trial % 3 == 0, True, lambda n: None), 0, []
        for _ in range(250):
            r = rng.random()
            if r < 0.5 or not live:
                s = M._round(rng.randint(1, M.SMALL) if p.small else
                             rng.choice([rng.randint(1, 50) * MB + rng.randint(0, 4095), rng.randint(1, 3000) * MB]))
                b, g = p.alloc(s)
                res += g
                live.append(b)
                assert not b.free and b.mapped and b.size >= s
            elif r < 0.9:
                p.release(live.pop(rng.randrange(len(live))))
            else:
                res -= p.empty_cache()
            _check(p, res)
        for b in live:
            p.release(b)
        res -= p.empty_cache()
        assert res == 0 and p.end == 0


def test_classic_pool_reuses_and_merges_split_blocks():
    p = M._Pool(False, False, lambda n: None)
    a, g = p.alloc(4 * MB)
    assert g == M.LARGE_BUFFER
    b, g = p.alloc(4 * MB)
    assert g == 0 and a.seg == b.seg
    p.release(a)
    assert p.empty_cache() == 0  # b still occupies this segment
    p.release(b)
    assert p.empty_cache() == M.LARGE_BUFFER
    assert not p.free


def test_classic_pool_rounds_large_segments_and_returns_cache():
    p = M._Pool(False, False, lambda n: None)
    a, g = p.alloc(11 * MB)
    assert g == 12 * MB
    p.release(a)
    assert p.empty_cache() == 12 * MB
    assert not p.free


def test_small_pool_rounding_and_reuse():
    p = M._Pool(True, False, lambda n: None)
    assert M._round(1) == 512
    assert M._round(513) == 1024
    a, g = p.alloc(M._round(513))
    assert g == M.SMALL_BUFFER
    p.release(a)
    b, g = p.alloc(1024)
    assert g == 0
    p.release(b)
    assert p.empty_cache() == M.SMALL_BUFFER


def test_capacity_limited_card_retries_after_reclaiming_other_pool():
    for expandable in (False, True):
        card = M.SimulatedCard(24 * MB, expandable=expandable)
        card.allocate("small", MB)
        card.release("small")
        card.allocate("large", 24 * MB)
        assert card.allocated == card.reserved == 24 * MB
        assert card.ooms == 0
        card.release("large")
        card.empty_cache()
        assert card.allocated == card.reserved == 0


def test_card_oom_preserves_live_storage_and_tracks_phase_peaks():
    import pytest
    for expandable in (False, True):
        card = M.SimulatedCard(32 * MB, expandable=expandable)
        card.allocate("weights", 24 * MB)
        with pytest.raises(M.SimulatedOOM):
            card.allocate("too_big", 12 * MB)
        assert card.allocated == card.reserved == 24 * MB
        assert card.ooms == 1
        card.allocate("workspace", 8 * MB) if expandable else None
        if expandable:
            card.release("workspace")
        card.reset_peaks()
        assert card.peak_allocated == 24 * MB
        assert card.total_peak_allocated == (32 if expandable else 24) * MB
        card.release("weights")
        card.empty_cache()
        assert card.allocated == card.reserved == 0


def test_card_rejects_bad_keys_and_tracks_empty_storage():
    import pytest
    card = M.SimulatedCard(2 * MB)
    card.allocate("zero", 0)
    assert card.allocated == card.reserved == 0
    with pytest.raises(ValueError):
        card.allocate("zero", 512)
    with pytest.raises(ValueError):
        card.allocate("bad", -1)
    with pytest.raises(KeyError):
        card.release("missing")
    card.release("zero")
    card.allocate("zero", 513)
    assert card.allocated == 1024 and card.reserved == 2 * MB


def test_capacity_limited_random_traces_remain_consistent():
    rng = random.Random(81)
    for expandable in (False, True):
        card = M.SimulatedCard(96 * MB, expandable=expandable)
        live = {}
        for i in range(3000):
            if not live or rng.random() < .65:
                size = rng.choice((513, MB, 3 * MB, 11 * MB, 32 * MB))
                try:
                    card.allocate(i, size)
                except M.SimulatedOOM:
                    pass
                else:
                    live[i] = M._round(size)
            else:
                key = rng.choice(tuple(live))
                card.release(key)
                del live[key]
            if rng.random() < .1:
                card.empty_cache()
            assert card.allocated == sum(live.values())
            assert card.allocated <= card.reserved <= card.capacity_bytes
        for key in live:
            card.release(key)
        card.empty_cache()
        assert card.reserved == card.allocated == 0
