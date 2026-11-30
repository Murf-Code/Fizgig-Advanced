import struct
import threading
import torch
import pytest
from fizgig.training import selective_effective_parallel as par
from fizgig.training.selective_effective_score import pair_terms,block_score
from test_selective_effective_exact import fixture,bits
from test_selective_checkpoint_continuation import make_tiny_replay,replay_step
from fizgig.families import train
from pathlib import Path

def test_pool_exact_order_and_threads(monkeypatch):
    monkeypatch.setattr(par,"cpu_budget",lambda:4)
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        g=torch.Generator().manual_seed(77)
        with par.ReferenceScorer(4) as scorer:
            assert scorer.workers==4
            for i in range(36):
                pairs=[fixture(g,17,19,4,(i+j)%12,torch.float32) for j in range(8)]
                serial=[pair_terms(*a) for a in pairs]
                parallel=scorer.block(pairs)
                assert [bits(x) for x in serial]==[bits(x) for x in parallel]
                assert bits(block_score(serial))==bits(block_score(parallel))
        assert torch.get_num_threads()==1
        assert not any(t.name.startswith("astra-reference") for t in threading.enumerate())
    finally:
        torch.set_num_threads(old)

def test_pool_budget_and_failure_cleanup(monkeypatch):
    monkeypatch.setattr(par,"cpu_budget",lambda:1)
    assert par.ReferenceScorer(4).workers==1
    for bad in ("3","0","bad"):
        with pytest.raises(ValueError): par.requested_workers(bad)
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(par,"cpu_budget",lambda:4)
    def fail(*args): raise RuntimeError("sentinel")
    monkeypatch.setattr(par,"pair_terms",fail)
    try:
        with pytest.raises(RuntimeError,match="sentinel"):
            with par.ReferenceScorer(4) as scorer:
                a=fixture(torch.Generator().manual_seed(7),9,10,2,0)
                scorer.block([a]*8)
        assert not any(t.name.startswith("astra-reference") for t in threading.enumerate())
    finally:
        torch.set_num_threads(old)

def test_parallel_real_replay_resume(tmp_path,monkeypatch):
    # Four workers are requested; each tiny block has two LoRA pairs so
    # actual concurrent work is exercised (see fixture extension below).
    monkeypatch.setattr(par,"cpu_budget",lambda:4)
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        serial=make_tiny_replay(True,parallel_fixture=True)
        fork=make_tiny_replay(True,parallel_fixture=True)
        fork.driver._effective_reference_workers=4
        rows=[replay_step(serial) for _ in range(18)]
        assert [replay_step(fork) for _ in range(15)]==rows[:15]
        path=Path(train._save_state(str(tmp_path),"parallel",fork.net,fork.opt,epoch=1,
                                   global_step=15,arch_id="cpu-test",ema=fork.ema,training_generator=fork.gen,
                                   extra={"selective_global_replay":fork.driver.selective_state_dict()}))
        resumed=make_tiny_replay(True,parallel_fixture=True)
        # Resume serial -> parallel or parallel -> serial is the same policy.
        _,_,meta=train._load_state(path,resumed.net,resumed.opt,"cpu","cpu-test")
        resumed.driver.load_selective_state_dict(meta["selective_global_replay"])
        resumed.gen.set_state(meta["_training_generator_state"])
        resumed.ema.load_state_dict(torch.load(path/"ema.pt",map_location="cpu",weights_only=True))
        assert [replay_step(resumed) for _ in range(3)]==rows[15:]
    finally:
        torch.set_num_threads(old)
