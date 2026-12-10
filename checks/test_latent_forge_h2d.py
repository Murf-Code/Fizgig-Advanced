"""Real Krea H2D ring residency plus Latent Forge prefix on CPU.

CPU copy engine is synchronous; this verifies scheduling and parity, not
CUDA event timing, pinned/pageable staging, or GPU transfer throughput.
"""
import json
import time

import pytest
import torch

from fizgig.krea2.offloading import BlockSwapConfig
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_latent_forge_prefix import late
from test_latent_forge_internal import _cases


def _stream(backend, ring, *, backward=False, h2d=True):
    m=backend.model
    m.enable_block_swap(4,BlockSwapConfig(torch.device("cpu"),supports_backward=backward,
                         h2d_only=h2d,ring_size=ring,match_classic_vram=False))
    m.switch_block_swap_for_inference()
    return m.offloader


@pytest.mark.parametrize("ring",[1,2])
def test_h2d_suffix_cycle_parity_and_actual_transfer_counts(late,ring,monkeypatch):
    b,name,channels,cond=late
    base=b.read_factor(name)
    bank=_cases(late,7100,24)
    ds=random_factor_directions(base,count=8,seed=82)
    snapshot={n:t.clone() for n,t in b.model.state_dict().items()}
    def run(predict):
        return solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],predict,
                           scheme="one_sided",step=.25,damping=.001,radius=8.,
                           gate=LossGate(.002,.10))
    ref=run(b.predictor(name))
    c=bank[0]
    edited=base+.5
    prediction=b.predict(c,target_name=name,candidate=edited)
    off=_stream(b,ring)
    b=FamilyBackend(b.network,device="cpu")
    bank=_cases((b,name,channels,cond),7100,24)
    c=bank[0]
    masters={i:t.clone() for i,t in off.cpu_flat.items()}
    assert torch.equal(b.predict(c,target_name=name,candidate=edited),prediction)
    loads=[]
    original=off.copier.submit
    def submitted(key,*args,**kwargs):
        loads.append(key)
        return original(key,*args,**kwargs)
    monkeypatch.setattr(off.copier,"submit",submitted)
    with b.prefix_predictor(name) as p:
        assert torch.equal(p(edited,c),prediction)
        loads.clear()
        assert torch.equal(p(edited,c),prediction)
        assert all(i>=p.boundary for i in loads)
        # The last streamed block is already resident after the capture.
        # Repeated one-stream-block suffix should require no weight loads.
        assert len(loads)==0
    def measured(cached):
        loads.clear()
        start=dict(off.transfers)
        t=time.perf_counter()
        if cached:
            with b.prefix_predictor(name) as p:
                result=run(p)
                hits=p.hits
        else:
            result=run(b.predictor(name))
            hits=0
        delta={k:v-start[k] for k,v in off.transfers.items()}
        return result,dict(**delta,hits=hits,seconds=time.perf_counter()-t),list(loads)
    full,a,_=measured(False)
    cached,z,loads=measured(True)
    for result in (full,cached):
        assert torch.equal(result.factor,ref.factor)
        assert result.selection==ref.selection and result.confirmation==ref.confirmation
        assert result.accepted==ref.accepted
    assert z["hits"]>=32
    assert 0<z["h2d_copies"]<a["h2d_copies"]
    assert z["h2d_bytes"]<a["h2d_bytes"]
    assert a["d2h_bytes"]==z["d2h_bytes"]==0
    assert a["d2h_copies"]==z["d2h_copies"]==0
    assert all(torch.equal(t,masters[i]) for i,t in off.cpu_flat.items())
    assert all(torch.equal(t,snapshot[n]) for n,t in b.model.state_dict().items())
    assert all(p.grad is None for p in b.model.parameters())
    print("LATENT_FORGE_H2D "+json.dumps(dict(ring=ring,accepted=cached.accepted,
          streamed=off.stream_idx,full=a,cached=z),sort_keys=True))


def test_h2d_suffix_failure_poisons_ring_and_restores_adapter(late,monkeypatch):
    b,name,channels,cond=late
    off=_stream(b,2)
    b=FamilyBackend(b.network,device="cpu")
    base=b.read_factor(name)
    c=_cases((b,name,channels,cond),7200,1)[0]
    p=b.prefix_predictor(name)
    p(base,c)
    def fail(*args,**kwargs):
        raise RuntimeError("injected streamed block failure")
    monkeypatch.setattr(b.model.blocks[7],"forward",fail)
    with pytest.raises(RuntimeError,match="injected"):
        p(base+.5,c)
    assert p.closed and p.cache is None
    assert off.epoch_ring_poisoned
    assert off._latent_forge_start is None
    # Direct resident factor observation: backend correctly refuses reads
    # or predictions on the poisoned stream.
    factor=b.network.wrapped[name].adapters[b.adapter_name][1].weight
    assert torch.equal(factor,base)
    with pytest.raises(RuntimeError,match="restart required"):
        b.predict(c,target_name=name,candidate=base)


@pytest.mark.parametrize("backward,h2d",[(True,True),(False,False)])
def test_reject_nonqualified_stream(late,backward,h2d):
    b,_,_,_=late
    _stream(b,2,backward=backward,h2d=h2d)
    with pytest.raises(ValueError,match="forward-only H2D ring"):
        FamilyBackend(b.network,device="cpu")
