"""Hardware-only Latent Forge CUDA qualification.

CPU CI collects/skips these tests. Run with CUDA_LAUNCH_BLOCKING unset.
The asynchronous ring stress deliberately leaves work outstanding between
passes; the end-to-end test exercises the actual Latent Forge prediction path.
"""
import json
import os
import time

import pytest
import torch
from torch import nn

from fizgig.krea2.offloading import (LoRAStreamOffloader, BlockSwapConfig,
                                     _DirectCopier, _StagedCopier)
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_latent_forge_prefix import late
from test_latent_forge_internal import _cases

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                               reason="requires real asynchronous CUDA hardware")


def _device():
    assert os.environ.get("CUDA_LAUNCH_BLOCKING","0") != "1", "disable CUDA_LAUNCH_BLOCKING for transfer qualification"
    return torch.device("cuda",torch.cuda.current_device())


def _check_policy(off,pinned):
    expected=_DirectCopier if pinned else _StagedCopier
    assert isinstance(off.copier,expected), (
        f"requested {expected.__name__}, actually {type(off.copier).__name__}; "
        "host-memory fallback is not a qualification of the requested policy")


@pytest.mark.parametrize("ring",[1,2])
@pytest.mark.parametrize("pinned",[False,True],ids=["staged","direct"])
@torch.no_grad()
def test_cuda_ring_async_suffix_stress(ring,pinned):
    device=_device()
    # Distinct integer weights, exact binary fractions, enough bytes to
    # exercise DMA, but small enough for modest GPUs. Sparse streaming.
    blocks=nn.ModuleList([nn.Linear(256,256,bias=False) for _ in range(8)]).requires_grad_(False)
    for i,b in enumerate(blocks):
        b.weight.copy_(torch.eye(256)*(1+i/16))
    reference=[b.weight.detach().clone().to(device) for b in blocks]
    off=LoRAStreamOffloader("latent-forge-cuda",blocks,8,4,False,device,
                           ring_size=ring,use_pinned_memory=pinned)
    try:
        off.prepare_block_devices_before_forward(blocks)
        _check_policy(off,pinned)
        masters={i:t.clone() for i,t in off.cpu_flat.items()}
        x=torch.arange(256,device=device,dtype=torch.float32)[None]/256
        expected=[]
        for start in (0,2,6,6,4,0,7,7,1,5)*8:
            y=x
            for w in reference[start:]:
                y=torch.nn.functional.linear(y,w)
            expected.append(y)
        torch.cuda.synchronize(device)
        actual=[]
        starts=(0,2,6,6,4,0,7,7,1,5)*8
        before=dict(off.transfers)
        # No host read or device-wide fence until the end of this sequence.
        # Delay compute after the wait, so an ungated slot overwrite can
        # corrupt a previous pass even if the CPU has already moved on.
        for start in starts:
            y=x
            with off.latent_forge_forward(start):
                for i in range(start,len(blocks)):
                    off.wait_for_block(i)
                    if off.is_stream[i] and hasattr(torch.cuda,"_sleep"):
                        torch.cuda._sleep(200_000)
                    y=blocks[i](y)
                    off.submit_move_blocks_forward(blocks,i)
            actual.append(y)
        off.fence_epoch_ring()
        assert all(torch.equal(a,e) for a,e in zip(actual,expected))
        assert all(torch.equal(t,masters[i]) for i,t in off.cpu_flat.items())
        assert off.transfers["d2h_bytes"]==0
        print("LATENT_FORGE_CUDA_STRESS "+json.dumps(dict(ring=ring,pinned=pinned,passes=len(starts),
              delay_supported=hasattr(torch.cuda,"_sleep"),h2d_copies=off.transfers["h2d_copies"]-before["h2d_copies"],
              device=torch.cuda.get_device_name(device)),sort_keys=True))
    finally:
        off.retire()


@pytest.mark.parametrize("ring",[1,2])
@pytest.mark.parametrize("pinned",[False,True],ids=["staged","direct"])
def test_cuda_latent_forge_native_cycle(late,ring,pinned,monkeypatch):
    device=_device()
    assert torch.cuda.is_bf16_supported(), "Krea 2 native BF16 qualification requires BF16-capable CUDA"
    cpu,name,channels,cond=late
    model=cpu.model
    model.to(device)
    b=FamilyBackend(cpu.network,device=device)
    base=b.read_factor(name)
    bank=_cases((b,name,channels,cond),7100,24)
    ds=random_factor_directions(base,count=8,seed=82)
    snapshot={n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
    def run(predict):
        return solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],predict,
                           scheme="one_sided",step=.25,damping=.001,radius=8.,
                           gate=LossGate(.002,.10))
    ref=run(b.predictor(name))
    reference=b.predict(bank[0],target_name=name,candidate=base+.5)
    torch.cuda.synchronize(device)
    model.to("cpu")
    model.enable_block_swap(4,BlockSwapConfig(device,supports_backward=False,h2d_only=True,
                            ring_size=ring,use_pinned_memory=pinned,match_classic_vram=False))
    off=model.offloader
    try:
        model.move_to_device_except_swap_blocks(device)
        model.switch_block_swap_for_inference()
        _check_policy(off,pinned)
        b=FamilyBackend(cpu.network,device=device)
        bank=_cases((b,name,channels,cond),7100,24)
        masters={i:t.clone() for i,t in off.cpu_flat.items()}
        assert torch.equal(b.predict(bank[0],target_name=name,candidate=base+.5),reference)
        loads=[]
        submit=off.copier.submit
        def observed(key,*args,**kwargs):
            loads.append(key)
            return submit(key,*args,**kwargs)
        monkeypatch.setattr(off.copier,"submit",observed)
        with b.prefix_predictor(name) as p:
            assert torch.equal(p(base+.5,bank[0]),reference)
            loads.clear()
            assert torch.equal(p(base+.5,bank[0]),reference)
            assert loads==[]
        def measured(cached):
            off.fence_epoch_ring()
            torch.cuda.reset_peak_memory_stats(device)
            before=dict(off.transfers)
            start=time.perf_counter()
            if cached:
                with b.prefix_predictor(name) as p:
                    result=run(p)
                    hits=p.hits
                    retained=p.peak_retained_bytes
            else:
                result=run(b.predictor(name))
                hits=retained=0
            off.fence_epoch_ring()
            return result,dict(**{k:v-before[k] for k,v in off.transfers.items()},
                   hits=hits,cache_bytes=retained,seconds=time.perf_counter()-start,
                   peak_allocated=torch.cuda.max_memory_allocated(device),
                   peak_reserved=torch.cuda.max_memory_reserved(device))
        full,a=measured(False)
        cached,z=measured(True)
        for result in (full,cached):
            assert torch.equal(result.factor,ref.factor)
            assert result.selection==ref.selection and result.confirmation==ref.confirmation
            assert result.accepted==ref.accepted
        expected_hits=32+6*sum("skipped" not in x for x in cached.selection)+6*int(cached.confirmation is not None)
        assert z["hits"]==expected_hits
        assert 0<z["h2d_bytes"]<a["h2d_bytes"]
        assert z["d2h_bytes"]==a["d2h_bytes"]==0
        assert all(torch.equal(t,masters[i]) for i,t in off.cpu_flat.items())
        assert all(torch.equal(t.detach().cpu(),snapshot[n]) for n,t in model.state_dict().items())
        print("LATENT_FORGE_CUDA_CYCLE "+json.dumps(dict(ring=ring,pinned=pinned,
              accepted=cached.accepted,full=a,cached=z,device=torch.cuda.get_device_name(device),
              torch=torch.__version__,cuda=torch.version.cuda),sort_keys=True))
    finally:
        off.retire()


@pytest.mark.parametrize("pinned",[False,True],ids=["staged","direct"])
@torch.no_grad()
def test_cuda_interrupted_suffix_never_reuses_slot(pinned):
    device=_device()
    blocks=nn.ModuleList([nn.Linear(128,128,bias=False) for _ in range(8)]).requires_grad_(False)
    off=LoRAStreamOffloader("latent-forge-failure",blocks,8,4,False,device,
                           ring_size=2,use_pinned_memory=pinned)
    try:
        off.prepare_block_devices_before_forward(blocks)
        _check_policy(off,pinned)
        x=torch.ones(1,128,device=device)
        with pytest.raises(RuntimeError,match="injected"):
            with off.latent_forge_forward(5):
                off.wait_for_block(5)
                if hasattr(torch.cuda,"_sleep"):
                    torch.cuda._sleep(200_000)
                pending=blocks[5](x)
                # Deliberately fail after launching compute but before the
                # free event is recorded. Neither slot may be recycled.
                raise RuntimeError("injected failure with outstanding CUDA work")
        assert off.epoch_ring_poisoned
        before=dict(off.transfers)
        with pytest.raises(RuntimeError,match="restart required"):
            with off.latent_forge_forward(0):
                pytest.fail("poisoned ring accepted another pass")
        assert off.transfers==before
        torch.cuda.synchronize(device)
        assert torch.isfinite(pending).all()
    finally:
        off.retire()
