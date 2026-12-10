"""Exhaustive small CPU ring suffix scheduling over sparse/dense layouts."""
import json

import pytest
import torch
from torch import nn

from fizgig.krea2.offloading import LoRAStreamOffloader


@pytest.mark.parametrize("stream_count,ring",[(1,1),(2,2),(3,1),(3,2),(6,2),(6,3),(6,4)])
@torch.no_grad()
def test_varying_suffix_boundaries_and_ordinary_wrap(stream_count,ring,monkeypatch):
    blocks=nn.ModuleList([nn.Linear(8,8,bias=False) for _ in range(8)]).requires_grad_(False)
    for i,b in enumerate(blocks):
        b.weight.copy_(torch.eye(8)*(1+i/16))
    reference=[b.weight.clone() for b in blocks]
    off=LoRAStreamOffloader("forge-layout",blocks,8,stream_count,False,torch.device("cpu"),
                           ring_size=ring,use_pinned_memory=False)
    try:
        off.prepare_block_devices_before_forward(blocks)
        masters={i:t.clone() for i,t in off.cpu_flat.items()}
        loads=[]
        submit=off.copier.submit
        def observed(key,*args,**kwargs):
            loads.append(key)
            return submit(key,*args,**kwargs)
        monkeypatch.setattr(off.copier,"submit",observed)
        x=torch.arange(8,dtype=torch.float32)[None]/8
        starts=list(range(8))+list(reversed(range(8)))+[7,7,0,4,2,6,6,0]
        total=0
        for start in starts:
            loads.clear()
            y=x
            expected=x
            for w in reference[start:]:
                expected=torch.nn.functional.linear(expected,w)
            # Independently calculate mandatory loads for the fixed modulo
            # mapping. Since the suffix is contiguous in streamed ranks,
            # every needed block is loaded at most once in a scoped pass.
            owners=list(off.in_slot)
            mandatory=0
            for j,blk in enumerate(off.stream_idx):
                if blk>=start and owners[j%off.B]!=blk:
                    mandatory+=1
                    owners[j%off.B]=blk
            with off.latent_forge_forward(start):
                for i in range(start,len(blocks)):
                    off.wait_for_block(i)
                    y=blocks[i](y)
                    off.submit_move_blocks_forward(blocks,i)
            assert torch.equal(y,expected)
            assert all(i>=start for i in loads)
            assert len(loads)==len(set(loads))==mandatory
            assert off.in_slot==owners
            assert off._latent_forge_start is None
            total+=len(loads)
        # Ordinary inference still wraps to the head after consuming tail.
        y=x
        for i,b in enumerate(blocks):
            off.wait_for_block(i)
            y=b(y)
            off.submit_move_blocks_forward(blocks,i)
        expected=x
        for w in reference:
            expected=torch.nn.functional.linear(expected,w)
        assert torch.equal(y,expected)
        assert off.in_slot==off.stream_idx[:off.B]
        assert all(torch.equal(t,masters[i]) for i,t in off.cpu_flat.items())
        assert off.transfers["d2h_bytes"]==0
        print("LATENT_FORGE_RING_LAYOUT "+json.dumps(dict(stream_count=stream_count,ring=ring,
              passes=len(starts),loads=total,streamed=off.stream_idx),sort_keys=True))
    finally:
        off.retire()


@torch.no_grad()
def test_incomplete_or_out_of_order_suffix_is_fail_closed():
    for incomplete in (True,False):
        blocks=nn.ModuleList([nn.Linear(8,8,bias=False) for _ in range(8)]).requires_grad_(False)
        off=LoRAStreamOffloader("forge-order",blocks,8,4,False,torch.device("cpu"),
                               ring_size=2,use_pinned_memory=False)
        try:
            off.prepare_block_devices_before_forward(blocks)
            with pytest.raises(RuntimeError,match="incomplete|out of order"):
                with off.latent_forge_forward(0):
                    if not incomplete:
                        off.wait_for_block(off.stream_idx[-1])
            assert off.epoch_ring_poisoned
            with pytest.raises(RuntimeError,match="restart required"):
                with off.latent_forge_forward(0):
                    pytest.fail("poisoned ring accepted")
        finally:
            off.retire()
