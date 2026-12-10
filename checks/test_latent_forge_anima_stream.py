"""Anima's synchronous frozen-weight stream with exact Latent Forge prefix reuse."""
import json
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.anima import driver as D
from fizgig.anima.model import Anima
from fizgig.families.lora import LoRALinear
from fizgig.families.quant import _quantize_one
from fizgig.families.registry import get
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_latent_forge_internal import _cases


def _make(monkeypatch,family,precision):
    monkeypatch.setattr(D,"DTYPE",torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        dit=Anima(**{**D.DIT_CONFIG,"max_img_h":64,"max_img_w":64,"max_frames":4,
                    "model_channels":64,"crossattn_emb_channels":24,"adaln_lora_dim":16,
                    "num_blocks":4,"num_heads":4,"use_llm_adapter":False}).float().eval()
        for prm in dit.parameters():
            if prm.dim()>1 and float(prm.abs().sum())==0:
                nn.init.normal_(prm,std=.05)
        dit.requires_grad_(False)
        ctx=torch.randn(1,7,24)
        monkeypatch.setattr(D.AnimaDriver,"_context",staticmethod(lambda dit,cond,device:ctx.to(device)))
        driver=get(family).load_driver()
        if precision=="int8":
            for block in dit.blocks:
                for m in block.modules():
                    if type(m) is nn.Linear:
                        _quantize_one(m,driver,"int8",torch.device("cpu"))
        name="blocks.3.mlp.layer2"
        layer=LoRALinear(dit.blocks[3].mlp.layer2)
        layer.add("lora",2,2.,True)
        dit.blocks[3].mlp.layer2=layer
        dit.eval()
    return FamilyBackend(SimpleNamespace(dit=dit,driver=driver,wrapped={name:layer}),device="cpu"),name,16,{}


@pytest.mark.parametrize("family",["anima","anima_29b"])
@pytest.mark.parametrize("precision",["fp32","int8"])
def test_anima_stream_prefix_native_parity(monkeypatch,family,precision):
    n=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b,name,channels,cond=_make(monkeypatch,family,precision)
        model=b.model
        base=b.read_factor(name)
        bank=_cases((b,name,channels,cond),8300,24)
        ds=random_factor_directions(base,count=8,seed=82)
        before={n:t.clone() for n,t in model.state_dict().items()}
        buffers={n:t.clone() for n,t in model.named_buffers()}
        def run(predict):
            return solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],predict,
                               scheme="one_sided",step=.25,damping=.001,radius=8.,
                               gate=LossGate(.002,.10))
        reference=run(b.predictor(name))
        prediction=b.predict(bank[0],target_name=name,candidate=base+.25)
        b.driver.enable_block_swap(model,2,"cpu",supports_backward=False)
        stream=model._frozen_block_stream
        masters=[(m,m.weight,m.weight.clone()) for m in stream.modules]
        b=FamilyBackend(b.network,device="cpu")
        bank=_cases((b,name,channels,cond),8300,24)
        assert torch.equal(b.predict(bank[0],target_name=name,candidate=base+.25),prediction)
        with b.prefix_predictor(name) as p:
            assert p.boundary==3
            assert torch.equal(p(base+.25,bank[0]),prediction)
            count=stream.forward_transfers["blocks"]
            assert torch.equal(p(base+.25,bank[0]),prediction)
            assert stream.forward_transfers["blocks"]-count==1
        def measured(cached):
            start=dict(stream.forward_transfers)
            t=time.perf_counter()
            if cached:
                with b.prefix_predictor(name) as p:
                    result=run(p)
                    hits=p.hits
            else:
                result=run(b.predictor(name))
                hits=0
            return result,dict(**{k:v-start[k] for k,v in stream.forward_transfers.items()},
                               hits=hits,seconds=time.perf_counter()-t)
        full,a=measured(False)
        cached,z=measured(True)
        for result in (full,cached):
            assert torch.equal(result.factor,reference.factor)
            assert result.selection==reference.selection and result.confirmation==reference.confirmation
            assert result.accepted==reference.accepted
        assert a["blocks"]-z["blocks"]==2*z["hits"]
        assert 0<z["bytes"]<a["bytes"]
        assert all(m.weight is w and torch.equal(w,v) for m,w,v in masters)
        assert all(torch.equal(t,before[n]) for n,t in model.state_dict().items())
        assert all(torch.equal(t,buffers[n]) for n,t in model.named_buffers())
        assert all(p.grad is None for p in model.parameters())
        print("LATENT_FORGE_ANIMA_STREAM "+json.dumps(dict(family=family,precision=precision,
              accepted=cached.accepted,full=a,cached=z),sort_keys=True))
    finally:
        torch.set_num_threads(n)


def test_anima_reject_backward_stream(monkeypatch):
    b,_,_,_=_make(monkeypatch,"anima","fp32")
    b.driver.enable_block_swap(b.model,2,"cpu",supports_backward=True)
    with pytest.raises(ValueError,match="exclusive forward-only"):
        FamilyBackend(b.network,device="cpu")
