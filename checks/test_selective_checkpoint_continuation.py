"""Sol follow-up: matched CPU selector/optimizer/EMA checkpoint continuation.

A controlled dense linear effective-weight loss gives known uphill blocks at the
first full probe. This is not a diffusion-quality or CUDA throughput benchmark.
The real numbered-state writer/loader and actual optimizer/selector are used.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fizgig.families import train
from fizgig.families.lora import FamilyLoRA
from fizgig.krea2.driver import Krea2Driver
from fizgig.training.epoch_safety import TransactionalEMA
from fizgig.training.muon import BatchedMuon
from fizgig.training.selective_compensation import compensated_step
from fizgig.training.state_safety import verified_state
from fizgig.web.optimizer_match import input_hash


def make(name, effective):
    torch.manual_seed(317)
    model=torch.nn.Module()
    model.blocks=torch.nn.ModuleList([torch.nn.Linear(4,4,bias=False) for _ in range(28)])
    # FamilyLoRA wraps leaf modules by dotted name.
    for i in range(28):
        model.blocks[i]=torch.nn.Sequential(model.blocks[i])
    model.requires_grad_(False)
    fmt=SimpleNamespace(file_prefix="",kohya=False,down="down",up="up",
                        alpha_key="{prefix}.alpha",save_fused=False)
    layout=SimpleNamespace(description=SimpleNamespace(lora=fmt),
                           lora_target_names=lambda _:tuple(f"blocks.{i}.0" for i in range(28)))
    net=FamilyLoRA(model,layout)
    net.add_trainable(2,2)
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(.1,.25)
    d=Krea2Driver()
    d.set_options({"training_method":"global_replay","selective_block_check":"1"})
    d.configure_selective_global_replay(model,net,effective_score=effective)
    opt=(torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01,foreach=False)
         if name=="adamw" else BatchedMuon(net.parameters(),lr=.00045,weight_decay=.01,
                                          adjust_lr_fn="match_rms_adamw"))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.-.01*step)
    ema=TransactionalEMA(net,.98)
    gen=torch.Generator().manual_seed(901)
    return SimpleNamespace(net=net,driver=d,opt=opt,sched=sched,ema=ema,gen=gen)


def step(run,name,n,compensated):
    d,opt=run.driver,run.opt
    opt.zero_grad(set_to_none=True)
    # Identical realized input in both trajectories, including suspended blocks.
    g=torch.rand((28,4,4),generator=run.gen)*.02+1.
    if n in (8,16,24):
        g[1::2].neg_()
    active=d.selective_active_blocks()
    inactive=[p for i,ps in d._selective_params_by_block.items() if i not in active for p in ps]
    before=input_hash([(p,opt.state.get(p,{})) for p in inactive])
    losses=[((b@a)*g[i]).sum() for i,(a,b) in d._selective_params_by_block.items() if i in active]
    torch.stack(losses).sum().backward()
    d.validate_selective_gradients()
    snapshot=d.selective_snapshot_before_step()
    nominal=[(x["lr"],x["weight_decay"]) for x in opt.param_groups]
    multiplier=d.selective_learning_multiplier() if compensated else 1.
    compensated_step(opt,name,multiplier)
    assert nominal==[(x["lr"],x["weight_decay"]) for x in opt.param_groups]
    assert before==input_hash([(p,opt.state.get(p,{})) for p in inactive])
    run.sched.step()
    run.ema.update()
    d.finish_selective_optimizer_step(snapshot)
    return (input_hash(g), active, None if snapshot is None else snapshot["cosines"],
            d.selective_active_blocks(), multiplier, input_hash(run.net.parameters()),
            input_hash(opt.state_dict()),input_hash(run.ema.state_dict()),run.sched.get_last_lr(),
            input_hash(d.selective_state_dict()))


@pytest.mark.parametrize("name",["adamw","muon"])
@pytest.mark.parametrize("effective",[False,True])
@pytest.mark.parametrize("save_after",[10,15])
@pytest.mark.parametrize("compensated",[False,True])
def test_real_writer_checkpoint_continuation(tmp_path,name,effective,save_after,compensated):
    full=make(name,effective)
    rows=[step(full,name,n,compensated) for n in range(1,25)]
    assert all(len(r[1])==28 for r in rows[:8])
    assert any(len(r[1])<28 for r in rows[8:15])
    assert rows[15][1]==list(range(28))
    assert rows[15][2] is not None
    if compensated:
        assert any(r[4]>1. for r in rows)
    fork=make(name,effective)
    assert [step(fork,name,n,compensated) for n in range(1,save_after+1)]==rows[:save_after]
    path=Path(train._save_state(str(tmp_path),"selective",fork.net,fork.opt,epoch=1,
                               global_step=save_after,arch_id="cpu-test",ema=fork.ema,
                               training_generator=fork.gen,
                               extra={"selective_global_replay":fork.driver.selective_state_dict(),
                                      "scheduler_steps":save_after}))
    assert verified_state(path)
    assert "anchors" not in json.loads((path/"training_state.json").read_text())["selective_global_replay"]
    restored=make(name,effective)
    epoch,global_step,meta=train._load_state(path,restored.net,restored.opt,"cpu","cpu-test")
    assert (epoch,global_step)==(1,save_after)
    restored.driver.load_selective_state_dict(meta["selective_global_replay"])
    restored.gen.set_state(meta["_training_generator_state"])
    restored.ema.load_state_dict(torch.load(path/"ema.pt",map_location="cpu",weights_only=True))
    # Reconstruct the scheduler position from the saved update count, as the
    # real trainer does. The optimizer groups already hold the saved LR.
    restored.sched.last_epoch=meta["scheduler_steps"]
    restored.sched._step_count=meta["scheduler_steps"]+1
    restored.sched._last_lr=[x["lr"] for x in restored.opt.param_groups]
    assert [step(restored,name,n,compensated) for n in range(save_after+1,25)]==rows[save_after:]


def make_tiny_replay(effective,parallel_fixture=False):
    from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT
    torch.manual_seed(371)
    cfg=SingleMMDiTConfig(features=16,tdim=16,txtdim=16,heads=1,multiplier=2,layers=2,
                          patch=1,channels=2,bias=True,txtlayers=1,txtheads=1,txtkvheads=1)
    model=SingleStreamDiT(cfg,attn_mode="torch",split_attn=False).eval().requires_grad_(False)
    fmt=SimpleNamespace(file_prefix="",kohya=False,down="down",up="up",
                        alpha_key="{prefix}.alpha",save_fused=False)
    layout=SimpleNamespace(description=SimpleNamespace(lora=fmt),
                           lora_target_names=lambda _:tuple(f"blocks.{i}.mlp.{name}" for i in range(2)
                                  for name in (("gate","up") if parallel_fixture else ("gate",))))
    net=FamilyLoRA(model,layout)
    net.add_trainable(2,2)
    d=Krea2Driver()
    d.set_options({"training_method":"global_replay","selective_block_check":"1",
                   "selective_score_mode":"astra_reference" if effective else "existing"})
    d.configure_selective_global_replay(model,net,effective_score=d.selective_score_mode=="astra_reference")
    d._optimizer_match_audit=True
    opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01,foreach=False)
    return SimpleNamespace(model=model,net=net,driver=d,opt=opt,ema=TransactionalEMA(net,.98),
                           gen=torch.Generator().manual_seed(470))


def replay_step(run):
    d,opt=run.driver,run.opt
    opt.zero_grad(set_to_none=True)
    latents=torch.randn((1,2,4,4),generator=run.gen)
    cond={"hidden_states":torch.randn((1,3,1,16),generator=run.gen),
          "attention_mask":torch.tensor([[True,True,True]])}
    active=d.selective_active_blocks()
    loss,info=d.training_loss(run.model,latents,cond,run.gen)
    d.backward_training_loss()
    d.validate_selective_gradients()
    grads=input_hash([p.grad for p in run.net.parameters()])
    snapshot=d.selective_snapshot_before_step()
    opt.step()
    run.ema.update()
    d.finish_selective_optimizer_step(snapshot)
    return (float(loss),info["input_hash"],active,grads,None if snapshot is None else snapshot["cosines"],
            input_hash(run.net.parameters()),input_hash(opt.state_dict()),input_hash(run.ema.state_dict()),
            input_hash(d.selective_state_dict()))


@pytest.mark.parametrize("effective",[False,True])
def test_tiny_real_krea_replay_resume_before_probe(tmp_path,effective):
    full=make_tiny_replay(effective)
    prefix=[replay_step(full) for _ in range(15)]
    assert full.driver.selective_probe_due and full.driver.selective_active_blocks()==[0,1]
    path=Path(train._save_state(str(tmp_path),"tiny",full.net,full.opt,epoch=1,global_step=15,
                               arch_id="cpu-test",ema=full.ema,training_generator=full.gen,
                               extra={"selective_global_replay":full.driver.selective_state_dict()}))
    expected=[replay_step(full) for _ in range(3)]
    assert expected[0][4] is not None
    resumed=make_tiny_replay(effective)
    _,_,meta=train._load_state(path,resumed.net,resumed.opt,"cpu","cpu-test")
    resumed.driver.load_selective_state_dict(meta["selective_global_replay"])
    resumed.gen.set_state(meta["_training_generator_state"])
    resumed.ema.load_state_dict(torch.load(path/"ema.pt",map_location="cpu",weights_only=True))
    assert [replay_step(resumed) for _ in range(3)]==expected
