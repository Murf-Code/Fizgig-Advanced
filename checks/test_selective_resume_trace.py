import json
from pathlib import Path
import pytest
import torch
from test_selective_checkpoint_continuation import make
from fizgig.training import selective_resume_trace as trace
from fizgig.training.selective_compensation import compensated_step
from fizgig.web.optimizer_match import input_hash
from fizgig.families import train
from compare_selective_trace import compare,read_trace

def traced_step(run,n):
    d,opt=run.driver,run.opt
    opt.zero_grad(set_to_none=True)
    g=torch.rand((28,4,4),generator=run.gen)*.02+1.
    if n in (8,16,24): g[1::2].neg_()
    active=d.selective_active_blocks()
    losses=[((b@a)*g[i]).sum() for i,(a,b) in d._selective_params_by_block.items() if i in active]
    torch.stack(losses).sum().backward()
    d.validate_selective_gradients()
    params=run.net.parameters()
    row,unused=trace.before(d,opt,params,"adamw",input_hash(g),n)
    snap=d.selective_snapshot_before_step()
    compensated_step(opt,"adamw",d.selective_learning_multiplier())
    d.finish_selective_optimizer_step(snap)
    run.sched.step()
    run.ema.update()
    return trace.after(row,unused,d,opt,params,"adamw",run.ema,run.sched,run.gen)

def write(path,rows):
    path.write_text("\n".join("INFO "+trace.MARKER+json.dumps(r) for r in rows),encoding="utf-8")

def test_trace_resume_and_first_difference(tmp_path):
    control=make("adamw",True)
    reference=[traced_step(control,n) for n in range(1,19)]
    fork=make("adamw",True)
    assert [traced_step(fork,n) for n in range(1,16)]==reference[:15]
    path=Path(train._save_state(str(tmp_path),"trace",fork.net,fork.opt,epoch=1,global_step=15,
                    arch_id="cpu-test",ema=fork.ema,training_generator=fork.gen,
                    extra={"selective_global_replay":fork.driver.selective_state_dict(),"scheduler_steps":15}))
    resumed=make("adamw",True)
    _,_,meta=train._load_state(path,resumed.net,resumed.opt,"cpu","cpu-test")
    resumed.driver.load_selective_state_dict(meta["selective_global_replay"])
    resumed.gen.set_state(meta["_training_generator_state"])
    resumed.ema.load_state_dict(torch.load(path/"ema.pt",map_location="cpu",weights_only=True))
    resumed.sched.last_epoch=15
    resumed.sched._step_count=16
    resumed.sched._last_lr=[x["lr"] for x in resumed.opt.param_groups]
    suffix=[traced_step(resumed,n) for n in range(16,19)]
    c,r=tmp_path/"control.log",tmp_path/"resumed.log"
    write(c,reference); write(r,suffix)
    result=compare(c,r)
    assert result["trace_match"] and result["probe_compared"] and result["reactivation_compared"]
    suffix[1]["input"]="different"
    write(r,suffix)
    assert compare(c,r)["first_mismatch"]=={"update":17,"fields":["input"]}
    write(r,[suffix[0],suffix[0]])
    with pytest.raises(ValueError,match="duplicate"): read_trace(r)
    write(r,[suffix[0],suffix[2]])
    with pytest.raises(ValueError,match="noncontiguous"): read_trace(r)
