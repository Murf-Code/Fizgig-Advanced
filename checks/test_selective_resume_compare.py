import json
from pathlib import Path
import shutil
import pytest
import torch
from compare_selective_resume import compare,equal
from test_selective_checkpoint_continuation import make,step
from fizgig.families import train
from fizgig.training.state_safety import seal_state

def test_checkpoint_endpoint_compare(tmp_path):
    run=make("adamw",True)
    for n in range(1,17): step(run,"adamw",n,True)
    path=Path(train._save_state(str(tmp_path),"control",run.net,run.opt,epoch=1,
                                global_step=16,arch_id="cpu-test",ema=run.ema,
                                training_generator=run.gen,
                                extra={"selective_global_replay":run.driver.selective_state_dict()}))
    other=tmp_path/"resumed"
    shutil.copytree(path,other)
    assert compare(path,other)["saved_state_match"]
    rng=torch.load(other/"rng.pt",map_location="cpu",weights_only=True)
    rng["selective_anchors"]["0"][0]+=1
    torch.save(rng,other/"rng.pt")
    with pytest.raises(ValueError,match="verified"):
        compare(path,other)
    seal_state(other)
    result=compare(path,other)
    assert not result["saved_state_match"] and not result["selective_anchors_match"]
    assert result["raw_adapter_match"] and result["optimizer_match"] and result["ema_match"]

def test_bitwise_comparison():
    assert not equal(torch.tensor(0.),torch.tensor(-0.))
    assert not equal(torch.tensor([1.]),torch.tensor([1],dtype=torch.int32))
    assert equal(torch.tensor(1.),torch.tensor(1.))
    assert not equal(0.,-0.)
