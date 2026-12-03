"""CPU checks for the capacity-only protocol."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import phase13_capacity as c

@pytest.mark.parametrize("swap",[26,22,18,14])
def test_residency(swap):
    assert c.residency({"mode":"h2d-only","streamed_blocks":swap+2,"ring_slots":2},swap)=={
        "streamed_blocks":swap+2,"permanent_blocks":26-swap,"ring_slots":2,
        "base_weight_block_equivalents":28-swap}
    with pytest.raises(ValueError):
        c.residency({"mode":"h2d-only","streamed_blocks":swap,"ring_slots":2},swap)

def test_step_guard():
    row={"free_bytes":1024*c.MIB,"seconds":31}
    assert c.step_guard([row]*3) is None
    assert c.step_guard([row]*4)
    assert c.step_guard([{"free_bytes":767*c.MIB,"seconds":1}])
    assert c.step_guard([{"free_bytes":768*c.MIB,"seconds":1}]) is None

def test_descent(monkeypatch):
    monkeypatch.setattr(c.os,"name","nt")
    base={"minimum_step_end_free_bytes":2200*c.MIB,"median_step_seconds":8,
          "wddm_memory":{"peak_shared_bytes":600*c.MIB}}
    assert c.next_reason(base,base,18) is None
    assert c.next_reason(dict(base,minimum_step_end_free_bytes=1500*c.MIB),base,18)
    assert c.next_reason(dict(base,minimum_step_end_free_bytes=900*c.MIB),base,22)
    assert c.next_reason(dict(base,median_step_seconds=10.01),base,22)
    assert c.next_reason(dict(base,wddm_memory={"peak_shared_bytes":1113*c.MIB}),base,22)
    assert c.next_reason(dict(base,wddm_memory={}),base,18)

def test_strip_validation():
    args=["--max_train_epochs","5","--validation_loss","--validation_images","10",
          "--validation_timesteps","4","--validation_seed","42","--validation_groups","1",
          "--validation_every_steps","0","--seed","43"]
    assert c.strip_validation(args)==["--max_train_epochs","2","--seed","43"]
    assert "--validation_loss" in args

def test_matched_trace():
    import copy
    row={"items":["train.png"],"input_sha256":"same","loss":.1,"seconds":8,
         "timestep":.5,"pixels":1048576,"tokens":4096,"free_bytes":2**30}
    t={"steps":[dict(row,step=i+1) for i in range(c.LIMIT)],"completed_updates":c.LIMIT,
       "modules":[str(i) for i in range(224)],"initial_sha256":"same","validation":[]}
    c.check_trace(t,None,{"train"},{"hold"})
    c.check_trace(t,t,{"train"},{"hold"})
    for field,value in [("items",["hold.png"]),("input_sha256","other"),("tokens",4352),("timestep",.6)]:
        bad=copy.deepcopy(t); bad["steps"][1][field]=value
        with pytest.raises(ValueError): c.check_trace(bad,t,{"train"},{"hold"})
    bad=copy.deepcopy(t); bad["steps"].pop()
    with pytest.raises(ValueError): c.check_trace(bad,t,{"train"},{"hold"})
