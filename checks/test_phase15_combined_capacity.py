"""CPU tests for combined capacity policy, trace pairing and cache isolation."""
from pathlib import Path
import sys
import copy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import phase15_combined_capacity as c

def test_dependencies_are_independent():
    a={}
    assert c.blocked(32,1024,"native-int8",a) is None
    assert c.blocked(64,1024,"native-int8",a)
    a[c.name(32,1024,"native-int8")]={"safe_for_descent":True}
    assert c.blocked(64,1024,"native-int8",a) is None
    assert c.blocked(64,1024,"refined-int4",a)
    assert c.blocked(128,1024,"native-int8",a)
    a[c.name(64,1024,"native-int8")]={"safe_for_descent":True}
    assert c.blocked(128,1024,"native-int8",a) is None
    assert c.blocked(64,1248,"native-int8",a)
    a[c.name(32,1248,"native-int8")]={"safe_for_descent":True}
    assert c.blocked(64,1248,"native-int8",a) is None

def test_guard_policy():
    good={"status":"finished","minimum_step_end_free_bytes":2*c.MIB*1024,
          "wddm_memory":{"peak_shared_bytes":600*c.MIB}}
    assert c.headroom(good,good) is None
    assert c.headroom(dict(good,status="cuda_oom"),good)
    assert c.headroom(dict(good,minimum_step_end_free_bytes=1023*c.MIB),good)
    assert c.headroom(dict(good,wddm_memory={"peak_shared_bytes":1113*c.MIB}),good)

def test_cache_config():
    import tomllib
    text='[general]\nresolution = [1024,1024]\nholdout_file = "old"\n[[datasets]]\nimage_directory = "selected"\ncache_directory = "old-cache"\n'
    cfg=tomllib.loads(c.config_text(text,1248,Path("new-cache")))
    assert cfg["general"]["resolution"]==[1248,1248]
    assert cfg["general"]["holdout_file"]=="old"
    assert cfg["datasets"][0]=={"image_directory":"selected","cache_directory":"new-cache"}
    with pytest.raises(ValueError): c.config_text(text.replace("resolution","wrong"),1440,Path("new"))

def test_prefix_matching_and_realized_pixels():
    row={"step":1,"items":["train.png"],"input_sha256":"match","loss":.04,"seconds":8.,
         "timestep":.5,"tokens":6144,"pixels":1248**2}
    t={"steps":[dict(row,step=i+1) for i in range(12)],"completed_updates":12,
       "modules":[str(i) for i in range(224)],"initial_sha256":"same","validation":[]}
    p=copy.deepcopy(t); p["steps"]=p["steps"][:3]; p["completed_updates"]=3
    assert c.check_trace(t,p,{"train"},{"held"},1248)==3
    with pytest.raises(ValueError): c.check_trace(p,t,{"train"},{"held"},1248)
    assert c.check_trace(p,t,{"train"},{"held"},1248,False)==3
    with pytest.raises(ValueError): c.check_trace(t,p,{"train"},{"held"},1024)
    bad=copy.deepcopy(t);bad["steps"][1]["items"]=["held.png"]
    with pytest.raises(ValueError): c.check_trace(bad,p,{"train"},{"held"},1248)
    bad=copy.deepcopy(t);bad["steps"][1]["input_sha256"]="mismatch"
    with pytest.raises(ValueError): c.check_trace(bad,p,{"train"},{"held"},1248)
