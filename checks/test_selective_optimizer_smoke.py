import json
import math
from types import SimpleNamespace
import pytest
from fizgig.web import selective_optimizer_smoke as smoke

def rows_for(n=26, reduced=True):
    rows=[]
    previous=set(range(28))
    for i in range(1,n+1):
        active=list(range(14 if reduced and i>8 and i%8 else 28))
        rows.append(dict(update=i,active_blocks=active,multiplier=min(1.5,math.sqrt(28/len(active))),
                         groups_restored=True,inactive_state_unchanged=True,input_hash=str(i),
                         reactivated_blocks=sorted(set(active)-previous)))
        previous=set(active)
    return rows

def test_fixed_queue(tmp_path):
    group=tmp_path/"new-group"
    cases=smoke.settings(group)
    assert [v["OPTIMIZER_TYPE"] for v in cases]==list(smoke.CASES)
    for v in cases:
        assert v["MAX_TRAIN_EPOCHS"]=="2" and v["LEARNING_RATE"]=="0.00025"
        p=SimpleNamespace(problems=[],stages=[SimpleNamespace(name="Training",cmd=[])])
        smoke.attach(p,v,"krea2")
        assert p.stages[0].cmd==["--family_option","selective_optimizer_smoke="+v["OPTIMIZER_TYPE"]]
        with pytest.raises(ValueError):
            smoke.attach(p,{**v,"MAX_TRAIN_EPOCHS":"1"},"krea2")
    assert smoke.initialize(group,"test dataset",cases)["status"]=="incomplete"
    for name in smoke.CASES:
        dtypes={} if name=="adamw" else {"torch.uint8":448}
        result=smoke.finish(group/name,name,name,rows_for(),[{"step":26,"loss":.18}],dtypes,26,
                            expected_updates=26,initial="same",sampler={"version":1},holdouts=["a","b"])
        assert result["status"]=="passed"
    assert json.loads((group/smoke.REPORT).read_text())["status"]=="passed"

def test_no_reduced_mask_or_reactivation_is_not_pass():
    rows=rows_for(reduced=False)
    assert smoke.assess("adamw",rows,[{"step":26,"loss":.18}],{},26)=="compensation_not_exercised"
    assert smoke.assess("adamw8bit",rows,[{"step":26,"loss":.18}],{},26)=="8bit_state_not_exercised"
    assert smoke.assess("adamw",rows_for(13),[{"step":13,"loss":.18}],{},13)=="incomplete"
    rows=rows_for()
    for r in rows: r["reactivated_blocks"]=[]
    assert smoke.assess("adamw",rows,[{"step":26,"loss":.18}],{},26)=="reactivation_not_exercised"
