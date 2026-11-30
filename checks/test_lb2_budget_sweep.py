import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import lb2_budget_core as b
import lb2_budget_sweep as s
import binary_qat_screen as e


def test_real_krea_budget():
    plans=b.plans(1536,6144)
    assert b.native_bytes(1536,6144,512)*28==13819904
    assert [v["ranks"] for v in plans.values()]==[[240,240],[443,443],[597,597],[903,903],[1210,1210]]
    for v in plans.values():
        r=v["ranks"][0]
        assert 2*b.path_bytes(1536,6144,r)==v["payload_bytes"]<=v["cap_bytes"]
        assert 2*b.path_bytes(1536,6144,r+1)>v["cap_bytes"]
    assert plans["200"]["dense_mac_ratio"]>1


@pytest.mark.parametrize("m,n",[(19,31),(129,65),(64,64),(1536,6144)])
def test_rank_maximal_and_aliases(m,n):
    for limit in (1,4,64,2048):
        for cap in (1,500,5000,m*n//4+1):
            r=b.equal_rank(m,n,cap,limit)
            assert r==max([0]+[i for i in range(1,min(m,n,limit)+1) if 2*b.path_bytes(m,n,i)<=cap])
    ready=b.plans(m,n,1)
    assert len([v for v in ready.values() if v["status"]=="ready"])<=1


def test_finalists_require_common_finished():
    def entry(score,size,status="finished"):
        return {"status":status,"development":{"objective":score},"payload_bytes":size}
    rows=[{"a":entry(.2,10),"b":entry(.1,20),"c":entry(.01,30),"d":entry(.3,10)},
          {"a":entry(.2,10),"b":entry(.1,20),"c":entry(.01,30,"alias")}]
    assert b.finalists(rows)==["b","a"]
    rows[0]["a"]["development"]["objective"]=float("nan")
    with pytest.raises(ValueError):
        b.finalists(rows)


def test_packed_restart_and_archive_roundtrip(tmp_path):
    torch.manual_seed(1)
    m,n=19,31
    ranks=[3,3]
    cs=[]
    for r in ranks:
        a=torch.where(torch.randn(r,n)>=0,1.,-1.).bfloat16()
        z=torch.where(torch.randn(m,r)>=0,1.,-1.).bfloat16()
        cs.append((a,z,torch.randn(m).bfloat16(),torch.randn(n).bfloat16(),torch.randn(r).bfloat16()))
    record=s.archive(tmp_path,"test","test.weight",(m,n),ranks,cs,"source")
    restored=s.read_archive(tmp_path,record,"test.weight",(m,n),ranks,"source")
    paths=torch.nn.ModuleList([s.PackedRestart(c) for c in restored])
    decoded,size=e.packed(paths,m,n)
    assert size==record["payload_bytes"]==sum(b.path_bytes(m,n,r) for r in ranks)
    assert all(torch.equal(a,c) for x,y in zip(cs,decoded) for a,c in zip(x,y))
    x,g=torch.randn(4,n).bfloat16(),torch.randn(4,m).bfloat16()
    assert all(torch.equal(a,c) for a,c in zip(e.packed_actions(cs,x,g),e.packed_actions(decoded,x,g)))
    packed=s.packed_tensors(cs,(m,n),ranks)
    packed["0.a"][-1]|=128
    with pytest.raises(ValueError,match="padding"):
        s.unpack_tensors(packed,(m,n),ranks)
    with pytest.raises(ValueError,match="metadata"):
        s.read_archive(tmp_path,record,"wrong.weight",(m,n),ranks,"source")
