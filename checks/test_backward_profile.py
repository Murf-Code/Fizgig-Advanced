import pytest
from fizgig.training.backward_profile import replay_peak,summarize,live_blocks

def test_replay_peak_generation_and_free_requested():
    initial={1:(10,[]),2:(20,[])}
    events=[dict(action='alloc',addr=3,size=40),dict(action='free_requested',addr=2,size=20),dict(action='free_completed',addr=2,size=20),dict(action='free_requested',addr=3,size=40),dict(action='alloc',addr=3,size=5)]
    final={1:(10,[]),3:(5,[])}
    p,i,l,e=replay_peak(initial,events,final,70)
    assert (p,i)==(70,1)
    s=summarize(p,i,l,e,{1},{3})
    assert sum(x['bytes'] for x in s['groups'])==70
    assert not any('gradients' in x['label'] for x in s['groups'])
    with pytest.raises(RuntimeError,match='peak mismatch'): replay_peak(initial,events,final,71)
    with pytest.raises(RuntimeError,match='end state mismatch'): replay_peak(initial,events,{},70)

def test_snapshot_device_and_pending():
    assert live_blocks({'segments':[{'device':0,'blocks':[{'address':1,'size':10,'state':'active_allocated'},{'address':2,'size':20,'state':'active_awaiting_free'}]},{'device':1,'blocks':[{'address':3,'size':30,'state':'active_allocated'}]}]},0)=={1:(10,[])}
