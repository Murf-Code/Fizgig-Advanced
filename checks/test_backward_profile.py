import pytest
from fizgig.training.backward_profile import replay_peak,summarize,live_blocks


def event(action,addr,size):
    return dict(action=action,addr=addr,size=size)


def test_requested_rounding_and_delayed_frees():
    initial={1:(10,[],False),2:(20,[],True)}
    events=[event('alloc',3,40),event('free_completed',2,20),event('free_requested',3,40),event('alloc',4,25),event('free_completed',3,40),event('alloc',3,5)]
    final={1:(10,[],False),4:(25,[],False),3:(5,[],False)}
    p,i,l,e=replay_peak(initial,events,final,75)
    assert (p,i)==(75,4)
    s=summarize(p,i,l,e,{1},{3,4})
    assert sum(x['bytes'] for x in s['groups'])==75
    assert s['awaiting_free_bytes']==40
    assert sum(x['bytes'] for x in s['groups'] if 'gradients' in x['label'])==25
    with pytest.raises(RuntimeError,match='peak mismatch'): replay_peak(initial,events,final,76)
    with pytest.raises(RuntimeError,match='end state mismatch'): replay_peak(initial,events,{},75)
    with pytest.raises(RuntimeError,match='unmatched'): replay_peak(initial,[event('free_completed',2,512)],{},0)
    with pytest.raises(RuntimeError,match='without request'): replay_peak(initial,[event('free_completed',1,10)],{},0)


def test_snapshot_requested_not_rounded_and_pending():
    snapshot={'segments':[{'device':0,'blocks':[{'address':1,'size':512,'requested_size':10,'state':'active_allocated'},{'address':2,'size':512,'requested_size':20,'state':'active_awaiting_free'}]},{'device':1,'blocks':[{'address':3,'size':512,'requested_size':30,'state':'active_allocated'}]}]}
    assert live_blocks(snapshot,0)=={1:(10,[],False),2:(20,[],True)}
