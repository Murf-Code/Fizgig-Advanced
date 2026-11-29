"""Research-only allocator trace; allocated (not reserved/physical) peak."""
from collections import defaultdict
from contextlib import contextmanager
import torch

MAX_EVENTS = 100000


def live_blocks(snapshot, device):
    return {int(b['address']): (int(b['size']), b.get('frames', []))
            for s in snapshot['segments'] if s['device'] == device
            for b in s['blocks'] if b['state'] == 'active_allocated'}


def replay_peak(initial, events, final, expected_peak):
    # free_requested reduces allocated_bytes; free_completed reduces active_bytes.
    live = {a:(size,frames,0) for a,(size,frames) in initial.items()}
    total = sum(x[0] for x in live.values())
    peak, peak_index, peak_live = total, 0, live.copy()
    for i, event in enumerate(events, 1):
        action = event['action']
        if action not in ('alloc','free_requested'):
            continue
        addr, size = int(event['addr']), int(event['size'])
        if action == 'alloc':
            if addr in live: raise RuntimeError('duplicate live allocation')
            live[addr] = (size,event.get('frames',[]),i)
            total += size
        else:
            if addr not in live or live[addr][0] != size:
                raise RuntimeError('unmatched allocator free')
            total -= live.pop(addr)[0]
        if total > peak:
            peak, peak_index, peak_live = total, i, live.copy()
    if {a:x[0] for a,x in live.items()} != {a:x[0] for a,x in final.items()}:
        raise RuntimeError('allocator trace end state mismatch')
    if peak != expected_peak:
        raise RuntimeError(f'allocator peak mismatch: replay={peak}, counter={expected_peak}')
    return peak, peak_index, peak_live, live


def stack_label(frames):
    # Keep only source-relative locations, not local absolute paths.
    for frame in frames:
        path = str(frame.get('filename','')).replace('\\','/')
        if '/fizgig/' in path:
            return f"fizgig/{path.split('/fizgig/',1)[1]}:{frame.get('line',0)}:{frame.get('name','?')}"
    if frames:
        f=frames[0]
        return f"{str(f.get('filename','?')).replace(chr(92),'/').rsplit('/',1)[-1]}:{f.get('line',0)}:{f.get('name','?')}"
    return 'unknown (no captured stack)'


def summarize(peak, index, at_peak, end_live, params, grads):
    groups=defaultdict(lambda:[0,0])
    for addr,(size,frames,generation) in at_peak.items():
        if addr in params and generation == 0:
            key='adapter parameters (address matched)'
        elif addr in grads and addr in end_live and end_live[addr][2] == generation:
            key='adapter gradients (same allocation survives backward)'
        else:
            key=('pre-backward: ' if generation == 0 else 'backward: ')+stack_label(frames)
        groups[key][0]+=size; groups[key][1]+=1
    ranked=sorted(groups.items(),key=lambda x:(-x[1][0],x[0]))
    return dict(peak_allocated_bytes=peak,peak_event=index,live_allocations=len(at_peak),
                groups=[dict(label=k,bytes=v[0],count=v[1]) for k,v in ranked[:32]],
                other_bytes=sum(v[0] for _,v in ranked[32:]),other_count=sum(v[1] for _,v in ranked[32:]))


class BackwardTrace:
    def __init__(self,device):
        self.device=torch.device(device)
        self.index=self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.before=None

    def mark(self):
        self.before=torch.cuda.memory._snapshot()
        self.initial=live_blocks(self.before,self.index)
        if sum(x[0] for x in self.initial.values()) != torch.cuda.memory_allocated(self.device):
            raise RuntimeError('snapshot baseline differs from allocated counter')

    def finish(self,params):
        if self.before is None: raise RuntimeError('missing backward snapshot')
        expected=torch.cuda.max_memory_allocated(self.device)
        after=torch.cuda.memory._snapshot()
        old=self.before['device_traces'][self.index]
        new=after['device_traces'][self.index]
        if len(new)>=MAX_EVENTS or new[:len(old)]!=old:
            raise RuntimeError('allocator trace overflow or prefix mismatch')
        events=new[len(old):]
        final=live_blocks(after,self.index)
        if sum(x[0] for x in final.values()) != torch.cuda.memory_allocated(self.device):
            raise RuntimeError('snapshot end differs from allocated counter')
        peak,index,at_peak,end_live=replay_peak(self.initial,events,final,expected)
        out=summarize(peak,index,at_peak,end_live,{p.untyped_storage().data_ptr() for p in params},
                      {p.grad.untyped_storage().data_ptr() for p in params if p.grad is not None})
        out.update(events=len(events),start_allocated_bytes=sum(x[0] for x in self.initial.values()),
                   end_allocated_bytes=sum(x[0] for x in final.values()),validated=True)
        return out


@contextmanager
def backward_trace(device,enabled):
    if not enabled:
        yield None
        return
    if torch.cuda.memory.get_allocator_backend() != 'native':
        raise RuntimeError('backward profile requires native CUDA caching allocator')
    record=torch.cuda.memory._record_memory_history
    record(enabled='all',context='alloc',stacks='python',max_entries=MAX_EVENTS,clear_history=True)
    try:
        yield BackwardTrace(device)
    finally:
        record(enabled=None,clear_history=True)
