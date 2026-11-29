"""Research-only native allocator trace of active requested bytes, not rounded allocations."""
from collections import defaultdict
from contextlib import contextmanager
import torch

MAX_EVENTS = 100000


class ProfileMismatch(RuntimeError):
    pass


def live_blocks(snapshot, device):
    return {int(b['address']): (int(b['requested_size']), b.get('frames', []), b['state']=='active_awaiting_free')
            for s in snapshot['segments'] if s['device'] == device
            for b in s['blocks'] if b['state'] in ('active_allocated','active_awaiting_free')}


def replay_peak(initial, events, final, expected_peak):
    # Trace sizes are requested bytes. requested_bytes drops at free_completed,
    # unlike allocated_bytes (rounded block sizes, drops at free_requested).
    live = {a:(size,frames,0,pending) for a,(size,frames,pending) in initial.items()}
    total = sum(x[0] for x in live.values())
    peak, peak_index, peak_live = total, 0, live.copy()
    for i, event in enumerate(events, 1):
        action = event['action']
        if action not in ('alloc','free_requested','free_completed'):
            continue
        addr, size = int(event['addr']), int(event['size'])
        if action == 'alloc':
            if addr in live: raise ProfileMismatch(f'duplicate live allocation at event {i}')
            live[addr] = (size,event.get('frames',[]),i,False)
            total += size
        else:
            old = live.get(addr)
            if old is None or old[0] != size:
                raise ProfileMismatch(f'unmatched {action} at event {i}: trace size={size}, live size={None if old is None else old[0]}')
            if action == 'free_requested':
                if old[3]: raise ProfileMismatch(f'duplicate free request at event {i}')
                live[addr] = (*old[:3],True)
            else:
                if not old[3]: raise ProfileMismatch(f'free completed without request at event {i}')
                total -= live.pop(addr)[0]
        if total > peak:
            peak, peak_index, peak_live = total, i, live.copy()
    if {a:(x[0],x[3]) for a,x in live.items()} != {a:(x[0],x[2]) for a,x in final.items()}:
        raise ProfileMismatch('allocator trace end state mismatch')
    if peak != expected_peak:
        raise ProfileMismatch(f'requested peak mismatch: replay={peak}, counter={expected_peak}')
    return peak, peak_index, peak_live, live


def stack_label(frames):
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
    for addr,(size,frames,generation,pending) in at_peak.items():
        if pending:
            key='awaiting free: '+stack_label(frames)
        elif addr in params and generation == 0:
            key='adapter parameters (address matched)'
        elif addr in grads and addr in end_live and end_live[addr][2] == generation:
            key='adapter gradients (same allocation survives backward)'
        else:
            key=('pre-backward: ' if generation == 0 else 'backward: ')+stack_label(frames)
        groups[key][0]+=size; groups[key][1]+=1
    ranked=sorted(groups.items(),key=lambda x:(-x[1][0],x[0]))
    return dict(peak_requested_bytes=peak,peak_event=index,live_allocations=len(at_peak),
                awaiting_free_bytes=sum(v[0] for v in at_peak.values() if v[3]),
                groups=[dict(label=k,bytes=v[0],count=v[1]) for k,v in ranked[:32]],
                other_bytes=sum(v[0] for _,v in ranked[32:]),other_count=sum(v[1] for _,v in ranked[32:]))


class BackwardTrace:
    def __init__(self,device):
        self.device=torch.device(device)
        self.index=self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.before=None
        self.error=None

    def mark(self):
        self.before=torch.cuda.memory._snapshot()
        self.initial=live_blocks(self.before,self.index)
        if sum(x[0] for x in self.initial.values()) != torch.cuda.memory_stats(self.device)['requested_bytes.all.current']:
            self.error='snapshot baseline differs from requested counter'

    def finish(self,params):
        try:
            if self.error: raise ProfileMismatch(self.error)
            if self.before is None: raise ProfileMismatch('missing backward snapshot')
            stats=torch.cuda.memory_stats(self.device)
            expected=stats['requested_bytes.all.peak']
            after=torch.cuda.memory._snapshot()
            old=self.before['device_traces'][self.index]
            new=after['device_traces'][self.index]
            if len(new)>=MAX_EVENTS or new[:len(old)]!=old:
                raise ProfileMismatch('allocator trace overflow or prefix mismatch')
            events=new[len(old):]
            final=live_blocks(after,self.index)
            if sum(x[0] for x in final.values()) != stats['requested_bytes.all.current']:
                raise ProfileMismatch('snapshot end differs from requested counter')
            peak,index,at_peak,end_live=replay_peak(self.initial,events,final,expected)
            out=summarize(peak,index,at_peak,end_live,{p.untyped_storage().data_ptr() for p in params},
                          {p.grad.untyped_storage().data_ptr() for p in params if p.grad is not None})
            out.update(events=len(events),start_requested_bytes=sum(x[0] for x in self.initial.values()),
                       end_requested_bytes=sum(x[0] for x in final.values()),requested_counter_peak_bytes=expected,
                       measured_allocated_peak_bytes=stats['allocated_bytes.all.peak'],validated=True)
            return out
        except ProfileMismatch as exc:
            # A failed attribution is not a failed backward pass. Preserve the
            # numerical reference so the second arm can still run.
            return dict(validated=False,error=str(exc))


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
