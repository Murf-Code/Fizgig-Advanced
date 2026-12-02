"""CPU-only logical payload calibration; no CUDA allocation or model download."""
import torch
from fizgig.families import quant, vram_plan
from fizgig.training.adam_bounded_optimizer import BoundedOptimizer
from muon_cuda_bench import INVENTORY


def real_inventory():
    for rank in (16,32,64):
        factors=[(rank if a==16 else a)*(rank if b==16 else b)
                 for a,b,n in INVENTORY for _ in range(n)]
        assert len(factors)==528
        assert sum(factors)==234611520*rank//64
        for key,(per,cap) in vram_plan.ADAM_RESEARCH.items():
            b=vram_plan.adam_research_bytes(factors,key)
            assert b["state"]==per*sum(factors)
            assert b["scratch"]==cap*2**20
            assert b["moment_pack"]==(64*2**20 if key=="research_ademamix_me" else 0)
            assert b["init_peak"]==b["resident"]
            assert b["warm_peak"]==b["resident"]+b["moment_pack"]
            assert vram_plan.state_bytes(key)==per
            if rank==64:
                print(key,b,flush=True)
    # Single factors may exceed the nominal budget; neither planner may hide this.
    assert vram_plan.adam_research_bytes([40*2**20],"research_lion_me")["scratch"]==160*2**20
    assert vram_plan.adam_research_bytes([10*2**20],"research_ademamix_me")["moment_pack"]==80*2**20
    assert vram_plan.adam_research_bytes([],"research_lion_me")["warm_peak"]==0


def storage_bytes(tensors):
    return sum(dict((t.untyped_storage().data_ptr(),t.untyped_storage().nbytes())
                    for t in tensors if t is not None).values())


def live_payload():
    # Test actual allocator payload on small models, counting shared slabs once.
    for family in ("lion","ademamix"):
        for rank in (16,32,64):
            shapes=[(rank,48),(32,rank),(rank,60),(80,rank)]
            ps=[torch.nn.Parameter(torch.randn(s)) for s in shapes]
            a=BoundedOptimizer(ps,family)
            key="research_"+family+"_me"
            predicted=vram_plan.adam_research_bytes([p.numel() for p in ps],key)
            state=[v for p in ps for v in a.state[p].values() if torch.is_tensor(v)]
            assert storage_bytes(state)==predicted["state"]
            assert storage_bytes(ps)==predicted["weights"]
            assert a.scratch.numel()*4==predicted["scratch"]
            for p in ps:
                p.grad=torch.zeros_like(p)
            assert storage_bytes(ps+state+[p.grad for p in ps]+[a.scratch])==predicted["resident"]
            for i in range(10):
                for j,p in enumerate(ps):
                    p.grad=None if (j+i)%3==0 else torch.randn_like(p)
                a.step()
                a._validate_live()
                assert storage_bytes(state)==predicted["state"]
                assert a.scratch.numel()*4==predicted["scratch"]
            saved=a.state_dict()
            # CPU checkpoint copies must own independent per-factor storage.
            for entry in saved["state"].values():
                for t in entry.values():
                    if torch.is_tensor(t):
                        assert t.untyped_storage().nbytes()==t.numel()*4
            print("PASS live payload and repeated suspension",family,rank,flush=True)


def planner_consistency():
    from unittest.mock import patch
    shapes=[(48,32),(80,60)]
    rank=32
    n=sum(rank*(o+i) for o,i in shapes)
    base=sum(16*(o+i) for o,i in shapes)*14
    for key in vram_plan.ADAM_RESEARCH:
        p=vram_plan.adam_research_bytes([rank*d for o,i in shapes for d in (o,i)],key)
        assert (vram_plan.adapter_gb(shapes,rank,key)+vram_plan.step_gb(shapes,rank,key))*2**30==p["warm_peak"]
        with patch.object(quant,"_target_shapes",return_value=shapes):
            with patch.object(quant,"adapter_ema",return_value=True):
                actual=quant.adapter_extra_gb(None,dict(network_type="lora",network_dim=rank,optimizer_type=key))
        assert abs(actual-max(0,(p["warm_peak"]+4*n-base)/1e9))<1e-12
    print("PASS both adapter estimates share identical research payload",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    real_inventory()
    live_payload()
    planner_consistency()
