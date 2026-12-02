"""CPU-first autograd, scheduler and checkpoint gate for the research adapter."""
import argparse
import copy
import io
import torch
import bitsandbytes as bnb
from adam_bounded_optimizer import BoundedOptimizer, DEFAULTS, make_optimizer
from adam_me_screen import same


class Model(torch.nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.a=torch.nn.ParameterList([torch.nn.Parameter(torch.randn(rank,48)*.01) for _ in range(5)])
        self.b=torch.nn.ParameterList([torch.nn.Parameter(torch.randn(32,rank)*.01) for _ in range(5)])

    def forward(self,x,active):
        return sum(torch.nn.functional.linear(torch.nn.functional.linear(x,self.a[i]),self.b[i])
                   for i in active)

    def groups(self):
        return [dict(params=list(self.a)),dict(params=list(self.b),weight_decay=.03)]


def native(model,family):
    return getattr(bnb.optim,"Lion" if family=="lion" else "AdEMAMix")(
        model.groups(), optim_bits=32, **DEFAULTS[family])


def check(model,other,a,b):
    for p,q in zip(model.parameters(),other.parameters()):
        assert torch.equal(p,q), "parameter mismatch"
        if b.state[q]:
            assert same(a.state[p],b.state[q]), "moment/age mismatch"
        else:
            assert a.state[p]["step"]==0
            assert all(not t.count_nonzero() for t in a.state[p].values() if torch.is_tensor(t))


def step(model,opt,x,target,active,zero):
    opt.zero_grad(set_to_none=True)
    for xx,yy in zip(x.chunk(2),target.chunk(2)):
        ((model(xx,active)-yy).square().mean()/2).backward()
    if zero:
        model.a[active[0]].grad.zero_()
    torch.nn.utils.clip_grad_norm_(model.parameters(),.1)
    opt.step()


def roundtrip(family,rank,device):
    torch.manual_seed(42)
    m=Model(rank).to(device)
    n=copy.deepcopy(m)
    ids=[id(p) for p in m.parameters()]
    original=[p.detach().clone() for p in m.parameters()]
    budget=.02
    a=BoundedOptimizer(m.groups(),family,budget_mib=budget)
    b=native(n,family)
    assert ids==[id(p) for p in m.parameters()]
    assert all(torch.equal(p,q) for p,q in zip(m.parameters(),original))
    assert len(a.slabs)>1
    assert a.scratch.numel()==max(s["p"].numel() for s in a.slabs)
    sa=torch.optim.lr_scheduler.StepLR(a,step_size=2,gamma=.93)
    sb=torch.optim.lr_scheduler.StepLR(b,step_size=2,gamma=.93)
    x=torch.randn(6,48,device=device)
    y=torch.randn(6,32,device=device)
    masks=[[0,1,2,3],[0,2,4],[0,1,2,3,4],[1,3,4],[0,1,2,3,4]]
    for i,active in enumerate(masks):
        step(m,a,x,y,active,i%2==0)
        step(n,b,x,y,active,i%2==0)
        check(m,n,a,b)
        sa.step()
        sb.step()
    saved=a.state_dict()
    assert all(t.device.type=="cpu" and t.is_contiguous() for state in saved["state"].values()
               for t in state.values() if torch.is_tensor(t))
    f=io.BytesIO()
    torch.save(dict(model=m.state_dict(),optimizer=saved,scheduler=sa.state_dict()),f)
    f.seek(0)
    record=torch.load(f,weights_only=True,map_location="cpu")
    restored=Model(rank).to(device)
    restored.load_state_dict(record["model"])
    c=BoundedOptimizer(restored.groups(),family,budget_mib=budget)
    sc=torch.optim.lr_scheduler.StepLR(c,step_size=2,gamma=.93)
    c.load_state_dict(record["optimizer"])
    sc.load_state_dict(record["scheduler"])
    before=c.state_dict()
    malformed=copy.deepcopy(record["optimizer"])
    last=list(malformed["state"])[-1]
    malformed["state"][last]["state1"].flatten()[0]=float("nan")
    try:
        c.load_state_dict(malformed)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonfinite checkpoint")
    assert same(before,c.state_dict()),"malformed load mutated state"
    for i,active in enumerate(masks[::-1]):
        step(m,a,x,y,active,i%2==1)
        step(n,b,x,y,active,i%2==1)
        step(restored,c,x,y,active,i%2==1)
        check(m,n,a,b)
        check(restored,m,c,a)
        sa.step()
        sb.step()
        sc.step()
    assert same(a.state_dict(),c.state_dict())
    # Parameter movement must fail before the first update.
    p=next(iter(restored.parameters()))
    p.data=p.detach().clone()
    before=[q.detach().clone() for q in restored.parameters()]
    try:
        c.step()
    except ValueError:
        pass
    else:
        raise AssertionError("accepted relocated parameter")
    assert all(torch.equal(q,t) for q,t in zip(restored.parameters(),before))
    print(f"PASS {family} rank={rank} autograd+accumulation+clipping+masked ages+LR+resume",flush=True)


def layouts():
    p=torch.nn.Parameter(torch.ones(3,4,dtype=torch.float64))
    a=make_optimizer([p],"lion")
    assert isinstance(a,bnb.optim.Lion)
    p=torch.nn.Parameter(torch.ones(3,4))
    q=torch.nn.Parameter(p.detach())
    try:
        BoundedOptimizer([p,q],"lion")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted alias")
    assert p.data_ptr()==q.data_ptr()


def trainer_factory_gate():
    from fizgig.training.optimizers import create_optimizer, available_optimizers
    from fizgig.training.state_safety import (optimizer_implementation, validate_resume_implementation,
                                               parameter_identity, validate_optimizer_layout)
    from fizgig.training.ema import EMAWeights
    for family in DEFAULTS:
        torch.manual_seed(9)
        m=Model(16)
        n=copy.deepcopy(m)
        name="research_"+family+"_me"
        control="research_"+family+"32"
        lr=DEFAULTS[family]["lr"]
        a,label=create_optimizer(name,list(m.parameters()),lr)
        b,control_label=create_optimizer(control,list(n.parameters()),lr)
        assert type(a) is BoundedOptimizer and label==name and control_label==control
        assert name not in available_optimizers(probe=False)
        assert control not in available_optimizers(probe=False)
        assert optimizer_implementation(a)!=optimizer_implementation(b)
        assert parameter_identity(m,a)==parameter_identity(n,b)
        meta={"optimizer_implementation":optimizer_implementation(a)}
        validate_resume_implementation(meta,a)
        try:
            validate_resume_implementation(meta,b)
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted incompatible research resume")
        try:
            create_optimizer(name,[torch.nn.Parameter(torch.ones(4))],lr)
        except ValueError:
            pass
        else:
            raise AssertionError("silent optimizer fallback")
        ea,eb=EMAWeights(m,.98),EMAWeights(n,.98)
        x,y=torch.randn(6,48),torch.randn(6,32)
        for i in range(3):
            step(m,a,x,y,[0,1,2,3,4],i==1)
            step(n,b,x,y,[0,1,2,3,4],i==1)
            check(m,n,a,b)
            ea.update()
            eb.update()
            ea.swap_in()
            eb.swap_in()
            assert all(torch.equal(p,q) for p,q in zip(m.parameters(),n.parameters()))
            ea.swap_out()
            eb.swap_out()
            a._validate_live()
            check(m,n,a,b)
        validate_optimizer_layout(a,a.state_dict())
        assert same(ea.state_dict(),eb.state_dict())
        print("PASS trainer factory, metadata identity, EMA and fail-closed resume: "+family,flush=True)


def trainer_disk_gate():
    import json
    import os
    import tempfile
    from safetensors.torch import save_file, load_file
    from fizgig.families.train import _save_state, _load_state
    from fizgig.training.optimizers import create_optimizer
    from fizgig.training.ema import EMAWeights

    class DiskModel(Model):
        def save(self,path,dtype):
            save_file({k:v.detach().to(dtype).contiguous().clone()
                       for k,v in self.state_dict().items()},path)

        def load_trainable(self,path,**kwargs):
            self.load_state_dict(load_file(path),strict=True)
            return len(list(self.parameters()))

    for family in DEFAULTS:
        for rank in (32,64):
            for suffix in ("32","_me"):
                name="research_"+family+suffix
                torch.manual_seed(71)
                m=DiskModel(rank)
                a,_=create_optimizer(name,list(m.parameters()),DEFAULTS[family]["lr"])
                ema=EMAWeights(m,.98)
                gen=torch.Generator().manual_seed(901)
                x,y=torch.randn(6,48,generator=gen),torch.randn(6,32,generator=gen)
                for i,mask in enumerate(([0,1,2,3],[0,2,4],[0,1,2,3,4])):
                    step(m,a,x,y,mask,i==1)
                    ema.update()
                with tempfile.TemporaryDirectory() as folder:
                    dest=_save_state(folder,"adam",m,a,epoch=1,global_step=3,
                                     arch_id="krea2",ema=ema,training_generator=gen,
                                     extra={"scheduler_steps":3,"gradient_accumulation_steps":2})
                    raw=a.state_dict()
                    r=DiskModel(rank)
                    b,_=create_optimizer(name,list(r.parameters()),DEFAULTS[family]["lr"])
                    eb=EMAWeights(r,.98)
                    epoch,gs,meta=_load_state(dest,r,b,"cpu","krea2")
                    assert (epoch,gs)==(1,3) and meta["scheduler_steps"]==3
                    assert not meta.get("fresh_optimizer")
                    assert torch.equal(meta["_training_generator_state"],gen.get_state())
                    eb.load_state_dict(torch.load(os.path.join(dest,"ema.pt"),weights_only=True))
                    assert same(ema.state_dict(),eb.state_dict())
                    assert same(raw,b.state_dict())
                    # Wrong architecture and missing/reordered identity must fail before copying weights.
                    mf=os.path.join(dest,"training_state.json")
                    with open(mf,encoding="utf8") as file:
                        original=json.load(file)
                    for broken in (dict(original,architecture="not-krea2"),
                                   dict(original,parameter_identity=None),
                                   dict(original,optimizer="WrongClass")):
                        with open(mf,"w",encoding="utf8") as file:
                            json.dump(broken,file)
                        before=[p.detach().clone() for p in r.parameters()]
                        try:
                            _load_state(dest,r,b,"cpu","krea2")
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError("accepted incompatible disk checkpoint")
                        assert all(torch.equal(p,q) for p,q in zip(r.parameters(),before))
                        assert same(raw,b.state_dict())
                    with open(mf,"w",encoding="utf8") as file:
                        json.dump(original,file)
                    for i,mask in enumerate(([1,3,4],[0,1,2,3,4])):
                        step(m,a,x,y,mask,i==1)
                        step(r,b,x,y,mask,i==1)
                        ema.update()
                        eb.update()
                        assert all(torch.equal(p,q) for p,q in zip(m.parameters(),r.parameters()))
                        assert same(a.state_dict(),b.state_dict())
                        assert same(ema.state_dict(),eb.state_dict())
                print(f"PASS trainer disk save/resume {name} rank={rank}",flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=ap.parse_args()
    torch.set_num_threads(1)
    layouts()
    if args.device=="cpu":
        trainer_factory_gate()
        trainer_disk_gate()
    for family in DEFAULTS:
        for rank in (16,32,64):
            roundtrip(family,rank,args.device)

if __name__=="__main__":
    main()
