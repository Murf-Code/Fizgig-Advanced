"""Research-only real-Parameter bounded Lion/AdEMAMix adapter.

Construct AFTER model placement and before first forward, with exclusive
ownership of ordinary FP32 matrix parameters. Explicit research-only trainer factory; no UI registration.
Uses bitsandbytes FP32 kernels (constant betas/alpha, no paging or clipping
inside the optimizer). External clipping and accumulation use original
Parameter identities. Checkpoints are versioned research recipes.
"""
import math
import torch
import bitsandbytes as bnb

MAX_STEP = 2**31-1

DEFAULTS = {
    "lion": dict(lr=2.5e-5, betas=(.9,.99), weight_decay=.01),
    "ademamix": dict(lr=.00025, betas=(.9,.999,.9999), alpha=5., eps=1e-8, weight_decay=.01),
}


def validate_config(family, cfg):
    keys = DEFAULTS[family]
    if any(k not in keys and k not in ("params", "initial_lr") for k in cfg):
        raise ValueError("unsupported group option")
    for k in keys:
        if k == "betas":
            if len(cfg[k]) != len(keys[k]) or not all(math.isfinite(v) and 0 <= v < 1 for v in cfg[k]):
                raise ValueError("invalid betas")
        elif not math.isfinite(cfg[k]) or cfg[k] < 0:
            raise ValueError("invalid "+k)


def eligible(params, *, allow_bf16=False):
    if not params:
        return False
    device = params[0].device
    seen = set()
    for p in params:
        if (not isinstance(p, torch.nn.Parameter) or not p.is_leaf or not p.requires_grad
                or p.dtype != params[0].dtype or p.dtype not in ((torch.float32, torch.bfloat16) if allow_bf16 else (torch.float32,)) or p.device != device or p.device.type not in ("cpu","cuda")
                or p.ndim != 2 or not p.is_contiguous() or not p.numel() or p.grad is not None
                or p.storage_offset() or p.untyped_storage().nbytes() != p.numel()*p.element_size()):
            return False
        ptr = p.untyped_storage().data_ptr()
        if ptr in seen:
            return False
        seen.add(ptr)
    return True


class BoundedOptimizer(torch.optim.Optimizer):
    _fizgig_packed_storage = True
    def __init__(self, params, family, budget_mib=None, **kwargs):
        if family not in DEFAULTS:
            raise ValueError("unknown family")
        self.family = family
        self.budget_mib = (128 if family=="lion" else 32) if budget_mib is None else budget_mib
        if not math.isfinite(self.budget_mib) or self.budget_mib <= 0:
            raise ValueError("invalid scratch budget")
        self._sealed = False
        defaults = dict(DEFAULTS[family], **kwargs)
        validate_config(family, defaults)
        super().__init__(params, defaults)
        ps = [p for g in self.param_groups for p in g["params"]]
        if not eligible(ps, allow_bf16=True):
            raise ValueError("bounded optimizer requires distinct, contiguous homogeneous FP32 or BF16 matrix parameters on one device with no gradients")
        for g in self.param_groups:
            validate_config(family,g)
        self.slabs = []
        cap = max(1, int(self.budget_mib*2**20))
        # Allocate/copy all slabs before rebinding any parameter storage.
        for gi,g in enumerate(self.param_groups):
            part, n = [], 0
            for p in g["params"]:
                if part and (n+p.numel())*4 > cap:
                    self._allocate(gi,part,n)
                    part,n = [],0
                part.append(p)
                n += p.numel()
            if part:
                self._allocate(gi,part,n)
        self.scratch = torch.empty(max(s["p"].numel() for s in self.slabs), device=ps[0].device, dtype=torch.float32)
        with torch.no_grad():
            for s in self.slabs:
                for p,lo,hi in s["parts"]:
                    p.data = s["p"][lo:hi].view_as(p)
                    self.state[p] = {"step":0, "state1":self._state1(s,p,lo,hi)}
                    if family=="ademamix":
                        self.state[p]["state2"] = s["s2"][lo:hi].view_as(p)
        self._shapes = {id(p):tuple(p.shape) for p in ps}
        self._group_ids = tuple(tuple(id(p) for p in g["params"]) for g in self.param_groups)
        self._moment_layout = {id(p): {k: self._layout(v) for k,v in self.state[p].items() if torch.is_tensor(v)} for p in ps}
        self._sealed = True

    def add_param_group(self, group):
        if self._sealed:
            raise ValueError("bounded optimizer groups are fixed; construct a new optimizer")
        super().add_param_group(group)

    @torch.no_grad()
    def _allocate(self, gi, ps, n):
        flat = torch.empty(n,device=ps[0].device,dtype=ps[0].dtype)
        parts,lo = [],0
        for p in ps:
            hi = lo+p.numel()
            flat[lo:hi].copy_(p.view(-1))
            parts.append((p,lo,hi))
            lo = hi
        s1 = torch.zeros((2,n) if self.family=="ademamix" else (n,),device=flat.device,dtype=torch.float32)
        s2 = torch.zeros_like(flat, dtype=torch.float32) if self.family=="ademamix" else None
        self.slabs.append(dict(gi=gi,p=flat,parts=parts,s1=s1,s2=s2))

    def _state1(self,s,p,lo,hi):
        return (s["s1"][:,lo:hi].reshape(2,*p.shape) if self.family=="ademamix"
                else s["s1"][lo:hi].view_as(p))

    @staticmethod
    def _layout(t):
        return (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)

    def _validate_live(self):
        if tuple(tuple(id(p) for p in g["params"]) for g in self.param_groups)!=self._group_ids:
            raise ValueError("parameter groups changed")
        for g in self.param_groups:
            validate_config(self.family,g)
        for s in self.slabs:
            for p,lo,hi in s["parts"]:
                if (p.dtype!=s["p"].dtype or p.device!=s["p"].device or not p.is_contiguous()
                        or tuple(p.shape)!=self._shapes[id(p)] or p.numel()!=hi-lo
                        or p.data_ptr()!=s["p"].data_ptr()+lo*p.element_size()):
                    raise ValueError("parameter placement/storage changed; recreate optimizer")
                st = self.state.get(p,{})
                layout = self._moment_layout[id(p)]
                if set(st)!=set(layout)|{"step"} or type(st["step"]) is not int or not 0<=st["step"]<MAX_STEP:
                    raise ValueError("invalid live moment age or state keys")
                if any(not torch.is_tensor(st[k]) or self._layout(st[k])!=v for k,v in layout.items()):
                    raise ValueError("moment storage/layout changed")
                grad = p.grad
                if grad is not None and (grad.layout!=torch.strided or grad.shape!=p.shape
                        or grad.device!=p.device or grad.dtype!=p.dtype):
                    raise ValueError("unsupported gradient")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._validate_live()
        for s in self.slabs:
            cfg = self.param_groups[s["gi"]]
            beta = cfg["betas"]
            parts = s["parts"]
            k=0
            while k<len(parts):
                p,lo,hi = parts[k]
                if p.grad is None:
                    k+=1
                    continue
                age=self.state[p]["step"]+1
                end=k+1
                while end<len(parts) and parts[end][0].grad is not None and self.state[parts[end][0]]["step"]+1==age:
                    hi=parts[end][2]
                    end+=1
                grad=self.scratch[:hi-lo]
                for q,a,b in parts[k:end]:
                    grad[a-lo:b-lo].view_as(q).copy_(q.grad)
                s1=s["s1"][:,lo:hi] if self.family=="ademamix" else s["s1"][lo:hi]
                packed=s1.contiguous()
                s2=None if s["s2"] is None else s["s2"][lo:hi]
                target = s["p"][lo:hi]
                # Keep the existing FP32 bitsandbytes kernel contract. Only the
                # active BF16 span gets a temporary FP32 weight copy.
                work = target if target.dtype == torch.float32 else target.float()
                bnb.functional.optimizer_update_32bit(
                    self.family,grad,work,packed,beta[0],cfg.get("eps",0.),
                    age,cfg["lr"],state2=s2,beta2=beta[1],beta3=beta[2] if len(beta)==3 else 0.,
                    alpha=cfg.get("alpha",0.),weight_decay=cfg["weight_decay"])
                if work is not target:
                    target.copy_(work)
                del work
                if packed.data_ptr()!=s1.data_ptr():
                    s1.copy_(packed)
                for q,_,_ in parts[k:end]:
                    self.state[q]["step"]=age
                k=end
        return loss

    def _checkpoint_recipe(self):
        recipe = {"version":1,"family":self.family,"budget_mib":self.budget_mib}
        if self.slabs[0]["p"].dtype == torch.bfloat16:
            recipe["factor_dtype"] = "bf16"
        return recipe

    def state_dict(self):
        self._validate_live()
        raw=super().state_dict()
        # Detach each moment from shared slabs: portable per-factor state.
        raw["state"]={i:{k:v.detach().to(device="cpu",copy=True,memory_format=torch.contiguous_format) if torch.is_tensor(v) else v
                         for k,v in state.items()} for i,state in raw["state"].items()}
        raw["bounded_recipe"]=self._checkpoint_recipe()
        return raw

    @torch.no_grad()
    def load_state_dict(self, data):
        self._validate_live()
        expected=self._checkpoint_recipe()
        if data.get("bounded_recipe")!=expected:
            raise ValueError("incompatible bounded research checkpoint recipe")
        groups=data["param_groups"]
        if len(groups)!=len(self.param_groups):
            raise ValueError("group count mismatch")
        pending=[]
        seen=set()
        configs=[]
        for saved,live in zip(groups,self.param_groups):
            validate_config(self.family,saved)
            if len(saved["params"])!=len(live["params"]):
                raise ValueError("group size mismatch")
            configs.append({k:v for k,v in saved.items() if k!="params"})
            for i,p in zip(saved["params"],live["params"]):
                if i in seen:
                    raise ValueError("duplicate checkpoint parameter index")
                seen.add(i)
                src=data["state"][i]
                dst=self.state[p]
                if src.keys()!=dst.keys() or type(src["step"]) is not int or not 0<=src["step"]<MAX_STEP:
                    raise ValueError("invalid checkpoint state")
                for k,v in dst.items():
                    if k=="step":
                        continue
                    t=src[k]
                    if (not torch.is_tensor(t) or t.layout!=torch.strided or t.dtype!=v.dtype
                            or t.shape!=v.shape or not bool(torch.isfinite(t).all())
                            or (k=="state2" and bool((t<0).any()))):
                        raise ValueError("invalid checkpoint moment")
                pending.append((dst,src))
        if set(data["state"])!=seen:
            raise ValueError("unexpected checkpoint state")
        # All structural checks precede mutation. I/O/OOM errors are not transactional.
        for dst,src in pending:
            for k,v in dst.items():
                if k=="step":
                    dst[k]=src[k]
                else:
                    v.copy_(src[k])
        for g,cfg in zip(self.param_groups,configs):
            g.update(cfg)


def make_optimizer(params, family, *, bounded=True, budget_mib=None, **kwargs):
    """Explicit opt-in factory for plain lists; ineligible layouts use native.
    
    No fallback after partial allocation, mutation, or checkpoint loading.
    The trainer must still verify that the native backend supports the layout.
    """
    ps=list(params)
    if bounded and eligible(ps, allow_bf16=True):
        return BoundedOptimizer(ps,family,budget_mib=budget_mib,**kwargs)
    if family not in DEFAULTS:
        raise ValueError("unknown family")
    return getattr(bnb.optim,"Lion" if family=="lion" else "AdEMAMix")(
        ps,optim_bits=32,**dict(DEFAULTS[family],**kwargs))


RESEARCH_CHOICES = {
    "research_lion32": ("lion",False),
    "research_lion_me": ("lion",True),
    "research_ademamix32": ("ademamix",False),
    "research_ademamix_me": ("ademamix",True),
}


def create_research_optimizer(name, params, lr, kwargs):
    """Fail closed: a matched experiment must not silently train another optimizer."""
    if bnb.__version__!="0.50.2":
        raise RuntimeError("Adam research requires bitsandbytes 0.50.2")
    family,bounded=RESEARCH_CHOICES[name]
    if not math.isfinite(lr) or lr<=0:
        raise ValueError("research LR must be positive and finite")
    cfg=dict(DEFAULTS[family],**kwargs,lr=lr)
    validate_config(family,cfg)
    ps=list(params)
    if not eligible(ps, allow_bf16=bounded):
        raise ValueError("Adam research requires exclusive supported matrix parameters")
    opt=(BoundedOptimizer(ps,family,**cfg) if bounded else
         getattr(bnb.optim,"Lion" if family=="lion" else "AdEMAMix")(ps,optim_bits=32,**cfg))
    opt._adam_research_recipe={"id":name,"schema":1,"bnb":"0.50.2"}
    return opt, name
