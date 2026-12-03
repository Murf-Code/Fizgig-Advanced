"""Synthetic CPU proof of scoped forward-only rotation reuse; not runtime dispatch."""
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import product
from collections import Counter

torch.set_num_threads(2)
H=torch.ones(1,1)
for i in range(6): H=torch.cat((torch.cat((H,H),1),torch.cat((H,-H),1)),0)
H=H/8
cache=ContextVar('cache',default=None)
counts=Counter()
@contextmanager
def group():
    t=cache.set([])
    try: yield
    finally: cache.reset(t)
def rotate(x):
    counts['rotate']+=1
    return (x.reshape(-1,64)@H.to(x.dtype)).reshape(x.shape)
def shared(x):
    c=cache.get()
    if c is None or x.dtype!=torch.bfloat16:return rotate(x)
    try: v=x._version
    except RuntimeError:return rotate(x)
    if c and c[0] is x and c[1]==v:return c[2]
    y=rotate(x);c[:]=[x,v,y];return y
class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,reuse):
        ctx.save_for_backward(w)
        with torch.autocast(x.device.type,enabled=False):return F.linear(shared(x) if reuse else rotate(x),w)
    @staticmethod
    def backward(ctx,g):
        w,=ctx.saved_tensors
        with torch.autocast(g.device.type,enabled=False):return rotate((g@w).float()).to(g.dtype),None,None

def trial(seed,shape,rank,fp32):
    gen=torch.Generator().manual_seed(seed)
    x0=torch.randn(shape,generator=gen).to(torch.float32 if fp32 else torch.bfloat16)
    outs=[128,64,64,128,256,256]
    weights=[(torch.randint(-7,8,(o,shape[-1]),generator=gen).bfloat16()*torch.rand((o,shape[-1]//64),generator=gen).bfloat16().repeat_interleave(64,dim=1)) for o in outs]
    factors=[(torch.randn((rank,shape[-1]),generator=gen)*.01,torch.randn((o,rank),generator=gen)*.01) for o in outs]
    grad=[torch.randn((*shape[:-1],o),generator=gen).bfloat16() for o in outs]
    def run(reuse):
        x=x0.clone().requires_grad_(); a=[(p.clone().requires_grad_(),q.clone().requires_grad_()) for p,q in factors];counts.clear();ys=[]
        for indexes in ((0,1,2,3),(4,5)):
            with group():
                for i in indexes:
                    z=x.bfloat16() if fp32 else x
                    y=Frozen.apply(z,weights[i],reuse)+F.linear(F.linear(z,a[i][0].bfloat16()),a[i][1].bfloat16());ys.append(y)
        f=counts['rotate'];torch.autograd.backward(ys,grad)
        return ys,[x.grad]+[v.grad for pair in a for v in pair],f,counts['rotate']-f
    a,b,f1,b1=run(False);c,d,f2,b2=run(True)
    assert all(torch.equal(x,y) for x,y in zip(a+b,c+d)),(seed,shape,rank,fp32)
    assert f1==6 and f2==(6 if fp32 else 2) and b1==b2==6
    return f1,f2

def main():
    n=0;rot=[0,0]
    for args in product(range(4),[(2,17,128),(1,65,256),(3,7,128)],(4,16,32,64),(False,True)):
        a,b=trial(*args);n+=1;rot[0]+=a;rot[1]+=b
    x=torch.randn(3,64).bfloat16();counts.clear()
    with group():
        a=shared(x); assert torch.equal(a,shared(x)); x.add_(1);b=shared(x); assert not torch.equal(a,b); assert counts['rotate']==2
    with group(): shared(x)
    assert counts['rotate']==3
    print('CPU parity cases',n,'forward rotations reference/candidate',rot,'all output/input/LoRA grads bitwise equal; mutation and scope reset passed')

if __name__=="__main__":
    main()
