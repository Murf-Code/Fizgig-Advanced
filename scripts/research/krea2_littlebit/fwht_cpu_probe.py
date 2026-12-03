"""CPU-only H64 FWHT rounding screen, not runtime dispatch."""
import torch
from itertools import product

def run():
    torch.set_num_threads(2)
    h=torch.ones(1,1)
    for _ in range(6): h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    h/=8
    result=[]
    for seed,mode,shape in product(range(4),('normal','wide','cancel','sparse','uniform'),((17,128),(32,6144),(8,16384))):
        g=torch.Generator().manual_seed(seed)
        x=torch.randn(shape,generator=g)
        if mode=='wide': x=x*torch.exp2(torch.randint(-24,25,shape,generator=g).float())
        if mode=='cancel':
            x=x.reshape(-1,64); x[:,1::2]=-x[:,::2]; x[:,0]*=2**-18; x=x.reshape(shape)
        if mode=='sparse': x*=torch.rand(shape,generator=g)<.05
        if mode=='uniform': x=torch.full(shape,0.5); x[:,::3]=-0.5
        x=x.bfloat16().float()
        a=(x.reshape(-1,64)@h).reshape(x.shape)
        y=x.reshape(-1,64)
        for k in (1,2,4,8,16,32):
            z=y.reshape(-1,64//(2*k),2,k); l,r=z[:,:,0,:],z[:,:,1,:]
            y=torch.stack((l+r,l-r),dim=2).reshape(-1,64)
        b=(y/8).reshape(x.shape)
        ar,br=a.bfloat16(),b.bfloat16()
        ref=(x.reshape(-1,64).double()@h.double()).reshape(x.shape).bfloat16()
        result.append(dict(seed=seed,mode=mode,shape=shape,fp32_diff=int((a!=b).sum()),bf16_diff=int((ar!=br).sum()),elements=x.numel(),
                           relative_l2=float((ar.float()-br.float()).norm()/ar.float().norm().clamp_min(1e-30)),
                           dense_vs_fp64=int((ar!=ref).sum()),fwht_vs_fp64=int((br!=ref).sum())))
    return result

if __name__=="__main__":
    import json
    print(json.dumps({"torch":torch.__version__,"cases":run()},indent=2))
