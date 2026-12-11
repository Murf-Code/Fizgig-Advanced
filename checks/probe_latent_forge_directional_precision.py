"""Synthetic full-width CPU precision audit, not actual Krea weights or CUDA.

Standalone: python checks/probe_latent_forge_directional_precision.py
Fixed seed, row-chunked synthetic nibble weights, 32 BF16 tokens. Compare
ideal contraction, rotation/rounding, native BF16 factors and a toy suffix.
The toy suffix is deliberately NOT a replica of Krea 2.
"""
import torch, json
import torch.nn.functional as F

def rms(x): return float(x.double().square().mean().sqrt())

def metrics(a,b):
    a,b=a.double(),b.double(); x,y,e=rms(a),rms(b),rms(a-b)
    return dict(a=x,b=y,error=e/max(x,1e-30),cos=float((a*b).mean())/max(x*y,1e-30))

@torch.no_grad()
def run():
    old_threads=torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        return _run()
    finally:
        torch.set_num_threads(old_threads)

def _run():
    g=torch.Generator().manual_seed(73)
    m,n,t=6144,16384,32
    x=torch.randn(t,n,generator=g).bfloat16()
    u=torch.randn(m,1,generator=g,dtype=torch.float64); u/=u.norm()
    h=torch.ones(1,1,dtype=torch.float64)
    for _ in range(6): h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    h/=8
    xf=x.double(); rot=(xf.reshape(-1,64)@h).reshape_as(xf); rb=rot.bfloat16()
    ar=torch.zeros(1,n,dtype=torch.float64); exact=[]; native=[]; rotated=[]
    for i in range(0,m,128):
        p=torch.randint(0,256,(128,n//2),generator=g,dtype=torch.uint8)
        s=(.03+.10*torch.rand(128,n//64,generator=g)).bfloat16()
        w=(torch.stack((p&15,p>>4),-1).reshape(128,n//64,64).bfloat16().sub(7)*s[:,:,None]).reshape(128,n)
        wd=w.double(); ar+=u[i:i+128].T@wd
        exact.append(rot@wd.T); rotated.append(rb.double()@wd.T); native.append(F.linear(rb,w))
    y64=torch.cat(exact,1); yrot64=torch.cat(rotated,1); y=torch.cat(native,1)
    a=(ar.reshape(-1,64)@h.T).reshape(1,n)
    q=xf@a.T; qrot=rb.double()@ar.T; qbase=y.double()@u
    qnative=F.linear(x,a.bfloat16())
    report=dict(shape=[m,n],tokens=t,base_rms=rms(y),ideal=metrics(y64@u,q),rotation=metrics(q,qrot),base_output_rounding=metrics(qrot,qbase),native_down=metrics(q,qnative),cases=[])
    residual=(torch.randn(t,m,generator=g)*70).bfloat16()
    def suffix(z, dtype, stages=12):
        z=z.to(dtype); out=[z]
        for k in range(stages):
            scale=z.float().square().mean(-1,keepdim=True).sqrt().clamp_min(1)
            v=(z.float()/scale)
            write=(14*torch.tanh(v.roll(29+k*17,-1)+.6*v.roll(113+k*11,-1))).to(dtype)
            z=z+write;out.append(z)
        return out
    for strength in (.125,.5,2.):
        ideal=q@u.T*strength
        hook=qbase@u.T*strength
        delta=F.linear(qnative,(strength*u).bfloat16())
        yh=(y.float()+hook.float()).bfloat16(); ya=y+delta
        gate=.35
        z0=residual+(gate*y).bfloat16(); zh=residual+(gate*yh).bfloat16(); za=residual+(gate*ya).bfloat16()
        base,hk,ad=[suffix(z,torch.bfloat16) for z in (z0,zh,za)]
        fbase,fh,fa=[suffix(z,torch.float32) for z in (residual.float()+gate*y.float(),residual.float()+gate*(y.float()+hook.float()),residual.float()+gate*(y.float()+delta.float()))]
        report['cases'].append(dict(strength=strength,ideal_delta_rms=rms(ideal),preadd=metrics(hook,delta),rounded=metrics(yh.double()-y.double(),ya.double()-y.double()),rounded_equal_fraction=float((yh==ya).float().mean()),residual=metrics(zh.double()-z0.double(),za.double()-z0.double()),suffix=[metrics(h.double()-b.double(),a.double()-b.double()) for b,h,a in zip(base,hk,ad)],fp32_suffix=metrics(fh[-1]-fbase[-1],fa[-1]-fbase[-1])))
    def native_response(strength):
        delta=F.linear(qnative,(strength*u).bfloat16())
        return suffix(residual+(gate*(y+delta)).bfloat16(),torch.bfloat16)[-1].double()-suffix(residual+(gate*y).bfloat16(),torch.bfloat16)[-1].double()
    minus,plus,mid=[native_response(v) for v in (-.5,.5,.25)]
    report['native_secant']={'central_at_quarter':metrics(mid,.25*(plus-minus)),
                             'one_sided_at_quarter':metrics(mid,.5*plus)}
    base=torch.ones(2, dtype=torch.bfloat16); half=2**-8; eps=2**-18
    d1=torch.tensor([half+eps,half-eps]);d2=d1.flip(0)
    h1=(base.float()+d1).bfloat16()-base;h2=(base.float()+d2).bfloat16()-base
    report['boundary']=dict(preadd=metrics(d1,d2),rounded=metrics(h1,h2))
    return report

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
