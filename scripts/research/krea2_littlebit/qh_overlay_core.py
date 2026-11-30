"""CPU-only aligned Q4 replacement tiles for a Q2 base (H64 coordinates)."""
import math
import torch

TILE_ROWS=16
GROUP=64
CAPS=(22,24)  # eighths of a bit
WEIGHTS=(.2,.4,.4)


def plans(m,n,cap,reserve=0):
    if m%TILE_ROWS or n%GROUP or min(m,n)<=0 or cap not in CAPS:
        raise ValueError('unsupported tile geometry/budget')
    limit=m*n*cap//64
    base=m*n//4+2*m*(n//GROUP)
    rowmask=(m+7)//8
    rows=(limit-reserve-base-rowmask)//(n//8)
    mixed=base+rowmask+rows*n//8
    tiles=m//TILE_ROWS*(n//GROUP)
    mask=(tiles+7)//8
    count=(mixed-base-mask)//(TILE_ROWS*GROUP//4)
    if not 0<rows<m or not 0<count<tiles:
        raise ValueError('no feasible mixed budget')
    return dict(cap_bytes=limit,header_reserve=reserve,mixed_rows=rows,mixed_bytes=mixed,
                tile_count=count,tile_bytes=base+mask+count*TILE_ROWS*GROUP//4)


def groups(mask):
    return mask.repeat_interleave(TILE_ROWS,dim=0)


class Fit:
    """Pooled FP32 action objective, FP64 energy sums; no full feature Gram."""
    def __init__(self,z,x,g,d2):
        self.z,self.x,self.g=z.float(),x.float(),g.float()
        self.e=d2.float()-self.z
        self.f=self.x@self.e.T
        self.b=self.g@self.e
        energy=[self.norm(self.z),self.norm(self.x@self.z.T),self.norm(self.g@self.z)]
        if not all(math.isfinite(v) and v>0 for v in energy):
            raise ValueError('invalid teacher energies')
        self.energy=energy
        self.k=[a/b for a,b in zip(WEIGHTS,energy)]
        a,b,c=self.k
        self.gradient=a*self.e+b*(self.f.T@self.x)+c*(self.g.T@self.b)
        xg=self.x.reshape(len(x),-1,GROUP).transpose(0,1).contiguous()
        gg=self.g.reshape(len(g),-1,TILE_ROWS).transpose(0,1).contiguous()
        self.xx=xg.transpose(1,2)@xg
        self.gg=gg.transpose(1,2)@gg

    @staticmethod
    def norm(v):
        return float(v.square().sum(dtype=torch.float64))

    def metrics(self,d):
        e=d.float()-self.z
        vals=[a/b for a,b in zip((self.norm(e),self.norm(self.x@e.T),self.norm(self.g@e)),self.energy)]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError('invalid objective')
        return dict(weight_relative_squared=vals[0],forward_relative_squared=vals[1],
                    backward_relative_squared=vals[2],objective=sum(a*b for a,b in zip(WEIGHTS,vals)))

    def row_scores(self,d):
        v=d.float()-(self.z+self.e)
        a,b,c=self.k
        return (2*self.gradient*v).sum(1)+a*v.square().sum(1)+b*(self.x@v.T).square().sum(0)+c*self.g.square().sum(0)*v.square().sum(1)

    def tile_scores(self,d):
        m,n=self.z.shape
        a,b,c=self.k
        scores=[]
        for i in range(0,m,128):
            j=min(i+128,m)
            v=d[i:j].float()-(self.z[i:j]+self.e[i:j])
            # r=tile-row index, k=column group, a=local row, b=local column.
            t=v.reshape(-1,TILE_ROWS,n//GROUP,GROUP).permute(0,2,1,3).contiguous()
            lin=(2*self.gradient[i:j]*v).reshape(-1,TILE_ROWS,n//GROUP,GROUP).sum((1,3))
            weight=t.square().sum((-1,-2))
            f=((t@self.xx[None])*t).sum((-1,-2))
            back=((self.gg[i//TILE_ROWS:j//TILE_ROWS,None]@t)*t).sum((-1,-2))
            scores.append(lin+a*weight+b*f+c*back)
        out=torch.cat(scores)
        if not torch.isfinite(out).all():
            raise ValueError('invalid tile priority')
        return out


def select(scores,count):
    if not torch.isfinite(scores).all() or not 0<count<=scores.numel():
        raise ValueError('invalid rank/count')
    mask=torch.zeros_like(scores,dtype=torch.bool).flatten()
    mask[scores.flatten().argsort(stable=True)[:count]]=True
    return mask.reshape_as(scores)
