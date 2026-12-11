"""Learning-first full-model research helpers; fixed A, independently held-out targets.

Teacher weights generate labels only. The explicitly labeled oracle control
is the sole strategy permitted to see the teacher direction.
"""
from dataclasses import replace
import math
import torch

from fizgig.training.lora_edit import LossGate
from .adaptive import adaptive_directions
from .controller import solve_cycle
from .directions import activation_directions
from .readout import fit_readout_cycle


@torch.no_grad()
def known_teacher(original, seed, scale):
    generator=torch.Generator().manual_seed(seed+923117)
    direction=torch.randn(original.shape,generator=generator,dtype=torch.float64)
    return (original.double()+scale*direction/direction.norm()).to(original.dtype)


@torch.no_grad()
def teacher_cases(predict, cases, teacher):
    return [replace(c,target=predict(teacher,c),objective="synthetic_teacher") for c in cases]


@torch.no_grad()
def loss_mean(predict, factor, bank):
    return math.fsum(float((predict(factor,c).double()-c.target.double()).square().mean())*
                     c.loss_weight for c in bank)/len(bank)


@torch.no_grad()
def probe_signal(predict, factor, direction, case):
    p=predict(factor,case).double()
    repeat=predict(factor,case).double()
    rows=[]
    for step in (.0625,.25,1.,4.):
        plus=predict((factor.double()+step*direction).to(factor.dtype),case).double()
        minus=predict((factor.double()-step*direction).to(factor.dtype),case).double()
        rows.append(dict(step=step,changed_fraction=float((plus!=p).double().mean()),
                         rms=float((plus-p).square().mean().sqrt()),
                         central_rms=float((plus-minus).square().mean().sqrt()/(2*step)),
                         asymmetry_rms=float((plus+minus-2*p).square().mean().sqrt())))
    return dict(repeat_rms=float((p-repeat).square().mean().sqrt()),probes=rows)


def learning_solver(config, name, *, oracle_direction=None):
    """Return a session callback; only oracle may receive privileged direction."""
    mode=config["experiment"]
    if (oracle_direction is not None)!=(mode=="oracle"):
        raise ValueError("teacher direction is restricted to the oracle control")
    def run(session, discovery, selection, confirmation):
        cfg=session.config
        backend,group=session.backend,session.group
        gate=LossGate(cfg.min_gain,cfg.max_regression)
        if mode=="readout":
            b=group.unpack(session.factor)[name]
            result=fit_readout_cycle(backend,name,b,discovery,selection,confirmation,
                                    damping=cfg.damping,radius=cfg.radius,gate=gate)
            return replace(result,factor=result.factor.reshape(-1))
        if mode=="oracle":
            ds=(oracle_direction,)
        elif mode=="activation":
            b=group.unpack(session.factor)[name]
            ds=tuple(d.reshape(-1) for d in activation_directions(
                backend,name,b,discovery,count=cfg.directions))
        elif mode in ("adaptive","random"):
            ds=adaptive_directions(session.factor,session.history if mode=="adaptive" else (),
                    count=cfg.directions,reuse=cfg.reuse if mode=="adaptive" else 0,
                    seed=cfg.seed+session.cycle,max_basis_elements=cfg.max_basis_elements)
        else:
            raise ValueError("unknown learning solver")
        with group.prefix_predictor(backend,max_cache_bytes=cfg.max_cache_bytes) as predict:
            return solve_cycle(session.factor,ds,discovery,selection,confirmation,predict,
                    step=cfg.step,damping=cfg.damping,radius=cfg.radius,gate=gate,
                    max_directions=cfg.directions,max_response_elements=cfg.max_response_elements,
                    scheme=config["scheme"])
    return run
