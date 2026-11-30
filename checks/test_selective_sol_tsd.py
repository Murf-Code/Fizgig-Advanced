import pytest
import torch
from fizgig.training.lora_tsd import LoRATSD

def test_half_pair_preflight_does_not_mutate_earlier_pair():
    a,b,c,d=[torch.nn.Parameter(torch.ones(2,2)) for _ in range(4)]
    opt=LoRATSD([(a,b),(c,d)])
    a.grad,b.grad,c.grad=[torch.ones_like(p) for p in (a,b,c)]
    before=[p.detach().clone() for p in (a,b,c,d)]
    with pytest.raises(RuntimeError,match="both factor"):
        opt.step()
    assert opt._step_count==0 and not opt.state
    assert all(torch.equal(x,y) for x,y in zip(before,(a,b,c,d)))
