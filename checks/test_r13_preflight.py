import pytest
import torch
from fizgig.training.r13_preflight import install_r13_preflight

class MockRound13(torch.optim.Optimizer):
    """Mutation-first surrogate: guard must prevent even an earlier pair update."""
    def __init__(self):
        self.pairs = [(torch.nn.Parameter(torch.ones(2,3)),
                       torch.nn.Parameter(torch.ones(4,2))) for _ in range(2)]
        super().__init__([{"params":list(p)} for p in self.pairs], {"tangent_clip":1., "lr":.005, "max_delta_norm":.1})
        self.magnitude_scale = 3.
        self._adapter_scales = [1.,1.]
        self.clips_internally = True
        self.counter = 0
        install_r13_preflight(self)
    @torch.no_grad()
    def step(self, closure=None):
        self.counter += 1
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["step"] = 1
                    p.grad.mul_(.5)
                    p.add_(p.grad)

@pytest.mark.parametrize("failure", ["incomplete","nan","inf","clip","scale","factor","lr","cap"])
def test_rejects_entire_update_before_any_mutation(failure):
    opt = MockRound13()
    for p in sum([list(p) for p in opt.pairs],[]):
        p.grad = torch.ones_like(p)
    a,b = opt.pairs[-1]
    if failure == "incomplete": b.grad = None
    if failure == "nan": b.grad[0,0] = float("nan")
    if failure == "inf": b.grad[0,0] = float("inf")
    if failure == "clip": opt.param_groups[-1]["tangent_clip"] = float("nan")
    if failure == "scale": opt._adapter_scales[-1] = float("inf")
    if failure == "lr": opt.param_groups[-1]["lr"] = float("nan")
    if failure == "cap": opt.param_groups[-1]["max_delta_norm"] = 0.
    if failure == "factor":
        with torch.no_grad(): b[0,0] = float("nan")
    params = [p for g in opt.param_groups for p in g["params"]]
    before = [(p.detach().clone(),None if p.grad is None else p.grad.clone()) for p in params]
    with pytest.raises((ValueError,FloatingPointError)):
        opt.step()
    assert opt.counter == 0 and not opt.state
    for p,(old,grad) in zip(params,before):
        torch.testing.assert_close(p,old,rtol=0,atol=0,equal_nan=True)
        if grad is None: assert p.grad is None
        else: torch.testing.assert_close(p.grad,grad,rtol=0,atol=0,equal_nan=True)

def test_valid_and_inactive_pairs():
    opt = MockRound13()
    for p in opt.pairs[0]: p.grad = torch.ones_like(p)
    opt.step()
    assert opt.counter == 1
    for p in opt.pairs[0]: assert torch.equal(p,torch.full_like(p,1.5))
    for p in opt.pairs[1]: assert torch.equal(p,torch.ones_like(p)) and p not in opt.state
