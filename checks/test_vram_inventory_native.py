"""CPU state-inventory comparisons against the actual native backends."""
import pytest
import torch
bnb = pytest.importorskip("bitsandbytes")
from fizgig.families import vram_plan as plan
from fizgig.training.optimizers import create_optimizer


def unique_bytes(obj):
    storages = {}
    def visit(value):
        if torch.is_tensor(value):
            s = value.untyped_storage()
            storages[(str(value.device), s.data_ptr())] = s.nbytes()
        elif isinstance(value, dict):
            for x in value.values():
                visit(x)
        elif isinstance(value, (tuple, list)):
            for x in value:
                visit(x)
    visit(obj)
    return sum(storages.values())


FACTORS = [(16,64),(16,512),(512,16)]


@pytest.mark.parametrize("name,cls", [
    ("adamw8bit","AdamW8bit"), ("pagedadamw8bit","PagedAdamW8bit"),
    ("ademamix8bit","AdEMAMix8bit"), ("pagedademamix8bit","PagedAdEMAMix8bit"),
    ("lion8bit","Lion8bit")])
@pytest.mark.parametrize("threshold", [4096,16384])
def test_native_bnb_tensor_inventory(name,cls,threshold):
    params = [torch.nn.Parameter(torch.ones(shape)) for shape in FACTORS]
    opt = getattr(bnb.optim, cls)(params, lr=.00025, min_8bit_size=threshold)
    for j,p in enumerate(params):
        opt.init_state(opt.param_groups[0], p, 0, j)
    assert unique_bytes(opt.state) == plan._state_inventory(FACTORS,name,{"min_8bit_size":threshold})


@pytest.mark.parametrize("name,args", [
    ("adamw","fused=False foreach=False"), ("adamw","fused=False foreach=False amsgrad=True"),
    ("adafactor",""), ("adafactor","beta1=0.9"),
    ("prodigy","slice_p=4"), ("automagic3","polarity_history=8 fused=False"),
    ("automagic4","polarity_history=8 fused=False")])
def test_native_fp32_tensor_inventory(name,args):
    params = [torch.nn.Parameter(torch.ones(shape)) for shape in FACTORS]
    opt,label = create_optimizer(name,params,1.0 if name=="prodigy" else (1e-6 if name.startswith("automagic") else .00025),args)
    assert "(fallback)" not in label
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    actual = unique_bytes(opt.state)
    predicted = plan._state_inventory(FACTORS,name,plan._args(args))
    assert actual <= predicted
    if name in ("adamw","adafactor","automagic3"):
        assert actual == predicted
    if name=="adafactor" and "beta1" in args:
        assert all("exp_avg" in opt.state[p] for p in params)
