"""Reduced CPU integration with pinned upstream Forge Krea/ModelPatcher source.

GPU services, attention and rotary kernels are stubs, not a live Forge install.
The actual upstream transformer constructor and patcher methods are executed.
"""
import copy
import importlib.util
import logging
import os
from pathlib import Path
import sys
import tempfile
import types
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

root = Path(sys.argv[1])
ext_path = Path(__file__).resolve().parents[1]/"scripts"/"fizgig_refined_int4.py"


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__path__ = []
    sys.modules[name] = m
    if "." in name:
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            setattr(sys.modules[parent], child, m)
    return m


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    if "." in name:
        parent, _, child = name.rpartition(".")
        setattr(sys.modules[parent], child, m)
    return m


cpu = torch.device("cpu")
module("backend")
module("backend.nn")
module("backend.misc")
module("backend.patcher")
module("backend.args", dynamic_args=types.SimpleNamespace(ref_latents=[]))
module("backend.memory_management", get_torch_device=lambda: cpu,
       unet_offload_device=lambda: cpu, cast_to=lambda t, **kw: t.to(**kw),
       module_size=lambda m: sum(v.numel()*v.element_size() for v in m.state_dict().values()),
       synchronize=lambda: None, pin_memory=lambda t: False, unpin_memory=lambda t: None,
       NUM_STREAMS=1)
module("backend.utils", get_attr=lambda m, k: __import__("functools").reduce(getattr,k.split("."),m),
       deepcopy_=copy.deepcopy, pad_to_patch_size=lambda x,*a,**kw:x)
module("backend.float", stochastic_rounding=lambda t,dtype,**kw:t.to(dtype))
module("backend.logging", setup_logger=lambda logger:None)
module("backend.patcher.lora", merge_lora_to_weight=lambda *a,**kw: (_ for _ in ()).throw(AssertionError("Unexpected dense merge")),
       string_to_seed=lambda k:0)
module("backend.quant_ops", QuantizedTensor=type("QuantizedTensor",(),{}),ck=types.SimpleNamespace())
module("backend.attention", attention_function=lambda q,k,v,*a,**kw:F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(-2))
module("backend.misc.image_resize",adaptive_resize=lambda x,*a,**kw:x)

class EmbedND(torch.nn.Module):
    def __init__(self,**kw):
        super().__init__()
    def forward(self,x):
        return None

module("backend.nn.flux",EmbedND=EmbedND,timestep_embedding=lambda t,dim:t.reshape(-1,1).expand(-1,dim))
module("backend.operations",using_forge_operations=lambda **kw:nullcontext(),
       repeat_kv_for_gqa=lambda k,v,*a,**kw:(k,v))
loader = module("backend.loader",_load_unet=lambda path:("ordinary",path),
                load_huggingface_component=lambda *args:"ordinary component",
                preprocess_state_dict=lambda sd:sd)
krea=load("backend.nn.krea",root/"backend/nn/krea.py")
patcher=load("backend.patcher.base",root/"backend/patcher/base.py")
os.environ["FIZGIG_INT4_TEST_IMPORT"]="1"
ext=load("fizgig_int4",ext_path)
del os.environ["FIZGIG_INT4_TEST_IMPORT"]

cfg=dict(features=128,tdim=64,txtdim=128,heads=1,kvheads=1, multiplier=1,
         layers=2,patch=2,channels=16,txtlayers=2,txtheads=1,txtkvheads=1)
guess=types.SimpleNamespace(unet_config=cfg,huggingface_repo="krea/Krea-2-Raw")
module("huggingface_guess",guess=lambda sd:guess)

def fail(fn):
    try:
        fn()
    except (ValueError,RuntimeError):
        return
    raise AssertionError("Invalid input was accepted")

# Exact size from upstream default model shapes, no real full model allocation.
with torch.device("meta"):
    full=krea.SingleStreamDiT()
inventory=full.state_dict()
main=ext.projection_keys(28)
assert main <= set(inventory)
packed_keys={k for k,t in inventory.items() if k in main or
             (ext.EXTRA_LINEAR.fullmatch(k) and t.ndim==2 and t.shape[1]%64==0)}
size=sum(t.numel()*17//32 if k in packed_keys else t.numel()*2
         for k,t in inventory.items())
assert 6_000_000_000 <= size <= 7_000_000_000, size
print(f"Default upstream architecture compact BF16 remainder: {size:,} bytes; {len(packed_keys)} packed matrices")
del inventory,full
torch.manual_seed(42)
raw=krea.SingleStreamDiT(**cfg).bfloat16()
with torch.no_grad():
    for p in raw.parameters():
        p.copy_(torch.randn(p.shape)*.02)
with tempfile.TemporaryDirectory() as tmp:
    src=Path(tmp)/"source.safetensors"
    dst=Path(tmp)/"packed.safetensors"
    save_file(raw.state_dict(),str(src))
    ext.convert_finetune(src,dst,rows=32,compact=True,forge_preflight=True)
    state,_,_=ext.load_standalone(dst,loader)
    model=ext.build_transformer(guess,state,_test_cpu=True)
    packed=[m for m in model.modules() if isinstance(m,ext.PackedLinear)]
    assert len(packed)>len(ext.projection_keys(2))
    assert not any(p.is_meta for p in model.parameters())
    assert model.txtfusion.projector.weight.dtype==torch.bfloat16
    assert all(m.weight.dtype==torch.uint8 for m in packed)
    # Reject malformed precision metadata, missing matrices, and corrupted scales.
    bad_source=Path(tmp)/"bad-source.safetensors"
    source_sd=dict(raw.state_dict())
    source_sd.pop("blocks.0.attn.wq.weight")
    save_file(source_sd,str(bad_source))
    fail(lambda:ext.inspect_source(bad_source,forge_preflight=True))
    source_sd=dict(raw.state_dict())
    source_sd["blocks.0.attn.wq.weight_scale"]=torch.tensor(1.)
    save_file(source_sd,str(bad_source))
    fail(lambda:ext.inspect_source(bad_source,forge_preflight=True))
    source_sd=dict(raw.state_dict())
    source_sd["first.weight"]=torch.randn(128,128).bfloat16()
    save_file(source_sd,str(bad_source))
    fail(lambda:ext.inspect_source(bad_source,forge_preflight=True))
    bad_packed=Path(tmp)/"bad-packed.safetensors"
    with safe_open(str(dst),framework="pt",device="cpu") as f:
        bad_sd={k:f.get_tensor(k) for k in f.keys()}
        bad_meta=f.metadata()
    corrupted=bad_sd["blocks.0.attn.wq.weight"].clone()
    _,scale=ext.parts(corrupted,(128,128))
    scale[0,0]=float("nan")
    bad_sd["blocks.0.attn.wq.weight"]=corrupted
    save_file(bad_sd,str(bad_packed),metadata=bad_meta)
    fail(lambda:ext.load_standalone(bad_packed,loader))
    # Shape and inventory errors fail strictly rather than yielding partial weights.
    broken=dict(state)
    broken.pop("txtfusion.projector.weight")
    fail(lambda:ext.build_transformer(guess,broken,_test_cpu=True))
    broken=dict(state)
    broken["blocks.0.attn.wq.weight"+ext.SHAPE_SUFFIX]=torch.tensor([64,256])
    fail(lambda:ext.build_transformer(guess,broken,_test_cpu=True))

    # Real upstream model forward; substitute CUDA-only kernels with CPU stand-ins.
    # Enable grad mode to take the native RMSNorm branch (all parameters frozen).
    x=torch.randn(1,16,1,4,4).bfloat16()
    context=torch.randn(1,3,2,128).bfloat16()
    t=torch.tensor([.5])
    y=model(x,t,context)
    assert y.shape==x.shape and torch.isfinite(y).all()

    # Exercise real ModelPatcher add, clone, full/partial load, unload.
    ext.install()
    ext.install()
    assert loader._load_unet("ordinary.ckpt")==("ordinary","ordinary.ckpt")
    assert loader.load_huggingface_component(None,None,None,None,None,{})=="ordinary component"
    model.memory_required=lambda input_shape:100
    base=patcher.ModelPatcher(model,cpu,cpu)
    target="blocks.0.attn.wq.weight"
    layer=model.blocks[0].attn.wq
    signal=torch.randn(2,128).bfloat16()
    baseline=layer(signal)
    original=layer.weight.clone()
    adapter_cls=type("LoRAAdapter",(),{"__module__":"comfy.weight_adapter.lora"})
    a=adapter_cls()
    a.weights=(torch.randn(128,4).bfloat16(),torch.randn(4,128).bfloat16(),4.,None,None,None)
    clone=base.clone()
    assert clone.add_patches({target:a},strength_patch=.25,online_mode=False)==[target]
    assert target not in clone.patches and target in clone.weight_wrapper_patches
    assert target not in base.weight_wrapper_patches
    assert clone.memory_required([1,16,4,4])>100
    clone.patch_model(cpu)
    expected=baseline+.25*F.linear(F.linear(signal,a.weights[1]),a.weights[0])
    assert torch.equal(layer(signal),expected)
    assert torch.equal(layer.weight,original)
    # Second adapter and clone independence.
    two=clone.clone()
    two.add_patches({target:a},strength_patch=.125)
    assert len(two.weight_wrapper_patches[target])==2
    assert len(clone.weight_wrapper_patches[target])==1
    clone.unpatch_model(cpu)
    assert torch.equal(layer(signal),baseline)
    two.patch_model(cpu,lowvram_model_memory=1)
    assert torch.equal(layer(signal),expected+.125*F.linear(F.linear(signal,a.weights[1]),a.weights[0]))
    two.unpatch_model(cpu)
    assert torch.equal(layer(signal),baseline)
    assert torch.equal(layer.weight,original)
    fail(lambda:base.patch_weight_to_device(target,return_weight=True))
    plain=torch.nn.Sequential(torch.nn.Linear(2,2))
    plain.memory_required=lambda input_shape:123
    p=patcher.ModelPatcher(plain,cpu,cpu)
    assert p.memory_required([1])==123
    assert p.add_patches({"0.weight":a},online_mode=False)==["0.weight"]
    assert "0.weight" in p.patches
print("Pinned upstream Krea constructor/forward and ModelPatcher lifecycle passed with CPU service stubs.")
