"""FP16 CPU reference paths across model families; no CUDA qualification."""
import pytest
import torch

from fizgig.training.execution_precision import ExecutionPolicy
from fizgig.families.registry import FAMILIES, get


@pytest.mark.parametrize("key", list(FAMILIES))
def test_explicit_family_precision(key):
    driver = get(key).load_driver()
    driver.configure_execution(ExecutionPolicy("fp16", "fp16"))
    assert driver.compute_dtype == torch.float16
    assert get(key).load_driver().compute_dtype == torch.bfloat16


@pytest.mark.parametrize("key", list(FAMILIES))
def test_family_shared_update_contract_and_bf16_isolation(key):
    """Exercise the real driver hooks for every registered family, not just dtype dispatch."""
    fp16 = get(key).load_driver()
    bf16 = get(key).load_driver()
    fp16.configure_execution(ExecutionPolicy("fp16", "fp16"))
    fp16.enable_loss_scaling("cpu")
    bf16.enable_loss_scaling("cpu")
    tx = fp16._loss_scale_transaction
    assert tx is not None
    assert bf16._loss_scale_transaction is None
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    q = torch.nn.Parameter(p.detach().clone())
    opt = torch.optim.SGD([p], lr=.125, momentum=.9)
    control = torch.optim.SGD([q], lr=.125, momentum=.9)
    initial_scale = tx.scaler.get_scale()

    # An overflow must not mutate weights or create optimizer state.
    fp16.backward_loss(p.sum())
    p.grad[0] = float("inf")
    assert not tx.prepare(opt)
    assert p.grad is None and not opt.state
    assert torch.equal(p, q)
    assert tx.scaler.get_scale() == initial_scale / 2

    # The next finite update must be identical to an unscaled control.
    fp16.backward_loss(p.sum())
    bf16.backward_loss(q.sum())
    assert tx.prepare(opt)
    assert torch.equal(p.grad, q.grad)
    opt.step()
    tx.finish()
    control.step()
    assert torch.equal(p, q)
    assert torch.equal(opt.state[p]["momentum_buffer"], control.state[q]["momentum_buffer"])
    assert tx.state_dict()["scale"] == initial_scale / 2
    assert bf16.compute_dtype == torch.bfloat16


def test_convrot_fp16_rescale_before_output_cast():
    from fizgig.minimax.convrot import ConvRotInt8Linear
    layer = ConvRotInt8Linear(64, 4, rot=1, compute_dtype=torch.float16)
    layer.qdata.fill_(127)
    layer.wscale.fill_(.001)
    x = torch.full((2,64), 100., dtype=torch.float16, requires_grad=True)
    y = layer(x)
    expected = (x.detach().float() @ layer.qdata.float().t() * layer.wscale.flatten()).half()
    assert torch.isfinite(y).all() and torch.equal(y, expected)
    y.float().sum().backward()
    assert torch.equal(x.grad, (torch.ones(2,4) @ (layer.qdata.float() * layer.wscale)).half())


def test_flux3_pack_precision():
    from fizgig.flux3 import sampling as S
    from fizgig.flux3.model import IN_CHANNELS
    x = torch.zeros(1, IN_CHANNELS["image"])
    txt = torch.zeros(2, IN_CHANNELS["text"])
    p = S.pack([[S.text_item(txt, "cpu", torch.float16), None, (x, S.image_ids(1,1,"cpu"))]], dtype=torch.float16)
    assert p.data["text"].dtype == p.data["image_cond"].dtype == torch.float16
    assert all(v.dtype == torch.float16 for v in p.timesteps.values())


@pytest.mark.parametrize("key", ["moss_image", "qwen_image21", "fibo2"])
def test_miniature_fp16_forward_backward(key):
    torch.manual_seed(12)
    driver = get(key).load_driver()
    driver.configure_execution(ExecutionPolicy("fp16", "fp16"))
    if key == "moss_image":
        from fizgig.moss_image.model import MOSSImageDiT
        model = MOSSImageDiT(dim=64, ffn_dim=96, num_heads=4, num_layers=1,
                             text_dim=24, freq_dim=32, latent_channels=8)
        x = torch.randn(1,8,8,8)
        cond = {"hidden_states": torch.randn(1,5,24)}
    elif key == "qwen_image21":
        from fizgig.qwen_image21.model import QwenImage21DiT
        model = QwenImage21DiT(num_layers=1, attention_head_dim=16, num_attention_heads=2,
                              context_in_dim=24, axes_dims_rope=(4,6,6))
        x = torch.randn(1,64,8,8)
        cond = {"hidden_states": torch.randn(1,5,24)}
    else:
        from fizgig.fibo2.model import Fibo2DiT
        model = Fibo2DiT(dim=64, n_layers=2, n_refiner_layers=1, n_heads=4, cap_feat_dim=24,
                         injection_layer_ids=(0,1), perceiver_num_layers=1, min_num_gist_tokens=4,
                         max_num_gist_tokens=8, gist_step=2, gist_min_text_len=2, gist_max_text_len=12,
                         axes_dims=(4,6,6), axes_lens=(64,32,32))
        x = torch.randn(1,32,8,8)
        cond = {"tokens":torch.randn(1,1,3,6,24),"mask":torch.ones(1,1,6,dtype=torch.bool)}
    model = model.float().eval()
    for p in model.parameters():
        if p.dim() > 1 and float(p.abs().sum()) == 0:
            torch.nn.init.normal_(p, std=.025)
    with torch.autocast("cpu", dtype=torch.float16):
        loss, _ = driver.training_loss(model, x, cond, torch.Generator().manual_seed(20))
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("magnitude", [4096., 0.0001])
def test_zimage_half_rmsnorm_finite(magnitude):
    from fizgig.zimage.model import RMSNorm
    norm = RMSNorm(8).half()
    x = (torch.arange(1, 9).float() * magnitude).half().requires_grad_()
    y = norm(x)
    ref = x.detach().float()
    ref = ref * torch.rsqrt(ref.square().mean() + norm.eps)
    assert torch.isfinite(y).all() and torch.allclose(y.float(), ref, rtol=.002, atol=.001)
    y.float().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(norm.weight.grad).all()


def test_refined_reference_backend_selection(monkeypatch):
    from fizgig.krea2 import refined_int4_loader as loader
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(loader.runtime, "triton", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert loader.check_device("cuda", torch.float16) == "torch_fp16"
    with pytest.raises(RuntimeError, match="BF16"):
        loader.check_device("cuda", torch.bfloat16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
    with pytest.raises(RuntimeError, match="SM75"):
        loader.check_device("cuda", torch.float16)


def test_int8_fp16_fallback_keeps_fp32_weight_under_outer_autocast(monkeypatch):
    from fizgig.modules import int8_train as mod

    def unsupported(*args, **kwargs):
        raise RuntimeError("forced unsupported INT8 kernel")

    monkeypatch.setattr(torch, "_int_mm", unsupported)
    x = torch.full((2, 64), 30000., dtype=torch.float16)
    w = torch.full((4, 64), 127, dtype=torch.int8)
    scale = torch.full((1, 4), 1e-10, dtype=torch.float32)
    expected = (x.float() @ (w.float() * scale.t()).t()).half()
    assert (expected > 0).all()
    with torch.autocast("cpu", dtype=torch.float16):
        actual = mod._Int8FrozenLinear.apply(x, w, scale, None)
    assert torch.equal(actual, expected)


def test_int8_fp16_rotated_backward_fallback_keeps_accumulator_fp32(monkeypatch):
    from fizgig.modules import int8_train as mod

    def unsupported(*args, **kwargs):
        raise RuntimeError("forced unsupported INT8 kernel")

    monkeypatch.setattr(torch, "_int_mm", unsupported)
    x = torch.zeros(1, 64, dtype=torch.float16, requires_grad=True)
    w = torch.zeros(64, 64, dtype=torch.int8)
    scale = torch.ones(1, 64, dtype=torch.float32)
    rotated = torch.full((64, 64), 127, dtype=torch.int8)
    rotated_scale = torch.full((1, 64), .001, dtype=torch.float32)
    dy = torch.zeros(1, 64, dtype=torch.float16)
    dy[0, 0] = 1.
    gh = dy.float() @ mod._hadamard(64, dy.device)
    q, s = mod._quant_per_token(gh)
    expected = ((q.float() @ rotated.float().t()) * s * rotated_scale).half()
    assert torch.isfinite(expected).all() and (expected > 0).all()
    with torch.autocast("cpu", dtype=torch.float16):
        y = mod._Int8FrozenLinear.apply(x, w, scale, None, rotated, rotated_scale)
        y.backward(dy)
    assert torch.equal(x.grad, expected)
