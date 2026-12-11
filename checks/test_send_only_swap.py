"""Send-only block swap (fizgig.krea2.offloading.LoRAStreamOffloader) for Krea 2 and MOSS-Image LoRA runs.

A LoRA never changes the base model, so the CPU copy of a swapped block is always current: the classic swap's copy back
(device -> host) is pure overhead. Send-only keeps each streamed block's weights on the CPU, copies them host -> device
into a small GPU ring for use, and drops the GPU copy by re-pointing the module at the CPU copy - nothing comes back.

These checks drive the real offloader, the real Krea 2 / MOSS-Image block loops, swap switches, drivers and Fizgig's own
LoRA / LoKR adapters on CPU tiny models (the copy engine there is a plain synchronous copy - the ring residency, the
evictions, the backward hooks and gradient checkpointing's recompute are all the real code). Against the same model with
no block swap at all, the losses, LoRA gradients and LoRA weights after several AdamW steps - with validation-style
forward-only passes and MOSS's preview park in between - come out bit-identical. They also count the weight bytes each
swap moves per training step: send-only moves the same host -> device bytes as the classic swap and nothing back.
Real speed needs a GPU run."""
import os
import sys
import types

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fizgig.families.lora import LoRALinear  # noqa: E402
from fizgig.krea2 import offloading  # noqa: E402
from fizgig.krea2.driver import Krea2Driver  # noqa: E402
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT  # noqa: E402
from fizgig.moss_image.driver import MOSSImageDriver  # noqa: E402
from fizgig.moss_image.model import MOSSImageDiT  # noqa: E402
from fizgig.modules import offloading as shared_offloading  # noqa: E402

CPU = torch.device("cpu")
KCFG = SingleMMDiTConfig(features=64, tdim=32, txtdim=32, heads=4, multiplier=2, layers=8, patch=1, channels=4,
                         kvheads=2, txtlayers=2, txtheads=4, txtkvheads=4)
MTINY = dict(dim=64, ffn_dim=96, num_heads=4, num_layers=6, text_dim=48, freq_dim=32, latent_channels=16)
STEPS = 4


@pytest.fixture(autouse=True)
def _one_thread():
    """One CPU thread: the int8 path's multi-threaded CPU kernels are not run-to-run deterministic (two runs of the same
    unswapped model differ by ~1e-3 in a gradient now and then), and these checks compare bit for bit."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ---- models -------------------------------------------------------------------------------------------------------
def _wrap(blocks, names, kind, device=CPU):
    """Fizgig's own adapters on the block Linears (families/lora.py), seeded so every model gets the same ones."""
    torch.manual_seed(123)
    for block in blocks:
        for name, child in list(block.named_modules()):
            if isinstance(child, nn.Linear) and name.split(".")[-1] in names:
                parent = block.get_submodule(name.rpartition(".")[0]) if "." in name else block
                w = LoRALinear(child)
                w.home = CPU  # initialize identically before moving adapters to the training device
                if kind == "lokr":
                    w.add_lokr("lora", True, factor=4)
                    nn.init.normal_(w.adapters["lora"].lokr_w2, std=0.02)
                else:
                    w.add("lora", 4, 4, True)
                    nn.init.normal_(w.adapters["lora"][1].weight, std=0.02)
                w.adapters.to(device)
                setattr(parent, name.split(".")[-1], w)


def _int8(model, blocks):
    from fizgig.families import quant
    drv = types.SimpleNamespace(int8_fp32_scales=True)
    for b in blocks:
        for m in b.modules():
            if type(m) is nn.Linear:
                quant._quantize_one(m, drv, "int8", CPU)


def _krea(mode, kind="lora", int8=False, swap=4, device=CPU):
    torch.manual_seed(0)
    m = SingleStreamDiT(KCFG)
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.requires_grad_(False)
    if int8:
        _int8(m, m.blocks)
    if mode != "none":
        Krea2Driver().enable_block_swap(m, swap, device, True, send_only=(mode == "send"))
    else:
        m.to(device)
    _wrap(m.blocks, {"qkv", "q", "k", "v", "proj", "o", "out", "w1", "w2", "w3", "down", "up", "gate"}, kind, device)
    m.enable_gradient_checkpointing()
    m.train()
    return m


def _krea_batch(step, batch=2):
    g = torch.Generator().manual_seed(100 + step)
    L, T = 6, 5
    img = torch.randn(batch, L, 4, generator=g)
    ctx = torch.randn(batch, T, 2, 32, generator=g)
    t = torch.rand(batch, generator=g)
    pos = torch.randn(batch, L + T, 3, generator=g)
    mask = torch.ones(batch, L + T, dtype=torch.bool)
    mask[1, L + 3:] = False
    return img, ctx, t, pos, mask


def _krea_fwd(m, step):
    device = m.first.weight.device
    img, ctx, t, pos, mask = (x.to(device) for x in _krea_batch(step))
    return (m(img, ctx, t, pos, mask) - img).square().mean()


def _moss(mode, kind="lora", swap=3, device=CPU):
    torch.manual_seed(0)
    m = MOSSImageDiT(**MTINY)
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.requires_grad_(False)
    if mode != "none":
        MOSSImageDriver().enable_block_swap(m, swap, device, True, send_only=(mode == "send"))
        m.switch_block_swap_for_training()
    else:
        m.to(device)
    _wrap(m.layers, {"q", "v", "ffn_down"}, kind, device)
    m.enable_gradient_checkpointing(True)
    m.train()
    return m


def _moss_fwd(m, step, batch=2):
    g = torch.Generator().manual_seed(200 + step)
    x = torch.randn(batch, 16, 4, 6, generator=g)
    ctx = torch.randn(batch, 9, 48, generator=g)
    mask = torch.zeros(batch, 9, dtype=torch.bool)
    mask[0, :9] = True
    if batch > 1:
        mask[1, :4] = True
    t = torch.tensor([900.0, 300.0][:batch])
    device = m.video_embedder.weight.device
    x, t, ctx, mask = (v.to(device) for v in (x, t, ctx, mask))
    return (m(x, t, ctx, mask) - x).square().mean()


def _lora_params(m):
    return {n: p for n, p in m.named_parameters() if p.requires_grad}


def _train(m, fwd, driver, between=None, *, reclaim=False, optimizer_id="adamw"):
    """STEPS AdamW steps; `between(step)` runs between steps (a validation forward, a preview park)."""
    params = _lora_params(m)
    if optimizer_id == "adamw":
        opt = torch.optim.AdamW(list(params.values()), lr=1e-2)
    else:
        from fizgig.training.optimizers import create_optimizer
        opt, label = create_optimizer(optimizer_id,list(params.values()),.00045,"chunk_memory_mib=.01")
        assert label.startswith(optimizer_id)
    losses, grads = [], []
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = fwd(m, step)
        loss.backward()
        losses.append(loss.detach().clone())
        grads.append({n: p.grad.clone() for n, p in params.items()})
        opt.step()
        if reclaim:
            from fizgig.training import vram_reclaim
            old_ring = tuple(m.offloader.ring_flat) if getattr(m,"offloader",None) else ()
            # Keep multi-chunk CPU coverage without invoking a full Python GC
            # for every 1 KiB of this tiny model's state.
            from unittest.mock import patch
            chunk_bytes = min(64 * 1024, max(1, sum(
                p.numel() * p.element_size() for p in params.values()) // 2))
            with patch.object(vram_reclaim, "_flush", wraps=vram_reclaim._flush) as flush:
                res = vram_reclaim.reclaim(modules=(m,),optimizers=(opt,),device="cpu",
                                          chunk_bytes=chunk_bytes,probe_windows=False)
                # Initial/final flushes, one per ring slot, and at least two
                # non-ring chunks. The real reclaim/GC path still executes.
                assert flush.call_count >= 2 + len(old_ring) + 2
            assert res["bytes"] > 0
            if old_ring:
                for old,new,views in zip(old_ring,m.offloader.ring_flat,m.offloader.ring_param):
                    assert new is not old and torch.equal(new,old)
                    assert all(p.untyped_storage().data_ptr()==new.untyped_storage().data_ptr() for p in views)
        if between is not None:
            between(step)
    return losses, grads, {n: p.detach().clone() for n, p in params.items()}


def _same(a, b):
    la, ga, wa = a
    lb, gb, wb = b
    assert all(torch.equal(x, y) for x, y in zip(la, lb)), (la, lb)
    for x, y in zip(ga, gb):
        assert x.keys() == y.keys()
        for n in x:
            assert torch.equal(x[n], y[n]), n
    assert wa.keys() == wb.keys() and all(torch.equal(wa[n], wb[n]) for n in wa)


def _val(driver, m, fwd):
    def between(step):
        driver.block_swap_mode(m, inference=True)        # the fixed validation / a preview: forward-only streaming
        with torch.no_grad():
            m.eval()
            fwd(m, 50 + step)
            m.train()
        driver.block_swap_mode(m, inference=False)
    return between


# ---- parity -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_krea2_send_only_matches_no_swap(kind):
    ref = _train(_krea("none", kind), _krea_fwd, Krea2Driver())
    m = _krea("send", kind)
    assert isinstance(m.offloader, offloading.LoRAStreamOffloader)
    assert m.offloader.S == 6 and m.offloader.B == 2         # 4 swapped + the 2-slot ring: the classic swap's VRAM
    _same(_train(m, _krea_fwd, Krea2Driver(), _val(Krea2Driver(), m, _krea_fwd)), ref)


def test_krea2_send_only_int8_base():
    ref = _train(_krea("none", int8=True), _krea_fwd, Krea2Driver())
    m = _krea("send", int8=True)
    assert isinstance(m.offloader, offloading.LoRAStreamOffloader)
    streamed = [mm for mm in m.blocks[m.offloader.stream_idx[0]].modules() if getattr(mm, "_is_int8", False)]
    assert streamed and all(mm.weight.dtype == torch.int8 for mm in streamed)    # int8 codes stream as they are
    _same(_train(m, _krea_fwd, Krea2Driver(), _val(Krea2Driver(), m, _krea_fwd)), ref)


@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_moss_send_only_matches_no_swap(kind):
    ref = _train(_moss("none", kind), _moss_fwd, MOSSImageDriver())
    m = _moss("send", kind)
    assert isinstance(m.offloader, offloading.LoRAStreamOffloader)
    drv = MOSSImageDriver()
    val = _val(drv, m, _moss_fwd)

    def between(step):
        val(step)
        if step == 1:            # the SFT preview's park and unpark: re-enters enable_block_swap bare, both ways
            tok = drv.park_for_preview(m, CPU)
            assert isinstance(m.offloader, offloading.LoRAStreamOffloader)
            drv.unpark_after_preview(m, CPU, tok)
            assert isinstance(m.offloader, offloading.LoRAStreamOffloader) and m.blocks_to_swap == 3
    _same(_train(m, _moss_fwd, drv, between), ref)


def test_base_weights_never_change():
    m = _krea("send")
    before = {i: [w.clone() for w in m.offloader.cpu_master[i]] for i in m.offloader.stream_idx}
    _train(m, _krea_fwd, Krea2Driver())
    for i, ws in before.items():
        assert all(torch.equal(a, b.data) for a, b in zip(ws, m.offloader.cpu_master[i]))
        assert all(not p.requires_grad for p in m.offloader.cpu_master[i])


# ---- copies per step ------------------------------------------------------------------------------------------------
def _block_bytes(block):
    return sum(mm.weight.numel() * mm.weight.element_size() for mm in block.modules()
               if hasattr(mm, "weight") and mm.weight is not None and mm.__class__.__name__.endswith("Linear"))


def _classic_tally(monkeypatch, cls, m, fwd):
    """The classic offloader's real schedule, counted: each swap = one block device -> host + one host -> device. The
    move itself is skipped (on CPU there is nowhere to move to), so the step runs the plain model's maths."""
    tally = {"h2d_bytes": 0, "d2h_bytes": 0, "swaps": 0}

    def submit(self, blocks, to_cpu, to_cuda):
        tally["swaps"] += 1
        tally["d2h_bytes"] += _block_bytes(blocks[to_cpu])
        tally["h2d_bytes"] += _block_bytes(blocks[to_cuda])
    monkeypatch.setattr(cls, "_submit_move_blocks", submit)
    monkeypatch.setattr(cls, "prepare_block_devices_before_forward", lambda self, blocks: None)
    fwd(m, 0).backward()                       # warm-up step, then count one steady-state step
    for k in tally:
        tally[k] = 0
    fwd(m, 1).backward()
    return tally


def _send_tally(m, fwd):
    fwd(m, 0).backward()
    t0 = dict(m.offloader.transfers)
    fwd(m, 1).backward()
    return {k: m.offloader.transfers[k] - t0[k] for k in t0}


@pytest.mark.parametrize("family", ["krea2", "moss"])
def test_copies_per_step(monkeypatch, family, capsys):
    if family == "krea2":
        classic, send, fwd, cls = _krea("classic"), _krea("send"), _krea_fwd, offloading.ModelOffloader
    else:
        # one picture: MOSS's forward runs a batch's pictures one by one (upstream's forward_batch is the batched one)
        classic, send, cls = _moss("classic"), _moss("send"), shared_offloading.ModelOffloader
        fwd = lambda m, step: _moss_fwd(m, step, batch=1)      # noqa: E731
    assert type(classic.offloader) is cls
    s = _send_tally(send, fwd)
    c = _classic_tally(monkeypatch, cls, classic, fwd)
    swap = classic.blocks_to_swap
    assert c["swaps"] == 2 * swap                            # S out-and-in exchanges forward, S backward
    assert s["d2h_bytes"] == 0 and s["d2h_copies"] == 0      # nothing ever comes back
    assert s["h2d_copies"] == 2 * swap                       # the same blocks' worth sent, one coalesced copy each
    # the same host -> device payload (the flat block buffer adds only 256-byte alignment padding)
    assert c["h2d_bytes"] <= s["h2d_bytes"] <= c["h2d_bytes"] * 1.05
    with capsys.disabled():
        print(f"\n[{family}] per step: classic {c['h2d_bytes'] + c['d2h_bytes']} B "
              f"(H2D {c['h2d_bytes']} + D2H {c['d2h_bytes']}, {c['swaps']} swaps); "
              f"send-only {s['h2d_bytes']} B (H2D only, {s['h2d_copies']} copies)")


# ---- when send-only is used ---------------------------------------------------------------------------------------
def test_plan():
    from fizgig.families.train import send_only_plan
    assert send_only_plan(True, 24, "int8", True, 0, False) is True
    assert send_only_plan(False, 24, "int8", True, 0, False) is False      # switched off
    assert send_only_plan(True, 0, "int8", True, 0, False) is False        # no swap
    assert send_only_plan(True, 24, "nf4", True, 0, False) is False        # NF4 never swaps
    assert send_only_plan(True, 24, "int8", False, 0, False) is False      # un-checkpointed: the ring would be stale
    assert send_only_plan(True, 24, "int8", True, 3, False) is False       # some blocks un-checkpointed
    assert send_only_plan(True, 24, "int8", True, 0, True) is False        # a fine-tune trains the base


def test_it_stands_down_where_it_wont_help(caplog):
    import logging
    from fizgig.families import train as T
    big = T.SEND_ONLY_LOW_RAM_GB + 32
    assert T.send_only_wont_help(24, 0.5, ram_gb=big) == ""                         # helps: plenty of RAM, 24 blocks
    assert "system RAM" in T.send_only_wont_help(24, 0.5, ram_gb=31.8)              # a 32 GB PC
    assert "only 3 blocks" in T.send_only_wont_help(3, 0.5, ram_gb=big)
    assert T.send_only_wont_help(T.SEND_ONLY_MIN_BLOCKS, 0.5, ram_gb=big) == ""
    assert "MP" in T.send_only_wont_help(24, T.SEND_ONLY_MAX_MP + 0.1, ram_gb=big)  # big pictures
    assert T.send_only_wont_help(24, T.SEND_ONLY_MAX_MP, ram_gb=big) == ""
    with caplog.at_level(logging.INFO):
        assert T.send_only_plan(True, 24, "int8", True, 0, False, wont_help="only 3 blocks swapped") is False
    assert "Faster block swap is off for this run: only 3 blocks swapped" in caplog.text
    assert "Override automatic eligibility checks" in caplog.text                                 # how to switch it back on


def test_falls_back_to_classic():
    torch.manual_seed(0)
    m = SingleStreamDiT(KCFG)
    m.requires_grad_(False)
    m.blocks[6].attn.requires_grad_(True)                      # a trained base weight: must never stream one-way
    assert "trainable" in offloading.send_only_unfit(list(m.blocks), 8, 6)
    Krea2Driver().enable_block_swap(m, 4, "cpu", True, send_only=True)
    assert type(m.offloader) is offloading.ModelOffloader
    m.blocks[6].attn.requires_grad_(False)
    blocks = list(m.blocks)
    blocks[3] = SingleStreamDiT(SingleMMDiTConfig(**{**KCFG.__dict__, "features": 128, "heads": 8})).blocks[0].requires_grad_(False)
    assert "differ" in offloading.send_only_unfit(blocks, 8, 6)
    assert offloading.send_only_unfit(list(m.blocks), 8, 6) is None


def test_moss_classic_by_default_and_on_request():
    assert type(_moss("classic").offloader) is shared_offloading.ModelOffloader
    m = _moss("send")
    m.enable_block_swap(2, CPU, True)                          # bare re-entry keeps the run's mode
    assert isinstance(m.offloader, offloading.LoRAStreamOffloader)
    m.enable_block_swap(2, CPU, True, send_only=False)
    assert type(m.offloader) is shared_offloading.ModelOffloader


def test_load_base_passes_it_only_to_drivers_that_offer_it(monkeypatch):
    from fizgig.families import quant
    seen = {}

    class Drv:
        send_only_block_swap = False

        def load_planned(self, *a):
            return None

        def max_blocks_to_swap(self, dit=None):
            return 10

        def load_dit(self, path, device):
            return nn.Linear(2, 2)

        def enable_block_swap(self, dit, n, device, supports_backward):
            seen["classic"] = n
    monkeypatch.setattr(quant, "quantize", lambda *a, **k: 0)
    quant.load_base(Drv(), "x", "cpu", "int8", 4, send_only=True)
    assert seen == {"classic": 4}

    class Drv2(Drv):
        send_only_block_swap = True

        def enable_block_swap(self, dit, n, device, supports_backward, send_only=False):
            seen["send"] = send_only
    quant.load_base(Drv2(), "x", "cpu", "int8", 4, send_only=True)
    assert seen["send"] is True


def test_preference_and_flag():
    from fizgig.families import launch
    assert launch.RECLAIM_PREF_DEFAULTS["send_only_block_swap"] == "1"
    assert launch.send_only_flags({}) == [] and launch.send_only_flags(None) == []
    assert launch.send_only_flags({"send_only_block_swap": "0"}) == ["--no-send_only_swap"]
    assert launch.RECLAIM_PREF_DEFAULTS["send_only_force"] == "0"
    assert launch.send_only_flags({"send_only_force": "1"}) == ["--send_only_force"]          # even when it won't help
    assert launch.send_only_flags({"send_only_block_swap": "0", "send_only_force": "1"}) == ["--no-send_only_swap"]
    assert launch.clean_reclaim_prefs({"send_only_force": True}) == {"send_only_force": "1"}
    assert launch.clean_reclaim_prefs({"send_only_block_swap": False}) == {"send_only_block_swap": "0"}
    assert launch.reclaim_flags({"send_only_block_swap": "0"}) == []           # the reclaim flags are their own
    js = open(os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "web", "static", "app.js"), encoding="utf-8").read()
    assert "send_only_block_swap" in js and "Faster block swap (send-only)" in js    # Preferences > Training memory
    from fizgig.families.train import setup_parser
    req = ["--family", "krea2", "--dit", "x", "--output_dir", "o", "--output_name", "n"]
    assert setup_parser().parse_known_args(req)[0].send_only_swap is True
    assert setup_parser().parse_known_args(req + ["--no-send_only_swap"])[0].send_only_swap is False
    assert setup_parser().parse_known_args(req)[0].send_only_force is False
    assert setup_parser().parse_known_args(req + ["--send_only_force"])[0].send_only_force is True
    assert "send_only_force" in js and "Override automatic eligibility checks" in js


def test_the_parity_check_catches_a_stale_ring(monkeypatch):
    """Control: with the host -> device copy skipped (the ring keeps whatever block was there before), the same
    comparison fails - so the bit-identical results above mean the right weights were in place at every use."""
    ref = _train(_krea("none"), _krea_fwd, Krea2Driver())
    m = _krea("send")
    monkeypatch.setattr(offloading._SyncCopier, "submit", lambda self, key, dst, src, gate_event=None: None)
    with pytest.raises(AssertionError):
        _same(_train(m, _krea_fwd, Krea2Driver()), ref)


def test_why_it_needs_checkpointing():
    """Without gradient checkpointing a streamed block's weights would be saved for the backward from a ring slot the
    next block then overwrites: autograd refuses it (the plan never asks for send-only there - test_plan)."""
    m = _krea("send")
    m.disable_gradient_checkpointing()
    with pytest.raises(RuntimeError, match="inplace"):
        _krea_fwd(m, 0).backward()


def test_reclaim_vram_moves_the_ring():
    """Reclaim VRAM (training/vram_reclaim.py) between steps: the ring's flat buffers are moved out and back and its
    Parameters re-pointed (driven here with the CPU as "the device"); training carries on bit-identically."""
    from fizgig.training import vram_reclaim
    ref = _train(_krea("none"), _krea_fwd, Krea2Driver())
    m = _krea("send")
    flats = list(m.offloader.ring_flat)

    def between(step):
        if step == 1:
            vram_reclaim.reclaim(modules=[m], device="cpu", probe_windows=False)
            assert all(a is not b for a, b in zip(flats, m.offloader.ring_flat))
    _same(_train(m, _krea_fwd, Krea2Driver(), between), ref)


def test_checkpoint_recompute_waits_again():
    """A non-reentrant checkpoint must re-enter the residency wait, not just its forward."""
    from torch.utils.checkpoint import checkpoint
    events = []
    off = types.SimpleNamespace(wait_for_block=lambda i: events.append(("wait", i)))

    def block(x):
        events.append(("block", 3))
        return x.sin().square()

    x = torch.randn(8, requires_grad=True)
    checkpoint(offloading.run_checkpointed_block, block, 3, off, x, use_reentrant=False).sum().backward()
    assert events == [("wait", 3), ("block", 3), ("wait", 3), ("block", 3)]


def test_sparse_backward_waits_for_previous_stream_rank():
    """The previous streaming block can be separated by a resident block."""
    off = object.__new__(offloading.LoRAStreamOffloader)
    off.is_stream = [True, False, True, False, True, False, True]
    off.stream_idx = [0, 2, 4, 6]
    off.rank = {b: j for j, b in enumerate(off.stream_idx)}
    off.B = 2
    off.free_event = [None, None]
    off._record = lambda: None
    off._wait_ctx = "fwd"
    calls = []
    off._load = lambda rank, slot, ctx: calls.append(("load", rank, slot, ctx))
    off.wait_for_block = lambda i: calls.append(("wait", i, off._wait_ctx))
    off._create_backward_hook(6)(None, None, None)
    assert calls == [("load", 1, 1, "bwd"), ("wait", 4, "bwd")]
    assert off._wait_ctx == "fwd"


def _experimental_ring(monkeypatch, slots, pinned=None):
    """Test-only override, preserving the production preference and VRAM planner."""
    from dataclasses import replace
    original = offloading.create_offloader

    def factory(block_type, blocks, num_blocks, blocks_to_swap, config):
        if config.h2d_only:
            settings = {"ring_size": slots}
            if pinned is not None:
                settings["use_pinned_memory"] = pinned
            config = replace(config, **settings)
        return original(block_type, blocks, num_blocks, blocks_to_swap, config)

    monkeypatch.setattr(offloading, "create_offloader", factory)


@pytest.mark.parametrize("family", ["krea", "moss"])
@pytest.mark.parametrize("slots", [2, 3, 4])
def test_experimental_ring_sizes_cpu(monkeypatch, family, slots):
    _experimental_ring(monkeypatch, slots)
    build, fwd, drv = (_krea, _krea_fwd, Krea2Driver()) if family == "krea" else (
        _moss, _moss_fwd, MOSSImageDriver())
    ref = _train(build("none", swap=2), fwd, drv)
    model = build("send", swap=2)
    off = model.offloader
    assert off.B == slots and off.S == 2 + slots
    assert off.num_blocks - off.S + off.B == off.num_blocks - 2
    _same(_train(model, fwd, drv, _val(drv, model, fwd)), ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real asynchronous CUDA copies")
@pytest.mark.parametrize("family,swap,slots,pinned", [
    ("krea", 2, 2, False), ("krea", 6, 2, False),
    ("moss", 2, 2, False), ("moss", 4, 2, False),
    ("krea", 2, 3, False), ("krea", 2, 4, False),
    ("moss", 2, 3, False), ("moss", 2, 4, False),
    ("krea", 2, 2, True), ("krea", 2, 4, True),
    ("moss", 2, 2, True), ("moss", 2, 4, True),
])
@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_cuda_stream_sync_parity(monkeypatch, family, swap, slots, pinned, kind):
    """Run manually on a GPU; CPU CI cannot reproduce DMA timing.
    
    Compare no swap, classic swap and send-only, including sparse and dense
    layouts, multiple optimizer steps and validation transitions. Add a short
    copy-stream delay to stress compute/copy ordering without device-wide syncs.
    """
    _experimental_ring(monkeypatch, slots, pinned)
    device = torch.device("cuda")
    build, fwd, drv = (_krea, _krea_fwd, Krea2Driver()) if family == "krea" else (
        _moss, _moss_fwd, MOSSImageDriver())
    baseline = build("none", kind=kind, swap=swap, device=device)
    expected = _train(baseline, fwd, drv)
    del baseline
    for mode in ("classic", "send", "send"):
        model = build(mode, kind=kind, swap=swap, device=device)
        if mode == "send":
            assert isinstance(model.offloader, offloading.LoRAStreamOffloader)
            assert model.offloader.B == slots
            assert model.offloader.num_blocks - model.offloader.S + slots == model.offloader.num_blocks - swap
            copier = model.offloader.copier
            original_submit = copier.submit

            def delayed_submit(*args, **kwargs):
                if hasattr(torch.cuda, "_sleep"):
                    with torch.cuda.stream(copier.copy_stream):
                        torch.cuda._sleep(100000)
                return original_submit(*args, **kwargs)

            copier.submit = delayed_submit
        actual = _train(model, fwd, drv, _val(drv, model, fwd))
        torch.cuda.synchronize(device)
        for observed, reference in zip(actual[0], expected[0]):
            torch.testing.assert_close(observed, reference, rtol=1e-4, atol=1e-6)
        for observed, reference in zip(actual[1], expected[1]):
            assert observed.keys() == reference.keys()
            for name in reference:
                torch.testing.assert_close(observed[name], reference[name], rtol=1e-3, atol=1e-6, msg=name)
        assert actual[2].keys() == expected[2].keys()
        for name in expected[2]:
            torch.testing.assert_close(actual[2][name], expected[2][name], rtol=1e-3, atol=1e-5, msg=name)
        model.offloader.remove_hooks()
        del model


def test_experimental_ring_override_respects_budget(monkeypatch):
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", "4")
    roomy = _krea("send", swap=2)
    tight = _krea("send", swap=6)
    assert roomy.offloader.B == 4 and roomy.offloader.S == 6
    assert tight.offloader.B == 2 and tight.offloader.S == 8
    assert roomy.offloader.num_blocks - roomy.offloader.S + roomy.offloader.B == 6
    assert tight.offloader.num_blocks - tight.offloader.S + tight.offloader.B == 2
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", "invalid")
    assert _krea("send", swap=2).offloader.B == 2


def test_swap_preference_changes_in_same_process():
    from fizgig.families import launch
    from fizgig.families.train import setup_parser
    prefs = dict(launch.RECLAIM_PREF_DEFAULTS)
    parser = setup_parser()
    req = ["--family", "krea2", "--dit", "x", "--output_dir", "o", "--output_name", "n"]
    for enabled in (False, True, False, True):
        prefs.update(launch.clean_reclaim_prefs({"send_only_block_swap": enabled, "send_only_force": True}))
        args, _ = parser.parse_known_args(req + launch.send_only_flags(prefs))
        assert args.send_only_swap is enabled
        assert args.send_only_force is enabled


# ---- Host pinning budget and allocation fallback (no CUDA required) -------------
_GIB = 2**30


@pytest.mark.parametrize("direct,available,expected", [
    (True, 40, (True, 0, 20)),
    (True, 20, (False, 4, 4)),
    (False, 20, (False, 4, 4)),
    (False, 12, (False, 1, 1)),
    (True, 10, (False, 0, 0)),
])
def test_stream_host_budget(direct, available, expected):
    # 64 GiB host => reserve 9.6 GiB, plus a one-block transient.
    plan = offloading.plan_stream_host_memory(_GIB, 20, 4, direct,
                                               available * _GIB, 64 * _GIB)
    assert (plan.direct, plan.staging_slots, plan.pinned_bytes // _GIB) == expected
    assert plan.reserve_bytes >= 9 * _GIB


def test_host_budget_unknown_and_invalid():
    plan = offloading.plan_stream_host_memory(_GIB, 20, 4, True, None, None)
    assert not plan.direct and plan.staging_slots == 1
    assert "unavailable" in plan.reason
    with pytest.raises(ValueError):
        offloading.plan_stream_host_memory(0, 20, 4, False, 20 * _GIB, 64 * _GIB)


def _fake_host_preflight(monkeypatch, direct, available=40, fail_direct=False, fail_slots=()):
    """Exercise the actual allocation policy without initializing a CUDA stream."""
    blocks = [nn.Sequential(nn.Linear(8, 8, bias=False)).requires_grad_(False) for _ in range(6)]
    off = offloading.LoRAStreamOffloader("test", blocks, 6, 4, False, CPU,
                                         ring_size=3, use_pinned_memory=direct)
    off.cuda_available = True
    off.device = torch.device("cuda")
    original = [b[0].weight for b in blocks]
    allocations = []
    class Pool:
        def shutdown(self, wait=True):
            pass
    class Staged:
        def __init__(self, device, num_staging, debug):
            self.slots = num_staging
            self._pool = Pool()
        def _ensure_staging(self, nbytes):
            allocations.append(("staged", self.slots))
            if self.slots in fail_slots:
                raise RuntimeError("simulated pin failure")
    def pinned(nbytes, device):
        allocations.append(("direct", nbytes))
        if fail_direct:
            raise RuntimeError("simulated direct pin failure")
        return torch.empty(nbytes, dtype=torch.uint8)
    monkeypatch.setattr(offloading, "_stream_host_memory", lambda: (available * _GIB, 64 * _GIB))
    monkeypatch.setattr(offloading, "_StagedCopier", Staged)
    monkeypatch.setattr(offloading, "_allocate_pinned_flat", pinned)
    return off, blocks, original, allocations


def test_direct_preallocation_preserves_weights(monkeypatch):
    off, blocks, original, allocations = _fake_host_preflight(monkeypatch, True)
    flats = off._preallocate_host_buffers()
    assert set(flats) == set(off.stream_idx)
    assert off.host_memory_plan.direct and off.use_pinned_memory
    assert len(allocations) == off.S
    assert off.B == 3
    assert all(b[0].weight is p for b, p in zip(blocks, original))


def test_direct_pin_failure_falls_back_before_placement(monkeypatch):
    off, blocks, original, allocations = _fake_host_preflight(monkeypatch, True, fail_direct=True,
                                                                fail_slots=(3, 2))
    assert off._preallocate_host_buffers() == {}
    assert not off.use_pinned_memory and not off.host_memory_plan.direct
    assert off.host_memory_plan.staging_slots == 1
    assert off.B == 3  # GPU ring unchanged
    assert allocations[-3:] == [("staged", 3), ("staged", 2), ("staged", 1)]
    assert all(b[0].weight is p for b, p in zip(blocks, original))


@pytest.mark.parametrize("available,fail_slots", [(5, ()), (40, (3, 2, 1))])
def test_host_exhaustion_stops_before_placement(monkeypatch, available, fail_slots):
    off, blocks, original, allocations = _fake_host_preflight(monkeypatch, False,
                                                                available=available, fail_slots=fail_slots)
    with pytest.raises(RuntimeError, match="no block weights were moved"):
        off.prepare_block_devices_before_forward(blocks)
    assert not off.cpu_master and off.ring_flat is None
    assert all(b[0].weight is p and p.device.type == "cpu" for b, p in zip(blocks, original))


@pytest.mark.parametrize("family,slots", [("krea", 2), ("krea", 3), ("krea", 4),
                                         ("moss", 2), ("moss", 3), ("moss", 4)])
def test_retire_restores_independent_frozen_weights(monkeypatch, family, slots):
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", str(slots))
    m = _krea("send", swap=2) if family == "krea" else _moss("send", swap=2)
    off = m.offloader
    expected = {i: [p.detach().clone() for p in params] for i, params in off.cpu_master.items()}
    ring_ids = {id(p) for slot in off.ring_param for p in slot}
    off.retire()
    assert off.copier is None and off.ring_flat is None and off.ring_param is None
    assert not off.cpu_master and not off.cpu_flat and not off.remove_handles
    for i, weights in expected.items():
        actual = [mod.weight for mod in off._modules(i)]
        assert all(id(p) not in ring_ids and not p.requires_grad for p in actual)
        assert all(torch.equal(p, w) for p, w in zip(actual, weights))


@pytest.mark.parametrize("slots", [2, 3, 4])
def test_moss_preview_replacement_retires_previous_ring(monkeypatch, slots):
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", str(slots))
    m = _moss("send", swap=2)
    ref = _train(_moss("none"), _moss_fwd, MOSSImageDriver())
    drv = MOSSImageDriver()
    def between(step):
        if step == 1:
            old = m.offloader
            token = drv.park_for_preview(m, CPU)
            assert old.ring_flat is None and old.copier is None
            parked = m.offloader
            drv.unpark_after_preview(m, CPU, token)
            assert parked.ring_flat is None and parked.copier is None
            assert m.offloader.B == slots
    _same(_train(m, _moss_fwd, drv, between), ref)


@pytest.mark.parametrize("family", ["krea", "moss"])
def test_resume_with_changed_ring_and_validation(monkeypatch, tmp_path, family):
    build, fwd, drv = (_krea, _krea_fwd, Krea2Driver()) if family == "krea" else (
        _moss, _moss_fwd, MOSSImageDriver())
    def step(model, opt, n):
        opt.zero_grad(set_to_none=True)
        loss = fwd(model, n)
        loss.backward()
        grads = {k: p.grad.detach().clone() for k, p in _lora_params(model).items()}
        opt.step()
        return loss.detach().clone(), grads

    baseline = build("none")
    opt_ref = torch.optim.AdamW(list(_lora_params(baseline).values()), lr=1e-2)
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", "2")
    first = build("send", swap=2)
    opt = torch.optim.AdamW(list(_lora_params(first).values()), lr=1e-2)
    for n in range(2):
        expected, _ = step(baseline, opt_ref, n)
        actual, _ = step(first, opt, n)
        assert torch.equal(actual, expected)
    # Save only the trainable adapter weights and optimizer state, not transient
    # base-weight ring views, exactly as an adapter resume must do.
    path = tmp_path / "resume.pt"
    torch.save({"adapters": {k: p.detach().clone() for k, p in _lora_params(first).items()},
                "optimizer": opt.state_dict()}, path)
    first.offloader.retire()
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", "4")
    resumed = build("send", swap=2)
    assert resumed.offloader.B == 4
    opt_resumed = torch.optim.AdamW(list(_lora_params(resumed).values()), lr=1e-2)
    state = torch.load(path, weights_only=True)
    with torch.no_grad():
        for k, p in _lora_params(resumed).items():
            p.copy_(state["adapters"][k])
    opt_resumed.load_state_dict(state["optimizer"])
    for n in range(2, 4):
        _val(drv, resumed, fwd)(n)
        expected, ref_grads = step(baseline, opt_ref, n)
        actual, grads = step(resumed, opt_resumed, n)
        assert torch.equal(actual, expected)
        assert all(torch.equal(grads[k], ref_grads[k]) for k in grads)
    assert all(torch.equal(p, _lora_params(baseline)[k]) for k, p in _lora_params(resumed).items())


def test_moss_factory_fallback_does_not_leave_duplicate_hooks():
    a = MOSSImageDiT(**MTINY).requires_grad_(False)
    b = MOSSImageDiT(**MTINY).requires_grad_(False)
    # Force the H2D factory to decline frozen-base streaming.
    a.layers[2].proj.q.weight.requires_grad_(True)
    a.enable_block_swap(2, CPU, True, send_only=True)
    b.enable_block_swap(2, CPU, True, send_only=False)
    assert type(a.offloader) is shared_offloading.ModelOffloader
    assert [len(layer._backward_hooks) for layer in a.layers] == [
        len(layer._backward_hooks) for layer in b.layers]


def test_invalid_replacement_does_not_retire_live_offloader():
    m = _krea("send")
    old = m.offloader
    with pytest.raises(AssertionError):
        m.enable_block_swap(8, offloading.BlockSwapConfig(CPU, True, h2d_only=True))
    assert m.offloader is old and old.ring_flat is not None


@pytest.mark.parametrize("swap", [1,4,6])
def test_krea2_standard_refined_int4_checkpointed_ring(swap):
    """Real Standard autograd, packed frozen projections and H2D ring on CPU."""
    from fizgig.krea2 import refined_int4_runtime as rt
    def build(n):
        torch.manual_seed(0)
        m = SingleStreamDiT(KCFG)
        for p in m.parameters():
            p.data.normal_(0,.05)
        m.requires_grad_(False)
        gen = torch.Generator().manual_seed(87)
        for block in m.blocks:
            for group in (block.attn,block.mlp):
                for mod in group.modules():
                    if type(mod) is not nn.Linear:
                        continue
                    o,i = mod.out_features,mod.in_features
                    codes = torch.randint(0,15,(o,i),dtype=torch.uint8,generator=gen)
                    scales = (torch.rand(o,i//64,generator=gen)*.01).bfloat16()
                    payload = torch.cat(((codes[:,::2] | (codes[:,1::2]<<4)).flatten(),
                                         scales.contiguous().view(torch.uint8).flatten()))
                    rt.install(mod,payload,{"codec":rt.NAME,"shape":[o,i],"group":64},backend="torch")
                rt.wrap_group(group)
        if n:
            Krea2Driver().enable_block_swap(m,n,CPU,True,send_only=True)
            assert isinstance(m.offloader,offloading.LoRAStreamOffloader)
        _wrap(m.blocks,{"wq","wk","wv","wo","gate","up","down"},"lora")
        m.enable_gradient_checkpointing()
        m.train()
        return m
    def forward(m,step):
        with torch.autocast("cpu",dtype=torch.bfloat16):
            return _krea_fwd(m,step)
    ref,stream = build(0),build(swap)
    expected = _train(ref,forward,Krea2Driver(),optimizer_id="muon_me")
    _same(_train(stream,forward,Krea2Driver(),_val(Krea2Driver(),stream,forward),
                 optimizer_id="muon_me"), expected)
    restored = build(swap)
    _same(_train(restored,forward,Krea2Driver(),_val(Krea2Driver(),restored,forward),
                 reclaim=True,optimizer_id="muon_me"), expected)
