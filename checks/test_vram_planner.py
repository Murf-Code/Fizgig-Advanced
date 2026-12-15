"""VRAM planning that knows the rank and optimizer, learns from measured peaks, and leaves a configurable margin
(families/vram_plan.py, quant.plan's extra_gb, Preferences > Training memory > Safety margin)."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fizgig.families import launch, quant, vram_plan
from test_save_stop import _run, data, tiny  # noqa: F401 - the fixtures


def _model(tmp_path):
    p = str(tmp_path / "dit.safetensors")
    save_file({f"blocks.{b}.{n}.weight": torch.zeros(o, i) for b in range(4)
               for n, o, i in (("qkv", 3 * 512, 512), ("proj", 512, 512), ("up", 2048, 512), ("down", 512, 2048))}
              | {"blocks.0.norm.weight": torch.zeros(512)}, p)
    return p


def test_rank_and_optimizer_size_the_lora(tmp_path):
    shapes = vram_plan.linear_shapes(_model(tmp_path))
    assert len(shapes) == 16 and (1536, 512) in shapes                # 2D weights only
    a = vram_plan.adapter_gb(shapes, 16, "adamw8bit")
    assert a < vram_plan.adapter_gb(shapes, 64, "adamw8bit") <= a * 4    # shared codebooks need not scale
    assert vram_plan.adapter_gb(shapes, 16, "adamw") > a > vram_plan.adapter_gb(shapes, 16, "lion8bit")
    assert vram_plan.adapter_gb(shapes, 16, "soap") > vram_plan.adapter_gb(shapes, 16, "adamw") + 0.002  # its matrices
    for opt in ("muon", "lora_tsd", "polora", "prodigy", "cmuon"):
        assert opt in vram_plan.STATE_BYTES
    desc = SimpleNamespace(train_memory_recipe=None)
    gb, why = vram_plan.extra_gb(desc, _model(tmp_path), "lora", 128, "adamw")
    assert gb > 0 and "rank 128 adamw vs" in why
    small = vram_plan.extra_gb(desc, _model(tmp_path), "lora", 8, "adamw8bit")[0]
    assert vram_plan.ADAPTER_FLOOR_GB <= small < 0                    # a smaller LoRA plans less, down to the floor
    assert vram_plan.extra_gb(desc, _model(tmp_path), "lokr", 128, "adamw")[0] == 0


def test_the_plan_swaps_more_for_extra_and_a_bigger_margin():
    desc = SimpleNamespace(train_memory={"bf16": (((0.25, 10.0), (1.0, 10.0)), 0.5)}, precisions=("bf16",),
                           auto_precisions=(), batch_gb=(0.0, 0.0), display_name="t", train_memory_small={})
    drv = SimpleNamespace(max_blocks_to_swap=lambda: 30)
    base = quant.plan(desc, drv, "bf16", -1, free_gb=12.0)[1]
    assert base == 0
    assert quant.plan(desc, drv, "bf16", -1, free_gb=12.0, extra_gb=2.0)[1] == 3       # 12 - 1.5 = 10.5 vs 12
    assert quant.plan(desc, drv, "bf16", -1, free_gb=12.0, extra_gb={"bf16": 2.0})[1] == 3
    assert quant.plan(desc, drv, "bf16", -1, free_gb=12.0, margin_gb=3.0)[1] == 2
    assert quant.predicted_gb(desc, "bf16", 4, 0.5) == 8.0 and quant.predicted_gb(desc, "int8", 0) is None


def test_measured_peaks_correct_the_estimate(tmp_path):
    """Issue #2: the gap stayed ~constant over 4 learning runs. The offset is now measured less today's figures for
    that run's own swap and size, applied in full (plus a little headroom), carried across swap and rank."""
    h = str(tmp_path / "vram_history.json")
    desc = SimpleNamespace(train_memory={"int8": (((0.25, 16.0), (1.0, 19.0)), 0.5), "nf4": (((0.25, 11.0), (1.0, 14.0)), 0.0)},
                           train_memory_small={}, batch_gb=(0.0, 0.0))
    k = vram_plan.key("krea2", "int8", "lora", "muon")

    def run(name, swap, measured, preview=None, key=k, extra=1.0, prec="int8"):
        base = quant.predicted_gb(desc, prec, swap, 1.0, 1)
        vram_plan.record(key, name, base + extra, measured, path=h, info=dict(
            base=base, extra=extra, swap=swap, mp=1.0, batch=1, **({"preview": preview} if preview else {})))

    assert vram_plan.correction(k, path=h, desc=desc, allow_lower=True) == (0.0, "")
    run("run1", 4, 14.3)                                   # predicted 19 - 2 + 1 = 18: measured 3.7 under it
    c, why = vram_plan.correction(k, path=h, desc=desc, allow_lower=True)
    assert abs(c - (-3.7 + vram_plan.LEARN_HEADROOM_GB)) < 1e-9 and "1 of past runs like this one" in why
    # the next plan, even at another swap, predicts measured + headroom for the same run, not 3.7 over
    pred = quant.predicted_gb(desc, "int8", 8, 1.0, 1) + 1.0 + c
    assert abs(pred - (14.3 - 8 * 0.5 + 4 * 0.5 + vram_plan.LEARN_HEADROOM_GB)) < 1e-9
    run("run2", 8, 13.0)                                   # a second run held more than the first: the larger wins
    assert abs(vram_plan.correction(k, path=h, desc=desc, allow_lower=True)[0] - (-3.0 + vram_plan.LEARN_HEADROOM_GB)) < 1e-9
    run("run3", 8, 16.5)                                   # a run over its prediction raises the plan in full
    assert abs(vram_plan.correction(k, path=h, desc=desc, allow_lower=True)[0] - 0.5) < 1e-9
    # retuned figures: the stored base is not reused, today's figures for that run are
    desc2 = SimpleNamespace(**{**vars(desc), "train_memory": {"int8": (((0.25, 15.0), (1.0, 18.0)), 0.5)}})
    assert abs(vram_plan.correction(k, path=h, desc=desc2, allow_lower=True)[0] - 1.5) < 1e-9
    h2 = str(tmp_path / "h2.json")
    h, h_keep = h2, h
    run("a", 0, 12.0)                                      # 7 GB under: bounded by CORRECTION_DOWN_GB
    assert vram_plan.correction(k, path=h, desc=desc, allow_lower=True)[0] == -vram_plan.CORRECTION_DOWN_GB
    # previews on: a run without a measured preview can't lower the plan; with one, the larger peak counts
    assert vram_plan.correction(k, path=h, desc=desc, allow_lower=True, previews=True) == (0.0, "")
    run("a", 0, 12.0, preview=17.0)
    c, why = vram_plan.correction(k, path=h, desc=desc, allow_lower=True, previews=True)
    assert abs(c - (-3.0 + vram_plan.LEARN_HEADROOM_GB)) < 1e-9 and "previews counted" in why
    # Negative offsets must not transfer to other optimizers or precisions.
    other = vram_plan.key("krea2", "int8", "lora", "adamw8bit")
    assert vram_plan.correction(other, path=h, desc=desc, allow_lower=True) == (0.0, "")
    nf4 = vram_plan.key("krea2", "nf4", "lora", "muon")
    c, why = vram_plan.correction(nf4, path=h, desc=desc, allow_lower=True)
    assert (c, why) == (0.0, "")
    # entries from before (no base / extra) are not used: they were weighed against an uncorrected prediction
    h = str(tmp_path / "old.json")
    vram_plan.record(k, "old", 12.0, 8.0, path=h)
    d = vram_plan._read(h)
    d[k]["old"].pop("v")
    import json
    with open(h, "w") as f:
        json.dump(d, f)
    assert vram_plan.correction(k, path=h, desc=desc, allow_lower=True) == (0.0, "")
    for i in range(8):
        vram_plan.record(k, f"r{i}", 1.0, 1.0, path=h)
    assert len(vram_plan._read(h)[k]) == vram_plan.KEEP_RUNS
    assert h_keep


def test_a_run_measured_on_this_card_drops_the_small_card_reserve(tmp_path):
    """The 0.8 GB small-card reserve stands in for what big-card figures miss on a small card; once a run on this
    card (same total VRAM, same GPU name, same family) was measured, its peak holds that, so learned() says so."""
    h = str(tmp_path / "vram_history.json")
    desc = SimpleNamespace(train_memory={"int8": (((0.25, 16.0), (1.0, 19.0)), 0.5)}, train_memory_small={},
                           batch_gb=(0.0, 0.0))
    k = vram_plan.key("krea2", "int8", "lora", "polora")
    assert vram_plan.learned(k, path=h, desc=desc, allow_lower=True, card_gb=12.0, gpu="RTX 4070 Ti") == (0.0, "", False)
    base = quant.predicted_gb(desc, "int8", 20, 1.0, 1)
    vram_plan.record(k, "r", base + 1.8, 7.5, path=h, info=dict(base=base, extra=1.0, swap=20, mp=1.0, batch=1,
                                                               card=12.0, gpu="RTX 4070 Ti"))
    c, why, here = vram_plan.learned(k, path=h, desc=desc, allow_lower=True, card_gb=11.99, gpu="RTX 4070 Ti")
    assert here and abs(c - (7.5 - base - 1.0 + vram_plan.LEARN_HEADROOM_GB)) < 1e-9 and why
    assert not vram_plan.learned(k, path=h, desc=desc, allow_lower=True, card_gb=16.0, gpu="RTX 4070 Ti")[2]       # another card
    assert not vram_plan.learned(k, path=h, desc=desc, allow_lower=True, card_gb=12.0, gpu="RTX 3060")[2]           # another GPU
    assert not vram_plan.learned(vram_plan.key("zimage", "int8", "lora", "polora"), path=h, desc=desc, allow_lower=True,
                                 card_gb=12.0, gpu="RTX 4070 Ti")[2]                              # another family
    assert vram_plan.correction(k, path=h, desc=desc, allow_lower=True)[0] == c                                     # the same offset


def test_nothing_fits_never_picks_an_nf4_that_cannot_fit():
    """Issue #2: 12 GB, rank 64 - Krea 2 and Fibo 2 planned NF4 with no swap and ran out of memory; Qwen and Z-Image at
    16 GB rank 64 dropped to NF4 where INT8 fits with a block or two swapped."""
    desc = SimpleNamespace(train_memory={"int8": (((0.25, 16.2), (1.0, 19.1)), 0.42),
                                         "nf4": (((0.25, 11.4), (1.0, 15.0)), 0.0)},
                           precisions=("int8", "nf4"), auto_precisions=("int8", "nf4"), batch_gb=(0.0, 0.0),
                           display_name="t", train_memory_small={})
    drv = SimpleNamespace(max_blocks_to_swap=lambda: 26)
    # 10.7 GB free, 4 GB over the figures: NF4 needs 19, INT8 with all 26 swapped 12.18 - neither fits, INT8 is nearer
    p, n, why = quant.plan(desc, drv, "auto", -1, free_gb=10.7, extra_gb=4.0)
    assert (p, n) == ("int8", 26) and "most blocks swapped" in why
    # an NF4 that needs less than the most-swapped INT8 still goes first
    tiny = SimpleNamespace(max_blocks_to_swap=lambda: 2)
    assert quant.plan(desc, tiny, "auto", -1, free_gb=10.7, extra_gb=4.0)[:2] == ("nf4", 0)
    # INT8 with a few blocks swapped beats NF4 (19.1 + 0.3 vs 18.0 budget: 4 blocks of 26)
    p, n, why = quant.plan(desc, drv, "auto", -1, free_gb=19.5, extra_gb=0.3)
    assert (p, n) == ("int8", 4) and "not nf4" in why
    # many blocks: NF4 that fits comfortably still wins (#216: heavy swap is far slower)
    assert quant.plan(desc, drv, "auto", -1, free_gb=17.0)[:2] == ("nf4", 0)


def test_the_margin_is_a_preference_passed_to_the_trainer(tiny, tmp_path):
    assert launch.RECLAIM_PREF_DEFAULTS["vram_margin_gb"] == "0.3"
    assert launch.vram_margin_flags({}) == [] and launch.vram_margin_flags({"vram_margin_gb": "0.3"}) == []
    assert launch.vram_margin_flags({"vram_margin_gb": "1.5"}) == ["--vram_margin_gb", "1.5"]
    assert vram_plan.margin(None) == vram_plan.margin("") == vram_plan.margin("nan") == 0.3
    assert launch.vram_margin_flags({"vram_margin_gb": "3"}) == ["--vram_margin_gb", "3"]
    assert launch.clean_reclaim_prefs({"vram_margin_gb": ""})["vram_margin_gb"] == "0.3"
    assert launch.clean_reclaim_prefs({"vram_margin_gb": "0"})["vram_margin_gb"] == "0"
    for bad in ("lots", "-1", "20"):
        try:
            launch.clean_reclaim_prefs({"vram_margin_gb": bad})
            raise AssertionError(bad)
        except ValueError:
            pass
    T, cfg = tiny                                                        # the trainer takes it (a real tiny run)
    assert _run(T, cfg, tmp_path / "m", vram_margin_gb=2.5, max_train_epochs=1, save_state=False) == "done"


def test_chris_4070ti_krea2_config_swaps_at_least_20(tmp_path):
    """Chris's 12 GB 4070 Ti, Nov 2026: Krea 2 at 0.25 MP, int8, rank 8 PoLoRA, EMA, a context LoRA. Auto swapped 17
    and spilled (22 s a step uncompiled, 66 s compiled); 20 ran clean at 3.9 s. The plan now counts the EMA, the
    optimizer's step and compile, the context LoRA (its real rank and layers, from the file) and a small card's
    reserve."""
    import json
    import struct
    from fizgig.families.krea2 import KREA2

    def header(path, shapes):               # a header-only .safetensors: the planner reads shapes, never data
        head, off = {}, 0
        for k, (o, i) in enumerate(shapes):
            head[f"m.{k}.weight"] = {"dtype": "BF16", "shape": [o, i], "data_offsets": [off, off + o * i * 2]}
            off += o * i * 2
        b = json.dumps(head).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(b)) + b)
        return path
    blk = [(6144, 6144), (1536, 6144), (1536, 6144), (6144, 6144), (6144, 6144), (16384, 6144), (16384, 6144),
           (6144, 16384)]
    fus = [(2560, 2560)] * 5 + [(6912, 2560), (6912, 2560), (2560, 6912)]
    io = [(6144, 64), (6144, 256), (6144, 6144), (6144, 2560), (6144, 6144), (36864, 6144), (64, 6144), (6144, 2560)]
    shapes = blk * 28 + fus * 4 + io                                   # Krea 2's 264 LoRA Linears (29.4 M at rank 8)
    dit = header(str(tmp_path / "krea2.safetensors"), shapes)
    def lora_header(path, modules):         # proper lora_down / lora_up names, rank and layers from the header
        head, off = {}, 0
        for stem, o, i, r in modules:
            for key, shape in ((f"{stem}.lora_down.weight", (r, i)), (f"{stem}.lora_up.weight", (o, r)),
                               (f"{stem}.alpha", (1,))):
                n = 1
                for d in shape:
                    n *= d
                head[key] = {"dtype": "F32", "shape": list(shape), "data_offsets": [off, off + n * 4]}
                off += n * 4
        b = json.dumps(head).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(b)) + b)
        return path
    mods, n = [], 0
    for bi, group in enumerate([blk] * 28 + [fus] * 4 + [io]):
        for j, (o, i) in enumerate(group):
            tag = "blocks" if bi < 28 else ("txt" if bi < 32 else "io")
            idx = bi if bi < 28 else (bi - 28 if bi < 32 else j)
            mods.append((f"lora_unet_{tag}_{idx}_m{j}", o, i, 16))
            n += 1
    assert n == 264
    ctx = lora_header(str(tmp_path / "Furry_Parts.safetensors"), mods)
    drv = SimpleNamespace(max_blocks_to_swap=lambda: 26)
    picks = {}
    for args in ("magnitude_scale=3", "magnitude_scale=3 compile=False"):
        gb, why = vram_plan.extra_gb(KREA2, dit, "lora", 8, "polora", optimizer_args=args, ema=True,
                                     frozen_files=(ctx, None), card_gb=12.0, megapixels=0.25, pictures=1)
        assert "EMA" in why and "Furry_Parts.safetensors (rank 16, 264 layers)" in why
        assert "12 GB card reserve" in why
        assert ("polora compile" in why) == ("compile=False" not in args)
        picks[args] = quant.plan(KREA2, drv, "auto", -1, free_gb=10.8, megapixels=0.25, extra_gb=gb)[:2]
    assert picks["magnitude_scale=3"][0] == picks["magnitude_scale=3 compile=False"][0] == "int8"
    assert picks["magnitude_scale=3"][1] >= picks["magnitude_scale=3 compile=False"][1]
    assert quant.plan(KREA2, drv, "auto", -1, free_gb=10.8, megapixels=0.25)[1] == 17      # before: too few
    # any optimizer, by its own state and step: AdamW's fp32 moments and Prodigy plan more than AdamW8bit
    g = {o: vram_plan.extra_gb(KREA2, dit, "lora", 16, o)[0] for o in ("adamw8bit", "adamw", "prodigy", "muon")}
    assert g["adamw8bit"] == 0 and g["prodigy"] > g["adamw"] > 0 and g["muon"] > 0
    # the user's own Blocks Swap is what the reason says
    precision, swap, why = quant.plan(KREA2, drv, "auto", 20, free_gb=10.8, megapixels=0.25)
    assert (precision, swap) == ("int8", 20)
    assert why == "int8 with your Blocks Swap 20 fits 10.8 GB free"


def test_frozen_lora_cost_comes_from_the_file(tmp_path, caplog):
    """The context LoRA term is the file's real tensors in bf16, its rank and layer count, plus a little for
    applying it; a missing or unreadable file falls back (or is skipped) and is logged."""
    import json
    import logging
    import struct

    def write_lora(path, modules, keyfn=None):
        keyfn = keyfn or (lambda stem, ab: f"{stem}.{ab}.weight")
        head, off = {}, 0
        for stem, i, o, r in modules:
            for ab, shape in (("lora_down", (r, i)), ("lora_up", (o, r))):
                n = 1
                for d in shape:
                    n *= d
                # stored as fp32 in the header: the plan still counts bf16 (how Fizgig loads a frozen file)
                head[keyfn(stem, ab)] = {"dtype": "F32", "shape": list(shape), "data_offsets": [off, off + n * 4]}
                off += n * 4
            head[f"{stem}.alpha"] = {"dtype": "F32", "shape": [1], "data_offsets": [off, off + 4]}
            off += 4
        b = json.dumps(head).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(b)) + b)
        return path

    p = write_lora(str(tmp_path / "parts.safetensors"),
                   [(f"lora_unet_blocks_{b}_attn_wq", 64, 128, 8) for b in range(3)]
                   + [(f"lora_unet_blocks_{b}_attn_wo", 128, 64, 8) for b in range(3)])
    info = vram_plan.inspect_frozen_lora(p)
    assert info["rank"] == 8 and info["layers"] == 6 and info["ok"] and not info["fallback"]
    assert abs(info["weights_gb"] - 6 * 8 * (64 + 128) * 2 / 1024 ** 3) < 1e-15
    label, gb = vram_plan.frozen_file_term(p, megapixels=0.25, pictures=1, bucket_step=16)
    assert label == "parts.safetensors (rank 8, 6 layers)"
    assert gb >= info["weights_gb"]
    act = gb - info["weights_gb"]
    assert 0 <= act < 0.01                               # a little (the busiest block's rank-r activations)
    _, gb2 = vram_plan.frozen_file_term(p, megapixels=1.0, pictures=4, bucket_step=16)
    assert gb2 > gb and (gb2 - info["weights_gb"]) < 0.05

    p2 = write_lora(str(tmp_path / "peft.safetensors"),
                    [("diffusion_model.layers.0.q", 32, 32, 4), ("diffusion_model.layers.1.q", 32, 32, 16)],
                    keyfn=lambda stem, ab: f"{stem}.{'lora_A' if ab == 'lora_down' else 'lora_B'}.weight")
    info2 = vram_plan.inspect_frozen_lora(p2)
    assert info2["rank"] == (4, 16) and info2["layers"] == 2
    assert "rank 4-16, 2 layers" in vram_plan.frozen_file_term(p2)[0]

    desc = SimpleNamespace(train_memory_recipe=None, train_memory_small={})
    _, why = vram_plan.extra_gb(desc, None, "lora", 8, "adamw8bit", frozen_files=(p, p2), megapixels=0.25)
    assert "parts.safetensors (rank 8, 6 layers)" in why
    assert "peft.safetensors (rank 4-16, 2 layers)" in why

    with caplog.at_level(logging.WARNING, logger="fizgig.families.vram_plan"):
        assert vram_plan.frozen_file_term(str(tmp_path / "nope.safetensors")) == ("", 0.0)
    assert "missing" in caplog.text

    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"\x00" * (2 * 1024 * 1024))
    with caplog.at_level(logging.WARNING, logger="fizgig.families.vram_plan"):
        label, w = vram_plan.frozen_file_term(str(junk))
    assert label == "junk.safetensors (from file size)"
    assert abs(w - 2 * 1024 * 1024 / 1024 ** 3) < 1e-12
    assert "couldn't read" in caplog.text


def test_slow_steps_warn_once_and_the_warmup_line_tells_the_truth():
    from fizgig.training.slow_step import SlowStepWatch, warmup_line
    w = SlowStepWatch(17, 26)
    w.set_pass(64.1, 60)                                               # his baseline: 15 images x 4 levels
    assert all(w.observe(3.9) is None for _ in range(20))              # swap 20: fine
    w = SlowStepWatch(17, 26)
    w.set_pass(64.1, 60)
    msgs = [w.observe(66.0) for _ in range(20)]
    said = [m for m in msgs if m]
    assert len(said) == 1
    assert "66.0 s/step" in said[0]
    assert "Possible spill into system RAM" in said[0]  # suspicion, not a paging diagnosis
    assert "If VRAM stays tight" in said[0] and "consider Blocks Swap 20" in said[0]
    assert warmup_line(66.02, 66.0) == "[warm-up] Not faster yet: 66.02 s/step now, 66.0 s at the start."
    assert warmup_line(4.0, 9.0).startswith("[warm-up] Still speeding up: 4.00 s/step now")


def test_me_optimizer_resident_and_chunk_workspace():
    from fizgig.training.optimizers import create_optimizer
    shapes = [(1536, 6144)] * 20
    r = 32
    n = r * (1536 + 6144)
    for opt in ("muon", "muon_me"):
        assert vram_plan.adapter_gb(shapes, r, opt) * 1024**3 == 20 * 12 * n
    for opt in ("polora", "polaris_me"):
        a, b = torch.nn.Parameter(torch.zeros(r, 6144)), torch.nn.Parameter(torch.zeros(1536, r))
        optimizer, _ = create_optimizer(opt, [(a,b)], .02, "compile=False")
        state = sum(t.numel()*t.element_size() for t in optimizer.pair_state[0].values())
        assert state == 1014272
        assert vram_plan.adapter_gb(shapes, r, opt)*1024**3 == 20*(8*n + state)
    for opt in ("muon_me", "polaris_me"):
        def peak(mib):
            return vram_plan.step_gb(shapes, r, opt, optimizer_args=f"chunk_memory_mib={mib}")
        assert peak(0) >= peak(128) >= peak(16) >= peak(1) > 0
        assert peak(0) > peak(1)
        assert peak(.0001) == vram_plan.step_gb(shapes[:1], r, opt, optimizer_args="chunk_memory_mib=.0001")


def test_soap_refresh_and_history_safety(tmp_path):
    shapes = [(3072, 1536)]
    def scratch(cap):
        return vram_plan.step_gb(shapes, 32, "puresoap", optimizer_args=f"max_precond_dim={cap}")
    assert scratch(3072) >= 144/1024
    assert scratch(1536) >= 36/1024
    assert scratch(3072) > scratch(1536) > scratch(512)
    assert vram_plan.adapter_gb(shapes, 32, "soap", optimizer_args="max_precond_dim=512") == vram_plan.adapter_gb(shapes, 32, "puresoap")
    h = str(tmp_path / "history.json")
    k = vram_plan.key("krea2", "int8", "lora", "puresoap")
    vram_plan.record(k, "low", 12, 8.3, path=h, info={"base": 12, "extra": 0})
    assert vram_plan.learned(k, path=h) == (0.0, "", False)
    assert vram_plan.learned(vram_plan.key("krea2", "int8", "lora", "muon_me"), path=h) == (0.0, "", False)
    vram_plan.record(k, "high", 12, 13, path=h, info={"base": 12, "extra": 0})
    assert vram_plan.learned(k, path=h)[0] == 1


def test_shared_planner_cap_changes_and_breakdown(monkeypatch):
    from types import SimpleNamespace
    from fizgig.families import vram_plan
    shapes = [(3072, 1536)] * 12
    monkeypatch.setattr(vram_plan, "linear_shapes", lambda path: shapes)
    desc = SimpleNamespace(key="test", train_memory={"int8": (((.25, 8.0), (1., 8.0)), .5)},
                           train_memory_small={}, precisions=("int8",), auto_precisions=(),
                           batch_gb=(0.0, 0.0), display_name="test")
    driver = SimpleNamespace(max_blocks_to_swap=lambda: 26, precision_problem=lambda p,path: None)
    run = dict(dit_path="mock", network_dim=32, network_type="lora", optimizer_type="puresoap", ema_decay=.98)
    def plan(cap, swap=-1):
        return vram_plan.shared_plan(desc, driver, "int8", swap,
                                     run={**run, "optimizer_args": f"max_precond_dim={cap}"},
                                     megapixels=.25, free_gb=10.0, card_gb=12.0, margin_gb=1.5,
                                     use_history=False)
    low, high = plan(512), plan(3072)
    assert high["extra_gb"] > low["extra_gb"]
    assert high["swap"] >= low["swap"]
    assert plan(3072, 3)["swap"] == 3
    for result in (low, high):
        assert abs(sum(value for _, value in result["breakdown"]) - result["total_gb"]) < 1e-8
        assert not result["fits"]  # synthetic driver has no verified target map
        assert result["optimizer_components"]["exact_targets"] is False
    assert high["optimizer_components"]["state_gib"] > low["optimizer_components"]["state_gib"]


def test_shared_plan_without_adapter_keeps_family_baseline(monkeypatch):
    from types import SimpleNamespace
    from fizgig.families import vram_plan
    monkeypatch.setattr(vram_plan, "linear_shapes", lambda path: [(3072, 3072)])
    desc = SimpleNamespace(key="test", train_memory={"int8": (((.25, 8.0), (1., 8.0)), .5)},
                           train_memory_small={}, precisions=("int8",), auto_precisions=(),
                           batch_gb=(0.0, 0.0), display_name="test")
    driver = SimpleNamespace(max_blocks_to_swap=lambda: 26, precision_problem=lambda p,path: None)
    result = vram_plan.shared_plan(desc, driver, "int8", 0,
        run=dict(dit_path="mock", network_dim=64, optimizer_type="puresoap", optimizer_args="max_precond_dim=3072"),
        megapixels=.25, free_gb=12, card_gb=12, margin_gb=1.5, use_history=False, include_adapter=False)
    assert result["extra_gb"] == 0 and result["peak_gb"] == 8.0


def test_factored_quantized_state_inventory():
    from fizgig.families import vram_plan as p
    # One small and one large factor: FP32 below threshold; shared codebooks above it.
    factors = [(16,64), (16,512)]
    for opt, m in (("adamw8bit",2),("pagedadamw8bit",2),("ademamix8bit",3),("lion8bit",1)):
        expected = 4*m*1024 + m*(8192 + 4*32) + (1024 if m==1 else 2048)
        assert p._state_inventory(factors,opt,{}) == expected
    assert p._state_inventory(factors,"adafactor",{}) == 4*(16+64+1+16+512+1)
    assert p._state_inventory(factors,"adafactor",{"beta1":.9}) == 4*(16+64+1+16+512+1+1024+8192)
    assert p._state_inventory(factors,"prodigy",{"slice_p":4}) < p._state_inventory(factors,"prodigy",{})
    assert p._state_inventory(factors,"automagic3",{"polarity_history":16}) > p._state_inventory(factors,"automagic3",{})
    assert p.step_gb([(6144,6144)],32,"lora_tsd") >= 4*6144**2/1024**3


def test_recipe_key_isolated_by_cap_rank_targets_and_args():
    from fizgig.families import vram_plan as p
    run = dict(network_type="lora",optimizer_type="puresoap",optimizer_args="max_precond_dim=512",network_dim=32)
    inv = [("a", (3072,1536))]
    def key(r=run, targets=inv):
        return p.recipe_key("krea2","int8",r,targets,megapixels=.25,pictures=1)
    assert key() != key({**run,"optimizer_args":"max_precond_dim=3072"})
    assert key() != key({**run,"network_dim":64})
    assert key() != key(targets=[("b",(3072,1536))])


def test_exact_target_census(tmp_path):
    from types import SimpleNamespace as NS
    from fizgig.families import vram_plan as p
    path = str(tmp_path/"weights.safetensors")
    save_file({"dit.a.weight":torch.zeros(32,64),"dit.b.weight":torch.zeros(64,32),
               "dit.unrelated.weight":torch.zeros(128,128)},path)
    drv=NS(block_map=lambda _: [NS(blocks=[NS(id="0"),NS(id="1")])],
           lora_target_names=lambda _: ["a","b"],block_of=lambda name: {"a":"0","b":"1"}[name])
    assert p.target_inventory(drv,path) == [("a",(32,64)),("b",(64,32))]
    assert p.target_inventory(drv,path,blocks=["1"]) == [("b",(64,32))]
    drv.lora_target_names=lambda _: ["a","missing"]
    assert p.target_inventory(drv,path) is None


def test_compact_cache_uses_full_factor_rank():
    from fizgig.families import vram_plan as p
    args = "research_r13=compact budget=snr_inv"
    shapes = [(16,16)]*2
    r = 64
    assert p.step_gb(shapes,r,"lora_tsd",optimizer_args=args)*1024**3 >= 2*(24*r*r+16*r)
    assert p.adapter_gb(shapes,r,"lora_tsd",optimizer_args=args)*1024**3 == 12*2*r*32+16


def test_auto_precision_respects_pinned_swap_when_comparing_candidates():
    desc = SimpleNamespace(train_memory={"bf16": (((0.25, 20.0), (1.0, 20.0)), 0.5), "int8": (((0.25, 16.0), (1.0, 16.0)), 0.5),
                                         "nf4": (((0.25, 12.0), (1.0, 12.0)), 0.0)},
                           precisions=("bf16", "int8", "nf4"), auto_precisions=(),
                           batch_gb=(0.0, 0.0), display_name="test", train_memory_small={})
    drv = SimpleNamespace(max_blocks_to_swap=lambda: 26)
    # BF16 would fit only if more blocks were swapped; INT8 fits at exactly eight.
    p, n, reason = quant.plan(desc, drv, "auto", 8, free_gb=14.0)
    assert (p, n) == ("int8", 8) and "fits" in reason
    # With zero explicitly selected, NF4 is eligible; with nonzero it is not.
    assert quant.plan(desc, drv, "auto", 0, free_gb=14.0)[:2] == ("nf4", 0)
    p, n, reason = quant.plan(desc, drv, "auto", 2, free_gb=14.0)
    assert (p, n) == ("int8", 2) and "nothing fits" in reason


def test_auto_pinned_swap_filters_incompatible_precision():
    import pytest
    desc = SimpleNamespace(train_memory={"bf16": (((0.25, 20.0), (1.0, 20.0)), 0.5), "int8": (((0.25, 16.0), (1.0, 16.0)), 0.5)},
                           precisions=("bf16", "int8"), auto_precisions=(),
                           batch_gb=(0.0, 0.0), display_name="test", train_memory_small={})
    drv = SimpleNamespace(max_blocks_to_swap=lambda: 26,
                          precision_problem=lambda p, path: "unsupported" if p == "bf16" else "")
    assert quant.plan(desc, drv, "auto", 8, free_gb=30.0, dit_path="model")[:2] == ("int8", 8)
    drv.precision_problem = lambda p, path: "unsupported"
    with pytest.raises(ValueError, match="No compatible base precision"):
        quant.plan(desc, drv, "auto", 8, free_gb=30.0, dit_path="model")
    with pytest.raises(ValueError, match="No compatible base precision"):
        quant.plan(desc, drv, "auto", -1, free_gb=30.0, dit_path="model")
    with pytest.raises(ValueError, match="supported maximum"):
        quant.plan(desc, drv, "auto", 27, free_gb=30.0)


def test_refined_shared_plan_reports_and_rejects_exact_storage_shortfalls(monkeypatch):
    from fizgig.families import hardware_plan, vram_plan
    from fizgig.families.registry import get
    from fizgig.krea2.refined_int4_archive import PAYLOAD_BYTES
    import pytest

    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    monkeypatch.setattr(vram_plan, "target_inventory", lambda *a, **kw: inventory)
    desc = get("krea2")
    from fizgig.krea2 import refined_int4_archive
    monkeypatch.setattr(refined_int4_archive, "available_archive", lambda path: True)
    run = dict(dit_path="mock", network_type="lora", network_dim=32, refined_archive="fixture",
               optimizer_type="muon_me", ema_decay=.98, global_replay=True)
    for gpu, host, status in ((.1, 32, "gpu"), (12, 4, "host"),
                              (12, 32, "unknown"), (12, 64, "unknown")):
        monkeypatch.setattr(hardware_plan, "host_memory_snapshot",
                            lambda: {"host_available_gib": host, "host_total_gib": host})
        result = vram_plan.shared_plan(desc, object(), "refined_int4", 26,
            run=run, megapixels=1., free_gb=gpu, card_gb=12.,
            margin_gb=1., use_history=False, include_adapter=False)
        assert result["precision"] == "refined_int4" and result["swap"] == 26
        assert result["storage_components"]["main_weights_gib"] * 2**30 == PAYLOAD_BYTES
        assert result["host_fit"] is (False if status == "host" else None)
        assert result["gpu_storage_fit"] is (False if status == "gpu" else None)
        assert not result["fits"] and result["host_peak_gib"] is None
        if status == "unknown":
            assert hardware_plan.enforce_launch_assessment(result, qualification=True) == "unknown"
        else:
            with pytest.raises(RuntimeError, match="Memory preflight"):
                hardware_plan.enforce_launch_assessment(result, qualification=True)


def test_shared_auto_joint_budget_prefers_packed_only_when_native_cannot_fit(tmp_path, monkeypatch):
    import pytest
    from fizgig.families import hardware_plan, vram_plan
    from fizgig.families.registry import get
    from fizgig.krea2 import refined_int4_archive as archive

    raw = tmp_path/"raw"
    raw.write_bytes(b"raw")
    packed = tmp_path/"packed"
    packed.write_bytes(b"pack")
    monkeypatch.setattr(archive, "ARCHIVE_BYTES", 4)
    monkeypatch.setattr(archive, "auto_device_supported", lambda: True)
    original_getsize = vram_plan.os.path.getsize
    monkeypatch.setattr(vram_plan.os.path, "getsize",
        lambda p: int(24.48*2**30) if str(p) == str(raw) else original_getsize(p))
    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    monkeypatch.setattr(vram_plan, "target_inventory", lambda *a, **kw: inventory)
    desc = get("krea2")
    run = dict(dit_path=str(raw), network_type="lora", network_dim=32,
               optimizer_type="muon_me", ema_decay=.98, global_replay=True,
               refined_auto=True, refined_archive=str(packed))
    def plan(host, gpu=24., swap=-1, rank=32, mp=1., precision="auto", pictures=1):
        monkeypatch.setattr(hardware_plan, "host_memory_snapshot",
            lambda: {"host_available_gib": host, "host_total_gib": 32. if host <= 32 else 64.})
        return vram_plan.shared_plan(desc, object(), precision, swap, run={**run, "network_dim": rank},
            megapixels=mp, pictures=pictures, free_gb=gpu, card_gb=32., margin_gb=1.5,
            use_history=False, include_adapter=False)
    for precision in ("int8", "refined_int4"):
        # Explicit native and packed replay now share the joint phase planner.
        one = plan(48., gpu=40., swap=26, precision=precision, pictures=1)
        assert one["provisional"] and one["phase_estimate_source"] == "provisional_joint_phases"
        two = plan(48., gpu=40., swap=26, precision=precision, pictures=2)
        four = plan(48., gpu=40., swap=26, precision=precision, pictures=4)
        assert two["provisional"] and four["provisional"]
        assert two["total_gb"] < four["total_gb"]
        # Full RAW load can dominate the whole-run host peak. Train phase
        # must grow, while the maximum over phases must not decrease.
        assert two["host_peak_gib"] <= four["host_peak_gib"]
        assert two["phase_peaks"]["train"]["host_gib"] < four["phase_peaks"]["train"]["host_gib"]
        assert not two["manual_vram_advisory"]
        assert two["storage_components"]["host_replay_modeled_gib"] * 2 == four["storage_components"]["host_replay_modeled_gib"]
        assert not plan(4., gpu=40., precision=precision, pictures=2)["fits"]
    tight = plan(19.)
    assert tight["provisional"] and tight["fits"] and tight["host_fit"]
    assert tight["precision"] == "refined_int4" and tight["swap"] == 0
    roomy = plan(48.)
    assert roomy["precision"] == "int8" and roomy["swap"] == 0 and roomy["fits"]
    fixed = plan(19., swap=22)
    assert fixed["swap"] == 22
    impossible = plan(4.)
    assert impossible["provisional"] and not impossible["fits"]
    with pytest.raises(RuntimeError, match="Memory preflight"):
        hardware_plan.enforce_launch_assessment(impossible)


    # The selection policy covers higher workloads even though the compact
    # Vesper legacy-floor exception does not. Inspect the actual shared planner call.
    original_choose = hardware_plan.choose_replay_estimate
    policy_calls = []
    def capture_policy(candidates, budget, **kwargs):
        policy_calls.append(kwargs)
        return original_choose(candidates, budget, **kwargs)
    monkeypatch.setattr(hardware_plan, "choose_replay_estimate", capture_policy)
    for rank, mp in ((64, 1.), (32, 1.5), (64, 1.5)):
        requested = plan(48., gpu=24., rank=rank, mp=mp)
        assert policy_calls[-1]["pressure_trial"] is True
        assert requested["runtime_allowance_gib"] == hardware_plan.REPLAY_DEVICE_ALLOWANCE_GIB
        assert requested["fits"]
        assert requested["precision"] == "int8"
    # Compare a fixed packed layout so that a different swap decision
    # cannot hide workload growth. Larger cards may select larger ranks.
    baseline = plan(48., gpu=24., swap=26, precision="refined_int4")
    larger = plan(48., gpu=24., swap=26, rank=64, mp=1.5, precision="refined_int4")
    high = plan(48., gpu=24., swap=26, rank=128, mp=2., precision="refined_int4")
    assert baseline["fits"] and larger["fits"] and high["fits"]
    assert baseline["total_gb"] < larger["total_gb"] < high["total_gb"]
    assert baseline["host_peak_gib"] < larger["host_peak_gib"] < high["host_peak_gib"]
    tight = plan(48., gpu=12., swap=26, rank=128, mp=2., precision="refined_int4")
    assert tight["provisional"] and not tight["fits"]
    with pytest.raises(RuntimeError, match="Memory preflight"):
        hardware_plan.enforce_launch_assessment(tight)


def test_optimizer_panel_components_reuse_planner_inventory():
    desc = SimpleNamespace()
    shapes = [(1536, 6144)] * 20
    rank = 32
    def components(opt, args=""):
        return vram_plan.optimizer_components(desc, shapes, rank, opt, optimizer_args=args, exact=True)
    mu, me = components("muon"), components("muon_me")
    assert mu["state_gib"] == me["state_gib"] == mu["weights_gib"]
    assert mu["workspace_gib"] > me["workspace_gib"]
    for opt, args in [("muon_me", ""), ("polaris_me", "compile=False"), ("puresoap", "max_precond_dim=512"), ("adamw8bit", "")]:
        c = components(opt, args)
        assert c["exact_targets"]
        assert abs(c["weights_gib"] + c["gradients_gib"] + c["state_gib"] - c["resident_gib"]) < 1e-12
        assert c["resident_gib"] == vram_plan.adapter_gb(shapes, rank, opt, optimizer_args=args)
        assert c["workspace_gib"] == vram_plan.step_gb(shapes, rank, opt, optimizer_args=args)
    assert components("puresoap", "max_precond_dim=3072")["state_gib"] > components("puresoap", "max_precond_dim=512")["state_gib"]
    assert vram_plan.optimizer_components(desc, [], rank, "muon_me") is None


def test_optimizer_panel_components_rank_and_auto_labels():
    from fizgig.web.batch_plan import preview_display
    desc = SimpleNamespace(auto_batch=lambda mp: 4)
    shapes = [(1536, 6144)] * 20
    low = vram_plan.optimizer_components(desc, shapes, 32, "muon_me", exact=True)
    high = vram_plan.optimizer_components(desc, shapes, 64, "muon_me", exact=True)
    assert high["weights_gib"] == 2 * low["weights_gib"]
    assert high["gradients_gib"] == 2 * low["gradients_gib"]
    assert high["state_gib"] == 2 * low["state_gib"]
    got = dict(precision="refined_int4", swap=22, card_gb=12., total_gb=10.,
               optimizer_components=high, target_inventory=shapes)
    auto = preview_display(desc, ("auto", -1, 1., 1), got, auto_batch=True)
    assert auto["swap_auto"] and auto["precision_auto"] and auto["swap"] == 22
    assert auto["total_gb"] == 10. and "target_inventory" not in auto
    manual = preview_display(desc, ("refined_int4", 22, 1., 1), got)
    assert not manual["swap_auto"] and not manual["precision_auto"]
    unresolved = preview_display(desc, ("auto", -1, 1., 1), {**got, "card_gb": 48.}, auto_batch=True)
    assert unresolved["conditional_batch_preview"] and unresolved["swap"] == 22
    assert unresolved["swap_auto"] and unresolved["total_gb"] == 10. and unresolved["fits"] is None


def test_optimizer_panel_components_batch_breakdown(monkeypatch):
    shapes = [(3072, 1536)] * 12
    monkeypatch.setattr(vram_plan, "linear_shapes", lambda path: shapes)
    desc = SimpleNamespace(key="test", train_memory={"int8": (((.25, 8.0), (1., 8.0)), .5)},
                           train_memory_small={}, precisions=("int8",), auto_precisions=(),
                           batch_gb=(.25, 1.), display_name="test")
    driver = SimpleNamespace(max_blocks_to_swap=lambda: 26, precision_problem=lambda p,path: None)
    def plan(pictures, swap=3):
        return vram_plan.shared_plan(desc, driver, "int8", swap,
            run=dict(dit_path="mock", network_dim=32, network_type="lora", optimizer_type="muon_me"),
            megapixels=1., pictures=pictures, free_gb=12., card_gb=12.,
            margin_gb=1.5, use_history=False)
    one, two, four = [plan(n) for n in (1,2,4)]
    assert abs(two["total_gb"] - one["total_gb"] - 1.25) < 1e-8
    assert abs(four["total_gb"] - one["total_gb"] - 3.75) < 1e-8
    assert dict(four["breakdown"])["Additional batch memory"] == 3.75
    assert four["pictures"] == 4 and four["batch_memory_calibrated"]
    assert one["optimizer_components"] == four["optimizer_components"]
    for result in (one,two,four):
        assert abs(sum(v for _,v in result["breakdown"])-result["total_gb"]) < 1e-8
    assert plan(4,-1)["swap"] >= plan(1,-1)["swap"]
    desc.batch_gb = (0.,0.)
    assert not plan(4)["batch_memory_calibrated"]


def test_optimizer_panel_components_real_krea2_all_swap_counts(tmp_path, monkeypatch):
    """Real driver target map + actual header parser, without allocating model tensors."""
    import json
    import struct
    from fizgig.families import hardware_plan, form
    from fizgig.families.registry import get
    from fizgig.web import batch_plan
    from fizgig.krea2 import refined_int4_archive as archive
    desc = get("krea2")
    driver = desc.load_driver()
    shapes = {"attn.wq": (6144,6144), "attn.wk": (1536,6144), "attn.wv": (1536,6144),
              "attn.gate": (6144,6144), "attn.wo": (6144,6144), "mlp.up": (16384,6144),
              "mlp.gate": (16384,6144), "mlp.down": (6144,16384)}
    header = {"model.diffusion_model.blocks.%s.%s.weight" % (i,n):
              {"dtype":"BF16","shape":list(shape)} for i in range(28) for n,shape in shapes.items()}
    raw = tmp_path/"raw.safetensors"
    encoded = json.dumps(header).encode()
    raw.write_bytes(struct.pack("<Q",len(encoded))+encoded)
    packed = tmp_path/"packed.safetensors"
    packed.write_bytes(b"pack")
    monkeypatch.setattr(archive,"ARCHIVE_BYTES",4)
    real_size = vram_plan.os.path.getsize
    monkeypatch.setattr(vram_plan.os.path,"getsize",lambda p: int(24.48*2**30) if str(p)==str(raw) else real_size(p))
    monkeypatch.setattr(hardware_plan,"host_memory_snapshot",lambda: {"host_available_gib":42.83,"host_total_gib":63.90})
    values = {**form.DEFAULTS,"FAMILY_PRECISION":"Refined INT4","KREA2_TRAINING_METHOD":"Global replay",
              "NETWORK_DIM":"32","NETWORK_ALPHA":"32","BATCH_SIZE":"1","OPTIMIZER_TYPE":"muon_me",
              "DATASET_MEGAPIXELS":"1.0","STAGE_MP":"Off",
              "vram_reclaim":{"auto_reclaim_vram":"0"}}
    files = {"krea2_raw_dit":str(raw),"krea2_refined_int4":str(packed)}
    run = batch_plan.run_for(desc,values,files)
    assert run["global_replay"] and not run["auto_reclaim"]
    census = vram_plan.target_inventory(driver,str(raw),global_replay=True)
    assert len(census)==224
    # Optimizer-only estimates remain available with no packed archive.
    isolated = batch_plan.optimizer_preview(desc,driver,{**run,"refined_archive":""})
    assert isolated["optimizer_components"]["exact_targets"]
    assert isolated["optimizer_components"]["optimizer"] == "muon_me"
    def estimate(n):
        return vram_plan.shared_plan(desc,driver,"refined_int4",n,run=run,megapixels=1.,
                                     free_gb=10.8,card_gb=12.,margin_gb=1.0,use_history=False)
    results = [estimate(n) for n in range(27)]
    # Cold-start trial: actual compact Vesper recipe, no history.
    # Verify the exact same phase budget is used for a manual candidate
    # and Auto, and that no candidate can bypass either memory constraint.
    trial = {**run, "optimizer_type":"lora_tsd",
             "optimizer_args":"research_r13=compact budget=snr_inv",
             "ema_decay":.98, "selective_global_replay":True}
    for host_total, host_free in ((32.,25.), (64.,42.)):
        monkeypatch.setattr(hardware_plan,"host_memory_snapshot",
            lambda: {"host_available_gib":host_free,"host_total_gib":host_total})
        for gpu_free in (7.,10.8,15.,22.):
            for precision in ("refined_int4", "int8"):
                recipe = {**trial,"refined_auto_resolved":precision=="int8"}
                def cold(n):
                    return vram_plan.shared_plan(desc,driver,precision,n,run=recipe,
                        megapixels=1.,free_gb=gpu_free,card_gb=gpu_free+1.,
                        margin_gb=.75,use_history=False,previews=True)
                auto = cold(-1)
                manual = [cold(n) for n in range(27)]
                fitting = [p for p in manual if p["fits"]]
                assert auto["runtime_allowance_gib"] == 0.
                assert auto["launch_budget_display"]
                assert not any(auto["corrections"].values())
                if fitting:
                    assert auto["fits"] and auto["swap"] == min(p["swap"] for p in fitting)
                    assert auto["total_gb"] <= gpu_free
                    assert auto["host_peak_gib"] <= host_free
                    assert auto["total_gb"] == manual[auto["swap"]]["total_gb"]
                else:
                    assert not auto["fits"]
    monkeypatch.setattr(hardware_plan,"host_memory_snapshot",
        lambda: {"host_available_gib":42.83,"host_total_gib":63.90})

    for n, result in enumerate(results):
        assert result["swap"]==n and result["provisional"] and result["total_gb"]>0
        assert result["launch_budget_display"]
        assert result["runtime_allowance_gib"] == 0.
        assert result["total_gb"] == pytest.approx(max(p["gpu_gib"] for p in result["phase_peaks"].values()) + result["margin_gb"])
        storage = result["display_storage_components"]
        assert storage["main_weights_gib"]*2**30==archive.PAYLOAD_BYTES
        assert storage["native_int8_main_weights_gib"] > storage["main_weights_gib"]
        assert storage["native_int8_gpu_main_weights_gib"] > storage["gpu_main_weights_gib"]
        assert abs(storage["main_weights_gib"]/storage["native_int8_main_weights_gib"]-17/32)<1e-9
        assert abs(sum(v for _,v in result["breakdown"])-result["total_gb"])<1e-8
    assert all(a["total_gb"]>b["total_gb"] for a,b in zip(results,results[1:]))
    assert not results[15]["fits"]
    assert results[15]["manual_vram_advisory"]
    assert hardware_plan.enforce_launch_assessment(results[15], manual_vram=True) == "manual_vram_warning"
    # Ordinary eager replay now uses signed optimizer differences against
    # the measured anchor for its launch estimate as well as the visualization.
    def variant(opt, rank=32, args="", ema=.98, free=10.8):
        return vram_plan.shared_plan(desc,driver,"refined_int4",15,
            run={**run,"optimizer_type":opt,"network_dim":rank,"optimizer_args":args,"ema_decay":ema},
            megapixels=1.,free_gb=free,card_gb=12.,margin_gb=1.0,use_history=False)
    ref = variant("muon_me")
    low = variant("adamw8bit")
    high = variant("muon")
    rank16 = variant("muon_me",rank=16)
    assert low["display_peak_gb"] < ref["display_peak_gb"] < high["display_peak_gb"]
    assert rank16["display_peak_gb"] < ref["display_peak_gb"]
    assert low["replay_anchor_model"] and ref["replay_anchor_model"] and high["replay_anchor_model"]
    assert low["total_gb"] < ref["total_gb"] < high["total_gb"]
    assert not low["optimizer_unqualified"] and not high["optimizer_unqualified"]
    # Signed memory savings can move the lighter optimizer across the fit
    # boundary; it must not remain rejected by the old Muon-ME floor.
    assert low["fits"] and low["total_gb"] <= 10.8
    assert not ref["fits"] and not high["fits"]
    assert 10.8 < ref["total_gb"] < high["total_gb"]
    for opt, plan in (("adamw8bit",low),("muon_me",ref),("muon",high)):
        limit = plan["total_gb"]
        below = variant(opt,free=limit-.01)
        above = variant(opt,free=limit+.01)
        assert below["total_gb"] == pytest.approx(limit)
        assert above["total_gb"] == pytest.approx(limit)
        assert not below["fits"] and above["fits"], (opt,below["reason"],above["reason"])
    assert not ref["optimizer_unqualified"]
    assert ref["runtime_allowance_gib"] == hardware_plan.REPLAY_DEVICE_ALLOWANCE_GIB
    assert ref["display_runtime_allowance_gib"] == 0.
    assert ref["display_calibration"] == "matched_replay_delta"
    # Same native reference for manual INT8, resolved joint Auto INT8 and
    # manually selected refined. Check all swap counts, not just the screenshot.
    for n, packed_plan in enumerate(results):
        native = vram_plan.shared_plan(desc,driver,"int8",n,run=run,megapixels=1.,
            free_gb=10.8,card_gb=12.,margin_gb=1.0,use_history=False)
        native_joint = vram_plan.shared_plan(desc,driver,"int8",n,
            run={**run,"refined_auto_resolved":True},megapixels=1.,
            free_gb=10.8,card_gb=12.,margin_gb=1.0,use_history=False)
        relative = hardware_plan.replay_precision_delta(census,n,1.,32)
        assert abs(packed_plan["display_peak_gb"]-native["display_peak_gb"]-relative)<1e-8
        assert abs(native_joint["display_peak_gb"]-native["display_peak_gb"])<1e-8
        assert native["phase_estimate_source"] == "provisional_joint_phases"
        assert native["total_gb"] == pytest.approx(native_joint["total_gb"])
        assert packed_plan["display_runtime_allowance_gib"]==0.
        assert packed_plan["training_reference_gib"] == (packed_plan["phase_peaks"]["train"]["gpu_gib"]
            if packed_plan["replay_anchor_model"] else packed_plan["display_peak_gb"])
        assert native_joint["display_runtime_allowance_gib"]==0.
    assert abs(hardware_plan.replay_precision_delta(census,26,1024**2/1e6,32)+90/1024)<1e-9
    assert abs(hardware_plan.replay_precision_delta(census,26,1024**2/1e6,64)+152/1024)<1e-9
    assert abs(hardware_plan.replay_precision_delta(census,26,1248**2/1e6,32)-302/1024)<1e-9
    assert hardware_plan.replay_precision_delta(census,20,1.,32)<-1.
    # Refined is not universally lower; the measured 1248 anchor reversed.
    assert hardware_plan.replay_precision_delta(census,26,1248**2/1e6,32)>0.
    assert ref["ema_storage_gib"] == ref["optimizer_components"]["weights_gib"]
    assert variant("muon_me",ema=0.)["ema_storage_gib"] == 0.
    from fizgig.training.optimizers import _CATALOG
    for name in _CATALOG:
        result = variant(name)
        assert not result["eligibility_reason"], (name,result["eligibility_reason"])
        assert not result["optimizer_unqualified"]
        assert result["optimizer_components"]["optimizer"] == name
        assert result["display_peak_gb"] >= 0
        assert set(result["phase_peaks"]) == {"load", "train", "preview"}
    for item in (ref,low,high,rank16):
        assert abs(sum(v for _,v in item["display_breakdown"])-item["display_peak_gb"])<1e-8
        assert abs(sum(v for _,v in item["breakdown"])-item["total_gb"])<1e-8
    for invalid in ({"optimizer_type":"unknown.CustomOptimizer"}, {"auto_batch":True},
                    {"refined_archive":""}):
        rejected = vram_plan.shared_plan(desc,driver,"refined_int4",26,
            run={**run,**invalid}, megapixels=1.,free_gb=48.,card_gb=48.,margin_gb=1.,use_history=False)
        assert rejected["eligibility_reason"] and not rejected["fits"]
    auto = estimate(-1)
    assert auto["provisional"] and 0<=auto["swap"]<=26
    valid = [r["swap"] for r in results if r["fits"]]
    if valid:
        assert auto["swap"]==min(valid)
    else:
        assert not auto["fits"]
    monkeypatch.setattr(hardware_plan,"host_memory_snapshot",lambda: {"host_available_gib":None,"host_total_gib":None})
    unknown = estimate(15)
    assert unknown["total_gb"]>0 and not unknown["fits"] and unknown["host_fit"] is None
    # Dec 9 complete screening: the old high-cap observation was unhealthy.
    # It must not confer fit or calibrated-reference status. The 512 cap and
    # the matched healthy 24-swap recipe now get independent phase budgets.
    monkeypatch.setattr(hardware_plan,"host_memory_snapshot",
        lambda: {"host_available_gib":42.83,"host_total_gib":63.90})
    observed = {**run, "optimizer_type":"puresoap",
        "optimizer_args":"max_precond_dim=1536 precondition_frequency=10 weight_decay=0.01",
        "selective_global_replay":True, "compile_blocks":"off", "preview_mp":1024**2/1e6}
    def observed_plan(n, free=10.8, gpu="NVIDIA GeForce RTX 4070 Ti", **changes):
        return vram_plan.shared_plan(desc,driver,"refined_int4",n,
            run={**observed,**changes},megapixels=1.,pictures=1,free_gb=free,
            card_gb=11.99,margin_gb=.3,gpu=gpu,use_history=False,previews=True)
    unstable = observed_plan(26)
    assert not unstable["matched_refined_replay_anchor"]
    assert unstable["measured_phase_reference"] is None
    old = observed_plan(24, optimizer_args="max_precond_dim=512", selective_global_replay=False)
    assert old["measured_phase_reference"] and not old["matched_refined_replay_anchor"]
    assert old["fits"] and old["total_gb"] < 10.8, old["reason"]
    assert old["phase_peaks"]["preview"]["gpu_gib"] < old["phase_peaks"]["train"]["gpu_gib"]
    assert old["training_reference_gib"] + 1.10 == pytest.approx(old["phase_peaks"]["train"]["gpu_gib"])
    assert old["total_gb"] == pytest.approx(max(x["gpu_gib"] for x in old["phase_peaks"].values()) + .3)
    auto_compile = observed_plan(24, optimizer_args="max_precond_dim=512",
        selective_global_replay=False, compile_blocks="auto")
    assert auto_compile["measured_phase_reference"]
    assert auto_compile["total_gb"] == old["total_gb"]
    measured_auto = observed_plan(-1, optimizer_args="max_precond_dim=512", selective_global_replay=False)
    assert measured_auto["fits"]
    assert measured_auto["total_gb"] == observed_plan(measured_auto["swap"], optimizer_args="max_precond_dim=512",
        selective_global_replay=False)["total_gb"]
    assert observed_plan(26, optimizer_args="max_precond_dim=512", free=7.)["fits"] is False
    # Reproduce the normal Setup path, not only hand-built recipes with
    # reclaim artificially disabled. The default preference is enabled.
    default_values = {**values, "vram_reclaim": {}, "SAMPLE_ENABLED": True,
                      "SAMPLE_PROMPT": "a photo", "KREA2_SELECTIVE_BLOCK_CHECK": True}
    default_run = batch_plan.run_for(desc, default_values, files)
    assert default_run["auto_reclaim"]
    req = batch_plan.request(desc, default_values, preview=True)
    assert req[2] == pytest.approx(.984064)
    def user_plan(swap):
        return vram_plan.shared_plan(desc,driver,"refined_int4",swap,
            run=default_run,megapixels=req[2],pictures=1,free_gb=10.8,
            card_gb=11.99,margin_gb=.3,gpu="NVIDIA GeForce RTX 4070 Ti",
            use_history=False,previews=True)
    manual26 = user_plan(26)
    assert manual26["measured_phase_reference"], manual26["reason"]
    assert manual26["phase_estimate_source"] == "calibrated_phases"
    assert manual26["total_gb"] == pytest.approx(8.30625)
    assert manual26["fits"] and manual26["phase_peaks"]["preview"]["gpu_gib"] < manual26["phase_peaks"]["train"]["gpu_gib"]
    automatic = user_plan(-1)
    assert automatic["fits"] and automatic["total_gb"] <= 10.8, automatic["reason"]
    assert automatic["total_gb"] == pytest.approx(user_plan(automatic["swap"])["total_gb"])
    assert observed_plan(26, optimizer_args="max_precond_dim=512", gpu="NVIDIA GeForce RTX 3090")["measured_phase_reference"] is None
    assert observed_plan(26, optimizer_args="max_precond_dim=512", compile_blocks="on")["measured_phase_reference"] is None
    monkeypatch.setattr(hardware_plan,"host_memory_snapshot",
        lambda: {"host_available_gib":4.,"host_total_gib":64.})
    assert not observed_plan(26, optimizer_args="max_precond_dim=512")["fits"]
    # Restore known host telemetry before testing positive Standard Auto.
    monkeypatch.setattr(hardware_plan,"host_memory_snapshot",
        lambda: {"host_available_gib":42.83,"host_total_gib":63.90})
    reclaim = vram_plan.shared_plan(desc,driver,"refined_int4",26,run={**run,"auto_reclaim":True},
        megapixels=1.,free_gb=48.,card_gb=48.,margin_gb=1.,use_history=False)
    assert reclaim["fits"] and not reclaim["eligibility_reason"]
    for name in _CATALOG:
        ordinary = vram_plan.shared_plan(desc,driver,"refined_int4",26,
            run={**run,"optimizer_type":name},megapixels=1.,free_gb=128.,card_gb=128.,
            margin_gb=1.,use_history=False)
        selective_plan = vram_plan.shared_plan(desc,driver,"refined_int4",26,
            run={**run,"optimizer_type":name,"selective_global_replay":True},
            megapixels=1.,free_gb=128.,card_gb=128.,margin_gb=1.,use_history=False)
        assert not selective_plan["eligibility_reason"]
        assert selective_plan["phase_peaks"]["train"]["gpu_gib"] >= ordinary["phase_peaks"]["train"]["gpu_gib"]
        assert selective_plan["phase_peaks"]["train"]["host_gib"] > ordinary["phase_peaks"]["train"]["host_gib"]
    standard = batch_plan.run_for(desc,{**values,"KREA2_TRAINING_METHOD":"Standard"},files)
    issue = batch_plan.refined_preview_issue(desc,values,("refined_int4",15,1.,1),standard)
    assert issue is None
    # Archive-free planning must match installed-archive memory, not grant launch permission.
    missing = {**run, "refined_archive": "", "estimate_without_archive": True}
    assert batch_plan.refined_preview_issue(desc, values, ("refined_int4", 26, 1., 1), missing) is None
    without = vram_plan.shared_plan(desc, driver, "refined_int4", 26,
        run=missing, megapixels=1., free_gb=48., card_gb=48., margin_gb=1., use_history=False)
    with_archive = vram_plan.shared_plan(desc, driver, "refined_int4", 26,
        run=run, megapixels=1., free_gb=48., card_gb=48., margin_gb=1., use_history=False)
    assert without["archive_download_required"] and not without["eligibility_reason"]
    assert without["total_gb"] == with_archive["total_gb"]
    assert without["display_peak_gb"] == with_archive["display_peak_gb"]
    assert without["swap"] == with_archive["swap"]
    monkeypatch.setattr(archive, "auto_device_supported", lambda: True)
    # With a fixed placement, a budget between the packed and native peaks
    # must select the same locked packed candidate before and after download.
    native_zero = vram_plan.shared_plan(desc, driver, "int8", 0,
        run={**run, "refined_auto_resolved": True}, megapixels=1., free_gb=48.,
        card_gb=48., margin_gb=1., use_history=False)
    packed_zero = vram_plan.shared_plan(desc, driver, "refined_int4", 0,
        run=run, megapixels=1., free_gb=48., card_gb=48., margin_gb=1., use_history=False)
    assert packed_zero["total_gb"] < native_zero["total_gb"]
    budget = (native_zero["total_gb"] + packed_zero["total_gb"]) / 2
    def auto_before_after(archive_path, budget):
        return vram_plan.shared_plan(desc, driver, "auto", 0,
            run={**run, "refined_auto": True, "refined_archive": archive_path,
                 "estimate_without_archive": True, "retire_krea_nf4": True},
            megapixels=1., free_gb=budget, card_gb=48., margin_gb=1., use_history=False)
    before, after = auto_before_after("", budget), auto_before_after(str(packed), budget)
    assert before["precision"] == after["precision"] == "refined_int4"
    assert before["fits"] and after["fits"]
    assert before["archive_download_required"] and not after["archive_download_required"]
    assert before["total_gb"] == after["total_gb"]
    # A native fit must not require the optional archive.
    roomy = auto_before_after("", 48.)
    assert roomy["precision"] == "int8" and not roomy["archive_download_required"]
    # The fixture has only main-block headers; select that actual Standard target subset.
    packed_standard = {**standard, "train_blocks": [b.id for b in driver.block_map(None)[0].blocks]}
    for n in range(27):
        # Compare the same device budget: the legacy small-card allowance
        # is part of results[n], not of a 48 GiB Standard estimate.
        packed = vram_plan.shared_plan(desc,driver,"refined_int4",n,run=packed_standard,
            megapixels=1.,free_gb=10.8,card_gb=12.,margin_gb=1.,use_history=False)
        assert packed["provisional"] and not packed["eligibility_reason"]
        assert packed["training_method"] == "standard" and packed["swap"] == n
        assert packed["storage_components"]["host_replay_modeled_gib"] == 0.
        assert packed["phase_peaks"]["train"]["gpu_gib"] >= results[n]["phase_peaks"]["train"]["gpu_gib"]
    packed_auto = vram_plan.shared_plan(desc,driver,"refined_int4",-1,run=packed_standard,
        megapixels=1.,free_gb=48.,card_gb=48.,margin_gb=1.,use_history=False)
    assert packed_auto["fits"] and 0 <= packed_auto["swap"] <= 26, packed_auto["reason"]
    reclaim_auto = vram_plan.shared_plan(desc,driver,"refined_int4",-1,
        run={**packed_standard,"auto_reclaim":True},megapixels=1.,free_gb=48.,card_gb=48.,
        margin_gb=1.,use_history=False)
    assert reclaim_auto["fits"] and reclaim_auto["swap"] == packed_auto["swap"]
    # Standard can train a subset, but model storage includes every main block.
    standard = {**standard, "global_replay": False, "train_blocks": []}
    std = vram_plan.shared_plan(desc,driver,"int8",22,run=standard,megapixels=1.,
                                 free_gb=10.8,card_gb=12.,margin_gb=1.,use_history=False)
    assert std["storage_components"] is None
    assert std["display_storage_components"]["main_weights_gib"] == results[22]["display_storage_components"]["native_int8_main_weights_gib"]
    assert std["display_storage_components"]["gpu_main_weights_gib"] == results[22]["display_storage_components"]["native_int8_gpu_main_weights_gib"]
    assert "host_replay_modeled_gib" not in std["display_storage_components"]
    assert std["training_method"] == "standard"
    assert std["phase_peaks"] is None
    assert "replay_snapshots_gib" not in std["host_components"]
    for opt in _CATALOG:
        ordinary = vram_plan.shared_plan(desc,driver,"int8",22,run={**run,"optimizer_type":opt},
            megapixels=1.,free_gb=48.,card_gb=48.,margin_gb=1.,use_history=False)
        selective = vram_plan.shared_plan(desc,driver,"int8",22,run={**run,"optimizer_type":opt,"selective_global_replay":True},
            megapixels=1.,free_gb=48.,card_gb=48.,margin_gb=1.,use_history=False)
        assert ordinary["training_method"] == "global_replay"
        assert selective["training_method"] == "selective_global_replay"
        assert selective["total_gb"] > ordinary["total_gb"]
        assert abs(sum(v for _,v in selective["breakdown"])-selective["total_gb"]) < 1e-8
        assert ordinary["optimizer_components"]["optimizer"] == selective["optimizer_components"]["optimizer"] == opt
        assert abs(selective["host_components"]["selective_anchor_gib"] - selective["optimizer_components"]["weights_gib"]) < 1e-10
        assert selective["host_components"]["selective_probe_cpu_gib"] > 0
        assert "selective_anchor_gib" not in ordinary["host_components"]


def test_optimizer_panel_components_custom_swap_validation():
    from fizgig.families import launch
    for n in range(27):
        assert not launch.krea2_swap_problem(str(n))
        assert launch.swap_blocks(str(n)) == n
    for value in ("Auto", "Auto (detect from GPU)", "16 (Max — 8GB fp8 / 10GB bf16)"):
        assert not launch.krea2_swap_problem(value)
    for value in ("-1", "27", "15.5", "15abc", "foo"):
        assert launch.krea2_swap_problem(value)


def test_optimizer_panel_components_auto_no_fit_is_advisory_at_launch(monkeypatch):
    import pytest
    from fizgig.families import quant, hardware_plan
    shapes = [(3072,1536)] * 12
    monkeypatch.setattr(vram_plan,"linear_shapes",lambda path:shapes)
    desc = SimpleNamespace(key="krea2",train_memory={"int8": (((.25,16.),(1.,16.)), .1)},
                           train_memory_small={},precisions=("int8",),auto_precisions=(),
                           batch_gb=(0.,0.),display_name="test")
    driver = SimpleNamespace(max_blocks_to_swap=lambda:26,precision_problem=lambda p,path:None)
    p,n,why = quant.plan(desc,driver,"int8",-1,free_gb=8.,margin_gb=1.)
    assert n==26 and "No swap count fits" in why
    result = vram_plan.shared_plan(desc,driver,"int8",-1,
        run=dict(dit_path="mock",network_dim=32,network_type="lora",optimizer_type="muon_me"),
        megapixels=1.,free_gb=8.,card_gb=12.,margin_gb=1.,use_history=False)
    assert result["auto_no_fit"] and not result["fits"] and result["total_gb"]>8.
    assert result["estimate_launch_allowed"]
    assert hardware_plan.enforce_launch_assessment(result,advisory_estimates=True) == "estimate_warning"
    with pytest.raises(RuntimeError,match="Memory preflight"):
        hardware_plan.enforce_launch_assessment(result,require_auto_budget=True)


def test_catalog_optimizer_memory_inventory_all_ranks():
    import math
    from types import SimpleNamespace
    from fizgig.training.optimizers import _CATALOG
    from fizgig.families import vram_plan
    shapes = [(6144, 6144), (1536, 6144), (16384, 6144)] * 28
    assert set(_CATALOG) <= set(vram_plan.STATE_BYTES)
    for rank in (4, 16, 32, 64, 128):
        for opt in _CATALOG:
            c = vram_plan.optimizer_components(SimpleNamespace(), shapes, rank, opt, exact=True)
            assert not c["generic_optimizer"]
            assert all(math.isfinite(c[k]) and c[k] >= 0 for k in
                       ("weights_gib", "gradients_gib", "state_gib", "workspace_gib", "compile_gib", "resident_gib"))
            assert math.isclose(c["resident_gib"], c["weights_gib"] + c["gradients_gib"] + c["state_gib"])
        for args in ("research_r13=compact", "research_r13=compact budget=snr_inv"):
            c = vram_plan.optimizer_components(SimpleNamespace(), shapes, rank, "lora_tsd", optimizer_args=args, exact=True)
            assert c["workspace_gib"] > 0 and c["state_gib"] > 0


def test_memory_preview_token_polling(monkeypatch):
    from fizgig.web import batch_plan as bp
    from types import SimpleNamespace
    import threading
    import time
    monkeypatch.setattr(bp,"_cache",{})
    monkeypatch.setattr(bp,"_preview_requests",{})
    monkeypatch.setattr(bp,"_preview_running",False)
    started = threading.Event()
    release = threading.Event()
    def fake_run(key, family, req, env, run, preview):
        started.set()
        assert release.wait(3)
        with bp._preview_changed:
            bp._cache[key]=(time.time(),{"census":True,"precision":"int8","swap":2})
            bp._preview_running=False
            bp._preview_changed.notify_all()
    monkeypatch.setattr(bp,"_run",fake_run)
    desc=SimpleNamespace(key="test")
    key=("preview","test")
    bp._preview_requests["token"]=(key,desc,("int8",2,1.,1),{}, {},False,None,None)
    plan,pending=bp._preview_result("token")
    assert pending and plan["preview_token"]=="token"
    assert started.wait(2)
    release.set()
    result=bp.poll_preview("token")
    assert result["precision"]=="int8" and result["swap"]==2
    assert not result.get("pending")
    assert bp.poll_preview("missing")=={"expired":True}


def test_optimizer_panel_components_manual_vram_launch_warning():
    import pytest
    from fizgig.families.hardware_plan import enforce_launch_assessment
    plan = dict(precision="refined_int4", total_gb=13.76, free_gb=10.80,
                exact_targets=True, host_fit=True, fits=False,
                manual_vram_advisory=True, provisional=True)
    assert enforce_launch_assessment(plan, manual_vram=True) == "manual_vram_warning"
    for options in ({}, {"manual_vram": True, "require_auto_budget": True}):
        with pytest.raises(RuntimeError, match="Memory preflight"):
            enforce_launch_assessment(plan, **options)
    for extra in ({"host_fit": False}, {"gpu_storage_fit": False},
                  {"eligibility_reason": "unsupported"}, {"optimizer_unqualified": True},
                  {"auto_no_fit": True}, {"manual_vram_advisory": False}):
        with pytest.raises(RuntimeError, match="Memory preflight"):
            enforce_launch_assessment({**plan, **extra, "reason": "test"}, manual_vram=True)


def test_catalog_optimizer_memory_inventory_recipe_edges_and_measurement_scope():
    from fizgig.families import vram_plan as p
    from types import SimpleNamespace
    factors = [(16, 64)]
    assert p._state_inventory(factors, "prodigy", {"betas": (0., .999)}) == 12*1024
    assert p._state_inventory(factors, "prodigy", {}) == 16*1024
    shapes = [(16, 16)]
    ordinary = p.adapter_gb(shapes, 4, "soap", optimizer_args="max_precond_dim=64")
    merged = p.adapter_gb(shapes, 4, "soap", optimizer_args="max_precond_dim=64 merge_dims=True")
    assert (merged-ordinary)*2**30 == 16*(64**2-4**2-16**2)
    assert p.step_gb(shapes, 4, "soap", optimizer_args="max_precond_dim=64 merge_dims=True") > p.step_gb(shapes, 4, "soap", optimizer_args="max_precond_dim=64")
    def c(opt, rank, args=""):
        return p.optimizer_components(SimpleNamespace(), [(6144,6144)], rank, opt, optimizer_args=args, exact=True)
    assert "0 MiB" in c("adamw",64)["workspace_reference"]
    assert "907.72" in c("adamw",64,"fused=False foreach=True")["workspace_reference"]
    assert not c("adamw",32)["workspace_reference"]
    v = c("lora_tsd",32,"research_r13=compact")
    assert v["optimizer_variant"] == "Vesper-ME" and "89.26" in v["workspace_reference"]
    assert c("lora_tsd",32)["optimizer_variant"] is None


def test_joint_history_uses_frozen_phase_reference_and_exact_recipe(tmp_path):
    from fizgig.families import vram_plan as p
    h = str(tmp_path / "joint.json")
    run = dict(network_type="lora", optimizer_type="puresoap", network_dim=32)
    inv = [("blocks.0.a",(32,64))]
    def key(precision="refined_int4", **changes):
        return p.recipe_key("krea2",precision,{**run,**changes},inv,megapixels=1.,pictures=1)
    k = key()
    info = dict(training_reference_gib=9.,preview_reference_gib=12.,preview=12.5,
                card=12.,gpu="RTX 4070 Ti")
    p.record(k,"r",10.,10.,path=h,info=info)
    assert p.learned(k,path=h,card_gb=12.,gpu="RTX 4070 Ti")[0] == 1.
    assert p.learned(k,path=h,card_gb=12.,gpu="RTX 4070 Ti",previews=True)[0] == 1.
    for other in (key("int8"),key(optimizer_type="muon_me"),key(selective_global_replay=True),
                  key(network_dim=64),key(optimizer_args="max_precond_dim=1024")):
        assert p.learned(other,path=h,card_gb=12.,gpu="RTX 4070 Ti")[0] == 0.
    assert p.learned(k,path=h,card_gb=24.,gpu="RTX 3090")[0] == 0.
    p.record(k,"r",11.,10.,path=h,info=info)  # previous correction must not ratchet
    assert p.learned(k,path=h)[0] == 1.
    p.record(k,"r",11.,8.,path=h,info={**info,"preview":10.})
    assert p.learned(k,path=h,allow_lower=True)[0] == 0.


def test_memory_preview_explains_busy_and_invalid_requests(monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    desc = SimpleNamespace(key="test", own_plan=False)
    p, pending = bp.preview(desc, {}, {}, busy=True)
    assert not pending and p["busy"] and "refresh" in p["reason"]
    monkeypatch.setattr(bp, "request", lambda *a, **k: None)
    p, pending = bp.preview(desc, {}, {})
    assert not pending and p["unavailable"] and "megapixel" in p["reason"]


def test_memory_preview_preserves_subprocess_failure_reason(monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    import time
    key = ("preview", "test")
    problem = {"unavailable": True, "reason": "No CUDA GPU is visible"}
    monkeypatch.setattr(bp, "_cache", {key: (time.time(), problem)})
    monkeypatch.setattr(bp, "_preview_requests", {"token": (key, SimpleNamespace(key="test"),
        ("auto", -1, .25, 1), {}, {}, False, None, None)})
    assert bp.poll_preview("token") == problem


def test_memory_preview_rejects_nonfinite_resolution(monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    from fizgig.families import launch
    monkeypatch.setattr(launch, "batch_size", lambda *a: 1)
    monkeypatch.setattr(launch, "ft_on", lambda *a: False)
    monkeypatch.setattr(launch, "swap_blocks", lambda *a: 0)
    desc = SimpleNamespace(train_memory=True, own_plan=False, precisions=("bf16",))
    for mp in ("NaN", "inf", "-inf", "0", "-1", "invalid", ""):
        assert bp.request(desc, {"DATASET_MEGAPIXELS": mp}, preview=True) is None


def test_memory_preview_cache_isolated_by_training_lifecycle(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    from fizgig.families import launch
    raw = tmp_path / "model.safetensors"
    raw.touch()
    desc = SimpleNamespace(key="test", own_plan=False)
    monkeypatch.setattr(bp, "_preview_requests", {})
    monkeypatch.setattr(bp, "request", lambda *a, **k: ("int8", 0, 1., 1))
    monkeypatch.setattr(bp, "run_for", lambda *a, **k: {"dit_path": str(raw), "network_type": "lora"})
    monkeypatch.setattr(bp, "refined_preview_issue", lambda *a, **k: None)
    monkeypatch.setattr(launch, "batch_auto", lambda *a: False)
    monkeypatch.setattr(bp, "_preview_result", lambda token: ({"preview_token": token}, True))
    first, _ = bp.preview(desc, {}, {}, cache_epoch=None)
    same, _ = bp.preview(desc, {}, {}, cache_epoch=None)
    later, _ = bp.preview(desc, {}, {}, cache_epoch=123.0)
    assert first == same
    assert first != later
    assert len(bp._preview_requests) == 2


def test_memory_preview_cache_device_and_file_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    import os
    import time

    desc = SimpleNamespace(key="krea2")
    raw = tmp_path / "raw.safetensors"
    archive = tmp_path / "archive.safetensors"
    raw.write_bytes(b"raw")
    run = {"dit_path": str(raw), "refined_archive": str(archive)}
    req = ("auto", -1, 1., 2)
    def key(prefix="preview", env=None, epoch=1):
        return bp._cache_key(prefix, desc, req, run, env or {}, epoch)
    initial = key()
    assert initial == key()
    assert initial != key("batch")
    assert initial != key(env={"CUDA_VISIBLE_DEVICES": "1"})
    assert initial != key(epoch=2)
    archive.write_bytes(b"packed")
    present = key()
    assert present != initial
    previous = archive.stat()
    replacement = tmp_path / "other"
    replacement.write_bytes(b"PACKED")
    os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    replacement.replace(archive)
    assert present != key()
    archive.unlink()
    assert initial == key()

    now = time.time()
    entries = {("expired",): (now - bp.KEEP_S - 1, {}),
               ("running",): (now - bp.KEEP_S - 1, "running")}
    entries.update({("entry", n): (now, {"n": n}) for n in range(bp._CACHE_LIMIT + 10)})
    monkeypatch.setattr(bp, "_cache", entries)
    with bp._lock:
        bp._prune_cache()
    assert ("expired",) not in entries
    assert entries[("running",)][1] == "running"
    assert len(entries) == bp._CACHE_LIMIT


def test_memory_preview_batch_note_cache_isolation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    import time

    path = tmp_path / "model"
    path.write_bytes(b"test")
    desc = SimpleNamespace(key="test")
    req = ("auto", -1, 1., 2)
    run = {"dit_path": str(path)}
    monkeypatch.setattr(bp, "request", lambda *a, **k: req)
    monkeypatch.setattr(bp, "run_for", lambda *a, **k: run)
    calls = []
    class Thread:
        def __init__(self, *, target, args, daemon):
            self.args = args
        def start(self):
            calls.append(self.args)
    monkeypatch.setattr(bp.threading, "Thread", Thread)
    monkeypatch.setattr(bp, "_cache", {})
    env = {"CUDA_VISIBLE_DEVICES": "0"}
    assert bp.line(desc, {}, env, busy=True) == ("", False)
    assert not calls
    first = bp.line(desc, {}, env, cache_epoch=1)
    assert first[1] and len(calls) == 1
    key = calls[-1][0]
    bp._cache[key] = (time.time(), [["int8", 0, 12], ["int8", 0, 12, True]])
    assert not bp.line(desc, {}, env, cache_epoch=1)[1]
    assert len(calls) == 1
    assert bp.line(desc, {}, {"CUDA_VISIBLE_DEVICES": "1"}, cache_epoch=1)[1]
    assert bp.line(desc, {}, env, cache_epoch=2)[1]
    assert len(calls) == 3


def test_memory_preview_invalid_numeric_rank_and_area(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan as bp
    from fizgig.families import launch

    raw = tmp_path / "raw"
    raw.touch()
    desc = SimpleNamespace(model_path=lambda *a: str(raw), ema_default="Off",
                           network_types=("lora",), training_adapter=None)
    for field in ("NETWORK_DIM", "LOKR_FACTOR"):
        for bad in (float("inf"), float("nan"), 3.5, True, False, 0, -1):
            assert bp.run_for(desc, {field: bad}, {}) is None

    monkeypatch.setattr(launch, "batch_size", lambda *a: 1)
    monkeypatch.setattr(launch, "ft_on", lambda *a: False)
    monkeypatch.setattr(launch, "swap_blocks", lambda *a: 0)
    desc = SimpleNamespace(train_memory=True, own_plan=False, precisions=("bf16",))
    for mp in ("1e308", "1e-20"):
        assert bp.request(desc, {"DATASET_MEGAPIXELS": mp}, preview=True) is None
    assert bp.request(desc, {"DATASET_MEGAPIXELS": "1"}, preview=True)[2] == 0.984064


def test_all_registered_families_can_request_memory_preview():
    from fizgig.families.registry import training_families
    from fizgig.families import form
    from fizgig.web import batch_plan
    for desc in training_families():
        values = {**form.DEFAULTS, "FAMILY_FT": False, "FAMILY_SLIDER": False,
                  "FAMILY_KIND":"standard", "DATASET_MEGAPIXELS":"1.0",
                  "NETWORK_TYPE":"LoRA (standard)", "BATCH_SIZE":"1"}
        assert batch_plan.request(desc, values, preview=True) is not None, desc.key

def test_all_registered_families_optimizer_inventory_and_bf16_ema():
    """Cross product of registered models and optimizer recipes; arithmetic, not CUDA qualification."""
    import math
    from fizgig.families.registry import training_families
    from fizgig.training.optimizers import _CATALOG
    from fizgig.families import vram_plan as vp

    shapes = [(128, 256), (256, 512), (1536, 6144)]
    for desc in training_families():
        for opt in _CATALOG:
            for rank in (4, 16, 32, 64, 128):
                n = rank * sum(o + i for o, i in shapes)
                c = vp.optimizer_components(desc, shapes, rank, opt, exact=True)
                dtype = vp.factor_storage_bytes(desc, opt)
                assert c["factor_storage_bytes"] == dtype
                assert c["weights_gib"] == c["gradients_gib"] == dtype * n / 2**30
                assert c["ema_shadow_gib"] == 4 * n / 2**30
                assert not c["generic_optimizer"]
                assert all(math.isfinite(c[k]) and c[k] >= 0 for k in
                           ("weights_gib", "gradients_gib", "state_gib", "workspace_gib",
                            "compile_gib", "resident_gib", "ema_shadow_gib"))
                assert math.isclose(c["resident_gib"],
                                    c["weights_gib"] + c["gradients_gib"] + c["state_gib"])


def test_qualified_bf16_shared_adjustments_preserve_legacy_budget_and_fp32_ema():
    import math
    from types import SimpleNamespace
    from fizgig.families import vram_plan as vp

    shapes = [(1536, 6144), (6144, 1536)] * 28
    rank = 64
    fp = SimpleNamespace(trainable_dtype="fp32")
    bf = SimpleNamespace(trainable_dtype="bf16")
    for opt in ("muon_me", "adamw_me", "lion_me", "ademamix_me", "puresoap"):
        legacy, _, _ = vp.extra_gb(fp, "header", "lora", rank, opt,
                                   shapes=shapes, ema=True, details=True)
        current, _, terms = vp.extra_gb(bf, "header", "lora", rank, opt,
                                        shapes=shapes, ema=True, details=True)
        compact = dict(terms)
        c = vp.optimizer_components(bf, shapes, rank, opt, exact=True)
        ref_rank, ref_opt = vp.TRAIN_MEMORY_RECIPE
        assert math.isclose(compact["LoRA, gradients and optimizer state adjustment"],
                            c["resident_gib"] - vp.adapter_gb(shapes, ref_rank, ref_opt))
        assert math.isclose(compact["Optimizer workspace adjustment"],
                            c["workspace_gib"] - vp.step_gb(shapes, ref_rank, ref_opt))
        assert compact["EMA"] == c["ema_shadow_gib"] == 2 * c["weights_gib"]
        assert current >= legacy - 1e-12
        assert math.isclose(current, sum(compact.values()))
        coarse, _ = vp.extra_gb(bf, "header", "lora", rank, opt, shapes=shapes, ema=True)
        assert math.isclose(current, coarse)

def test_independent_preview_survives_total_estimator_failure(monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan
    desc = SimpleNamespace(own_plan=False, train_memory=True)
    run = {"network_type": "lora"}
    req = ("int8", 0, 1., 1)
    def broken(_):
        raise RuntimeError("simulated total failure")
    inventory = {"optimizer": "muon_me", "weights_gib": 0.1}
    monkeypatch.setattr(batch_plan, "optimizer_preview",
                        lambda *args: {"optimizer_components": inventory})
    got = batch_plan.preview_plan_result(desc, None, run, req, broken, free=10, card_gb=12)
    assert got["unavailable"] and got["optimizer_components"] == inventory
    assert not got.get("fits")
    desc.own_plan = True
    driver = SimpleNamespace(memory_preview=lambda *args, **kwargs: broken(None))
    got = batch_plan.preview_plan_result(desc, driver, run, req, broken, free=10, card_gb=12)
    assert got["unavailable"] and got["optimizer_components"] == inventory
    desc.own_plan = False
    desc.train_memory = False
    got = batch_plan.preview_plan_result(desc, None, run, req, broken, free=10, card_gb=12)
    assert got["unavailable"] and got["optimizer_components"] == inventory


def test_total_preview_survives_optimizer_inventory_failure(monkeypatch):
    from types import SimpleNamespace
    from fizgig.web import batch_plan
    desc = SimpleNamespace(own_plan=False, train_memory=True)
    def broken(*args):
        raise RuntimeError("simulated inventory failure")
    monkeypatch.setattr(batch_plan, "optimizer_preview", broken)
    got = batch_plan.preview_plan_result(
        desc, None, {"network_type": "lora"}, ("int8", 0, 1., 1),
        lambda _: {"total_gb": 8., "fits": True}, free=10, card_gb=12)
    assert got["total_gb"] == 8. and got["fits"] is True
    assert got["optimizer_reason"] and not got.get("unavailable")

def test_native_bf16_optimizer_state_and_conservative_budget():
    from types import SimpleNamespace
    from fizgig.families import vram_plan as vp
    factors = [(16, 64)]
    n = 1024
    for opt, args, expected in (
        ("muon", {}, 2*n),
        ("adamw", {}, 4*n+4),
        ("adamw", {"amsgrad": True}, 6*n+4),
        ("prodigy", {"slice_p": 4}, 4*n+4*(n//4)),
        ("automagic3", {"polarity_history": 8}, n+2*(16+64)+4),
        ("automagic4", {"polarity_history": 8}, n+2*(16+64)+12),
        ("muon_me", {}, 4*n),
        ("adamw_me", {}, 8*n+4),
    ):
        assert vp._state_inventory(factors, opt, args, factor_itemsize=2) == expected, opt

    # Native PyTorch AdamW actually stores BF16 moments, including AMSGrad.
    p = torch.nn.Parameter(torch.ones(16, 64, dtype=torch.bfloat16))
    adam = torch.optim.AdamW([p], lr=1e-3, amsgrad=True)
    p.grad = torch.ones_like(p)
    adam.step()
    actual = sum(t.numel()*t.element_size() for t in adam.state[p].values() if torch.is_tensor(t))
    assert actual == vp._state_inventory(factors, "adamw", {"amsgrad": True}, factor_itemsize=2)

    fp = SimpleNamespace(trainable_dtype="fp32")
    bf = SimpleNamespace(trainable_dtype="bf16")
    shapes = [(1536, 6144)]*8
    from fizgig.training.optimizers import _CATALOG
    for opt in _CATALOG:
        old, _ = vp.extra_gb(fp, "header", "lora", 32, opt, shapes=shapes, ema=True)
        new, _ = vp.extra_gb(bf, "header", "lora", 32, opt, shapes=shapes, ema=True)
        assert new >= old - 1e-12, opt


def test_minimax_optimizer_budget_uses_header_shapes_and_preserves_legacy_floor(tmp_path):
    from fizgig.minimax import common as mm
    from fizgig.families.registry import get
    from fizgig.families import vram_plan as vp
    import json
    import struct
    p = tmp_path/"h3.safetensors"
    header = {
        "blocks.0.attn.qkv_proj.weight": {"dtype":"BF16", "shape":[1536,6144]},
        "blocks.0.mlp.fc1.weight": {"dtype":"BF16", "shape":[16384,6144]},
        "blocks.0.norm.weight": {"dtype":"BF16", "shape":[6144]},
        "token_refiner.blocks.0.attn.qkv_proj.weight": {"dtype":"BF16", "shape":[1536,6144]},
    }
    blob = json.dumps(header).encode()
    p.write_bytes(struct.pack("<Q",len(blob))+blob)
    pats = [x for x in mm.DEFAULT_INCLUDE_PATTERNS if "token_refiner" not in x]
    shapes = [shape for _, shape in mm.adapter_target_inventory(str(p), pats)]
    assert shapes == [(1536,6144),(16384,6144)]
    rank = 32
    params = rank*sum(o+i for o,i in shapes)
    assert mm.adapter_param_count(str(p), pats, network_dim=rank) == params
    assert len(mm.adapter_target_inventory(str(p), mm.DEFAULT_INCLUDE_PATTERNS)) == 3
    desc = get("minimax")
    from fizgig.training.optimizers import _CATALOG
    for opt in _CATALOG:
        c = vp.optimizer_components(desc, shapes, rank, opt)
        budget = mm.lora_optimizer_budget_gb(desc, shapes, rank, opt)
        explicit = sum(c[k] for k in ("weights_gib","state_gib","workspace_gib","compile_gib"))*2**30/1e9
        assert budget >= mm.adapter_vram_gb(params, opt)
        assert budget >= explicit - 1e-12
    assert mm.lora_optimizer_budget_gb(desc, shapes, rank, "soap", "max_precond_dim=8192") > mm.lora_optimizer_budget_gb(desc, shapes, rank, "soap", "max_precond_dim=64")


def test_minimax_reference_respects_pinned_swap(monkeypatch):
    from fizgig.minimax import common as mm
    from fizgig.minimax.driver import MiniMaxDriver
    from fizgig.families.registry import get
    from fizgig.utils import device
    from fizgig.families import quant
    desc = get("minimax")
    driver = SimpleNamespace(description=desc, options={},
                             optimizer_target_inventory=lambda _: [("blocks.0.attn.qkv_proj",(1536,6144))])
    monkeypatch.setattr(device,"plannable_free_vram",lambda: 12.)
    monkeypatch.setattr(mm,"is_pruned_checkpoint",lambda _: True)
    monkeypatch.setattr(mm,"int8_loadable",lambda _: True)
    monkeypatch.setattr(mm,"adapter_param_count",lambda *args, **kwargs: 32*(1536+6144))
    monkeypatch.setattr(quant,"card_gb",lambda: 12.)
    def should_not_plan(*args, **kwargs):
        raise AssertionError("pinned settings must not invoke Auto")
    monkeypatch.setattr(mm,"plan_vram",should_not_plan)
    run = {"dit_path":"header","network_type":"lora","network_dim":32,"optimizer_type":"muon_me"}
    for precision in ("int8","nf4","hqq"):
        for swap in (0,12,26):
            result = MiniMaxDriver._plan(driver,precision,swap,run,1.,1.,1,quiet=True,preview=True)
            assert result["precision"] == precision and result["swap"] == swap
            assert result["reference_only"] and result["fits"] is None


def test_preview_configuration_cache_and_history_keys(tmp_path):
    from fizgig.families.registry import get
    from fizgig.families import form
    from fizgig.web import batch_plan as bp
    desc = get("krea2")
    raw = tmp_path/"raw.safetensors"
    raw.touch()
    files = {"krea2_raw_dit":str(raw)}
    labels = {**launch.PRECISION_LABELS, **desc.precision_labels}
    values = {**form.DEFAULTS, "FAMILY_PRECISION":labels["int8"], "NETWORK_DIM":"32",
              "NETWORK_ALPHA":"32", "DATASET_MEGAPIXELS":"1.0", "BATCH_SIZE":"1",
              "FAMILY_FT":False, "FAMILY_SLIDER":False, "FAMILY_KIND":"standard",
              "GRADIENT_ACCUMULATION":"1", "keep_checkpointing":False, "COMPILE_BLOCKS":"auto",
              "OPTIMIZER_TYPE":"muon_me", "OPTIMIZER_ARGS":"", "BLOCKS_SWAP":"Auto"}
    def cache(v):
        req = bp.request(desc,v,preview=True)
        run = bp.run_for(desc,v,files)
        assert req and run
        return bp._cache_key("preview",desc,req,run,{},0)
    base = cache(values)
    for change in ({"OPTIMIZER_TYPE":"adamw"}, {"NETWORK_DIM":"64"},
                   {"OPTIMIZER_ARGS":"chunk_memory_mib=64"}, {"DATASET_MEGAPIXELS":"0.75"},
                   {"BATCH_SIZE":"2"}, {"FAMILY_PRECISION":"Auto"}, {"BLOCKS_SWAP":"26"},
                   {"GRADIENT_ACCUMULATION":"4"}, {"keep_checkpointing":True}, {"COMPILE_BLOCKS":"off"}):
        assert cache({**values,**change}) != base, change
    run = bp.run_for(desc,values,files)
    def history(r):
        return vram_plan.recipe_key(desc.key,"int8",r,[],megapixels=1.,pictures=1)
    default = {**run,"gradient_checkpointing":"auto","gradient_accumulation_steps":1,"compile_blocks":"auto"}
    legacy = {k:v for k,v in default.items() if k not in ("gradient_checkpointing","gradient_accumulation_steps","compile_blocks")}
    assert history(default) == history(legacy)
    for change in ({"gradient_checkpointing":True},{"gradient_accumulation_steps":4},{"compile_blocks":"off"}):
        assert history({**default,**change}) != history(default), change

def test_rotation_reference_diagnostics_preserve_layout():
    from fizgig.krea2.rotation import plan_component_windows
    kwargs = dict(span=range(8), n_blocks=8, comp_gb={"attn":0.5,"mlp":0.75},
                  overhead_gb=8., trunk_gb_per_block=0.5, slots_gb=1.)
    for budget in (1., 7., 10., 15., 30.):
        for cap in (0, 1):
            details = {}
            expected = plan_component_windows(budget, max_parts=cap, **kwargs)
            actual = plan_component_windows(budget, max_parts=cap, details=details, **kwargs)
            assert actual == expected
            assert details["planned"] == bool(actual[0])
            assert details["window_count"] == len(actual[0] or ())
            assert details["window_cost_gb"] > 0
            if actual[0]:
                assert details["window_peak_gb"] <= budget + 1e-9


def test_finetune_reference_from_header_and_optimizer(tmp_path):
    from types import SimpleNamespace
    from fizgig.families.ft import FTSpec
    from fizgig.web import batch_plan as bp
    import math
    p = tmp_path/"ft.safetensors"
    save_file({f"blocks.{i}.{name}.weight": torch.zeros((32,64),dtype=torch.bfloat16)
               for i in range(4) for name in ("attn","mlp")}, str(p))
    spec = FTSpec(components=("attn","mlp"), overhead_gb=6., trunk_gb_per_block=.1)
    driver = SimpleNamespace(ft_spec=lambda _: spec)
    desc = SimpleNamespace(key="synthetic", batch_gb=(.2,.1))
    run = {"dit_path":str(p),"finetune":True,"ft_optimizer":"adamw","ft_max_parts":1,"margin_gb":.3}
    got = bp.finetune_preview(desc,driver,run,.25,1,24.,24.)
    assert got["reference_only"] and got["fits"] is None
    assert got["ft_window_count"] == 2
    assert math.isclose(got["ft_window_weights_gib"], 4*32*64*2/2**30)
    assert math.isclose(got["ft_state_gib"],2*got["ft_window_weights_gib"])
    assert math.isclose(sum(v for _,v in got["breakdown"]),got["total_gb"])
    more = bp.finetune_preview(desc,driver,{**run,"ft_held_grads":True},.25,2,24.,24.)
    assert more["total_gb"] > got["total_gb"]
    low = bp.finetune_preview(desc,driver,run,.25,1,1.,12.)
    assert low["ft_window_count"] == 0 and low["fits"] is None
    assert low["total_gb"] > low["free_gb"]


def test_video_reference_frame_grids_and_clip_budget(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from fizgig.families.registry import get
    from fizgig.web import batch_plan as bp
    from fizgig.minimax.rotation_ft import ft_clip_activation_gb
    from fizgig.families import launch
    (tmp_path/"clip.mp4").write_bytes(b"video")
    values = {"image_folder":str(tmp_path),"CLIP_MEGAPIXELS":"0.25"}
    h3 = bp.video_reference(get("minimax"),values)
    vimoo = bp.video_reference(get("vimoo"),values)
    assert (h3["pixel_frames"],h3["latent_frames"],h3["spatial_mp"]) == (124,37,.25)
    assert (vimoo["pixel_frames"],vimoo["latent_frames"],vimoo["spatial_mp"]) == (241,61,.25)
    from fizgig.families import clips
    spec = get("minimax").clip_spec
    monkeypatch.setattr(clips, "probe", lambda path, **kw: {"duration":22/spec.fps,"fps":spec.fps})
    short = bp.resolve_video_reference(get("minimax"),h3)
    assert short["pixel_frames"] == 22 and short["latent_frames"] == 7
    (tmp_path/"clip.mp4").write_bytes(b"replacement clip")
    assert bp.video_reference(get("minimax"),values)["dataset_revision"] != h3["dataset_revision"]
    assert bp.video_reference(get("minimax"),{**values,"CLIP_MEGAPIXELS":"nan"}) == {"invalid":True}
    run = {"dit_path":"header","finetune":True,"ft_optimizer":"adafactor","ft_max_parts":1}
    desc = get("minimax")
    got = bp.finetune_preview(desc,SimpleNamespace(),{**run,"video_reference":h3},.25,1,24.,24.)
    act, frag = ft_clip_activation_gb(37,.25)
    assert got["reference_only"] and got["fits"] is None
    assert abs(got["ft_clip_activation_gib"] - act*1e9/2**30) < 1e-9
    assert abs(got["margin_gb"] - (1.5+frag)*1e9/2**30) < 1e-9
    (tmp_path/"clip.mp4").unlink()
    assert bp.video_reference(desc,values) is None



def test_rotation_note_uses_graph_result(tmp_path):
    from fizgig.web import ft_plan
    from fizgig.families.registry import get
    values = {"FAMILY_FT_ROTATIONS":3,"FAMILY_FT_ROTATE_EVERY":2,"FAMILY_FT_SAVE_EVERY":1}
    note, pending = ft_plan.line(get("anima"),values,str(tmp_path/"model"),result={"pending":True})
    assert pending
    note, pending = ft_plan.line(get("anima"),values,str(tmp_path/"model"),
                                 result={"ft_window_count":4,"ft_streamed":True,"free_gb":12.})
    assert not pending and "4 window(s)" in note and "24 epochs" in note and "8, 16, 24" in note


def test_local_memory_calibration_keeps_partial_and_other_recipes_separate(tmp_path):
    from fizgig.families import memory_calibration as mc
    model = tmp_path/"model.safetensors"
    model.write_bytes(b"header")
    root = tmp_path/"observations"
    run = {"dit_path":str(model), "finetune":True,"ft_fused":True}
    result = {"ft_windows":[["attn"],["mlp"]],"ft_optimizer":"adafactor","peak_gb":9.}
    hw = {"gpu":"synthetic","bytes":16*2**30,"torch":"test"}
    recipe = mc.profile("anima",run,result,.25,1,hw)
    mc.record(recipe,"a",predicted=9.,measured=10.,complete=False,path=root)
    assert not mc.matching(recipe,path=root)
    mc.record(recipe,"a",predicted=9.,measured=11.,preview=12.,complete=True,path=root)
    assert len(mc.matching(recipe,path=root)) == 1
    mc.annotate(result,recipe,path=root)
    assert result["local_calibration"]["training_reserved_gib"] == 11.
    assert result["local_calibration"]["reference_delta_gib"] == 2.
    assert result["peak_gb"] == 9.  # advice only, no invented fit or layout change
    assert not mc.matching(mc.profile("anima",run,result,.25,2,hw),path=root)
    assert not mc.matching(mc.profile("anima",run,result,.25,1,{**hw,"gpu":"other"}),path=root)
    model.write_bytes(b"changed")
    assert not mc.matching(mc.profile("anima",run,result,.25,1,hw),path=root)


def test_h3_rotation_accounts_for_held_gradients_and_state():
    from fizgig.minimax.rotation_ft import plan_h3_ft_windows
    base, extra = {}, {}
    args = dict(n_blocks=50, max_parts=1)
    a = plan_h3_ft_windows(35., **args, details=base)
    b = plan_h3_ft_windows(35., **args, details=extra, held_grads=True, state_factor=2.)
    assert a[0] and b[0]
    assert len(b[0]) >= len(a[0])
    assert extra["window_peak_gb"] <= 35.
    from fizgig.web import batch_plan as bp
    from fizgig.families.registry import get
    from types import SimpleNamespace
    r = bp.finetune_preview(get("minimax"),SimpleNamespace(),
        {"dit_path":"header","finetune":True,"ft_optimizer":"adamw","ft_held_grads":True},.25,1,48.,48.)
    assert r["ft_optimizer"] == "adamw"
    assert r["ft_state_gib"] == 2*r["ft_window_weights_gib"]


def test_clip_metadata_incremental_and_replaced_files(tmp_path):
    from fizgig.families.clip_metadata import read_many
    from fizgig.web.batch_plan import _file_revision
    paths = [str(tmp_path / f"{i}.mp4") for i in range(40)]
    from pathlib import Path
    for p in paths:
        Path(p).write_bytes(b"clip")
    calls = []
    def probe(p, **kw):
        calls.append(p)
        return {"duration":1., "fps":24.}
    kw = dict(cache_path=str(tmp_path/"clip.sqlite"), max_new=32)
    assert len(read_many(paths,_file_revision,probe,**kw)) == 32
    assert len(read_many(paths,_file_revision,probe,**kw)) == 40
    assert len(calls) == 40
    Path(paths[0]).write_bytes(b"replacement")
    assert len(read_many(paths,_file_revision,probe,**kw)) == 40
    assert calls[-1] == paths[0] and len(calls) == 41


def test_local_calibration_does_not_mix_resolved_runtime(tmp_path):
    from fizgig.families import memory_calibration as mc
    recipe = {"v":mc.VERSION, "test":1}
    mc.record(recipe,"one",predicted=8.,measured=9.,complete=True,runtime={"checkpointing":True},
              phases={"preview":10.},path=tmp_path)
    mc.record(recipe,"two",predicted=8.,measured=12.,complete=True,runtime={"checkpointing":False},
              phases={"validation":13.},path=tmp_path)
    result = mc.annotate({"peak_gb":8.},recipe,path=tmp_path)["local_calibration"]
    assert "training_reserved_gib" not in result and len(result["variants"]) == 2
    assert {x["training_reserved_gib"] for x in result["variants"]} == {9.,12.}


def test_video_inventory_form_and_planner_match_secondary_subject(tmp_path):
    from fizgig.families import form, launch
    from fizgig.families.registry import get
    from fizgig.web import batch_plan as bp
    desc = get("minimax")
    primary, secondary = tmp_path/"primary", tmp_path/"secondary"
    primary.mkdir(); secondary.mkdir()
    (secondary/"clip.mp4").write_bytes(b"clip")
    values = {**form.DEFAULTS, "FAMILY_MULTICONCEPT":True,
              "FAMILY_CONCEPT_DIR":str(secondary), "FAMILY_CONCEPT_COUNT":"2 subjects",
              "CLIP_MEGAPIXELS":"0.25"}
    state = form.state(desc, values, str(primary))
    assert "CLIP_MEGAPIXELS" not in state["hidden"]
    folders = launch.form_dataset_folders(desc,{**values,"image_folder":str(primary)})
    assert str(secondary) in folders
    ref = bp.video_reference(desc,{**values,"image_folder":str(primary)})
    assert ref["clip_count"] == 1 and str(secondary) in ref["folders"]


def test_local_memory_calibration_malformed_fields_preserve_valid_records(tmp_path):
    import json
    from fizgig.families import memory_calibration as mc
    profile = {"family": "minimax", "v": 2}
    for name, row in (
        ("valid", {"resolved": {"streaming": "resident"}, "phase_peaks_gib": {"training": 8.0}}),
        ("null_phase", {"resolved": {"streaming": "resident"}, "phase_peaks_gib": None}),
        ("bad_runtime", {"resolved": ["wrong"], "phase_peaks_gib": {"training": 99.0}}),
    ):
        (tmp_path / (name + ".json")).write_text(json.dumps({
            "profile": profile, "complete": True, "training_reserved_gib": 8.0, **row
        }), encoding="utf-8")
    result = mc.annotate({"peak_gb": 9.0}, profile, path=tmp_path)
    info = result["local_calibration"]
    assert info["runs"] == 2
    assert info["variants"][0]["phase_peaks_gib"] == {"training": 8.0}


def test_large_active_clip_metadata_converges_without_eviction(monkeypatch, tmp_path):
    import sqlite3
    from fizgig.families import clip_metadata as cm
    monkeypatch.setattr(cm, "MAX_ROWS", 50)
    paths = [str(tmp_path / f"{i}.mp4") for i in range(83)]
    calls = []
    def probe(path, **kw):
        calls.append(path)
        return {"duration": 1., "fps": 24.}
    kw = dict(cache_path=str(tmp_path/"large.sqlite"), max_new=32)
    revision = lambda p: (p, 1)
    assert len(cm.read_many(paths, revision, probe, **kw)) == 32
    assert len(cm.read_many(paths, revision, probe, **kw)) == 64
    assert len(cm.read_many(paths, revision, probe, **kw)) == 83
    assert len(cm.read_many(paths, revision, probe, **kw)) == 83
    assert len(calls) == 83
    with sqlite3.connect(kw["cache_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM metadata").fetchone()[0] == 83
    small = paths[:20]
    assert len(cm.read_many(small, revision, probe, **kw)) == 20
    with sqlite3.connect(kw["cache_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM metadata").fetchone()[0] == 50


def test_incomplete_video_inventory_never_shortens_estimate(monkeypatch, tmp_path):
    from fizgig.web import batch_plan as bp
    from fizgig.families import clips
    from fizgig.families.registry import get
    desc = get("minimax")
    good = tmp_path/"good"
    good.mkdir()
    (good/"clip.mp4").write_bytes(b"clip")
    missing = tmp_path/"unavailable"
    monkeypatch.setattr(bp,"video_folders",lambda *a: [str(good),str(missing)])
    ref = bp.video_reference(desc,{"CLIP_MEGAPIXELS":"0.25"})
    assert ref["inventory_complete"] is False
    assert ref["clip_count"] == 1
    def unexpected(*args,**kwargs):
        raise AssertionError("Incomplete inventory must not probe a shorter estimate")
    monkeypatch.setattr(clips,"probe",unexpected)
    assert bp.resolve_video_reference(desc,ref)["pixel_frames"] == desc.clip_spec.max_frames


def test_clip_metadata_alternating_large_inventories_converge(monkeypatch, tmp_path):
    import sqlite3
    from fizgig.families import clip_metadata as cm
    monkeypatch.setattr(cm, "MAX_ROWS", 50)
    a = [str(tmp_path / f"a{i}.mp4") for i in range(83)]
    b = [str(tmp_path / f"b{i}.mp4") for i in range(83)]
    c = [str(tmp_path / f"c{i}.mp4") for i in range(83)]
    calls = []
    def probe(path, **kw):
        calls.append(path)
        return {"duration": 1., "fps": 24.}
    kw = dict(cache_path=str(tmp_path / "alternate.sqlite"), max_new=32)
    revision = lambda p: (p, 1)
    for count in (32, 64, 83, 83):
        assert len(cm.read_many(a, revision, probe, **kw)) == count
        assert len(cm.read_many(b, revision, probe, **kw)) == count
    assert len(calls) == 166
    assert len(cm.read_many(c, revision, probe, **kw)) == 32
    with sqlite3.connect(kw["cache_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM working_sets").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM metadata").fetchone()[0] == 115


def _portable_anima_recipe():
    return dict(portable_reference_ordinary=True, network_type="lora",
                network_dim=32, network_alpha="32", gradient_accumulation_steps=1,
                ema_decay=.98, preview_mp=1.048576, optimizer_type="puresoap",
                optimizer_args="max_precond_dim=1536 precondition_frequency=10 weight_decay=0.01",
                gradient_checkpointing="auto", compile_blocks="auto")


def test_memory_preview_portable_anima_reference_is_recipe_scoped():
    from fizgig.families import portable_memory as pm
    import math
    run = _portable_anima_recipe()
    def ref(**changes):
        args = dict(family="anima", precision="bf16", swap=12, run=run,
                    megapixels=.984064, pictures=3, previews=True,
                    card_gb=16., free_gb=15., margin_gb=.3)
        return pm.reference(**{**args, **changes})
    got = ref()
    assert got["advisory_only"] and got["source_device_peak_gib"] == 10.5
    assert got["source_reserved_peak_gib"] == 7.303
    assert math.isclose(got["target_allocator_headroom_gib"], 15.-.3-7.303)
    assert math.isclose(got["target_allocator_plus_existing_gib"], 1.+7.303)
    assert ref(card_gb=8., free_gb=7.)["target_allocator_headroom_gib"] < 0
    assert ref(free_gb=None)["target_allocator_headroom_gib"] is None
    assert ref(free_gb=17.)["target_allocator_headroom_gib"] is None
    for changes in (dict(family="sdxl"), dict(precision="int8"), dict(swap=13),
                    dict(swap=-1), dict(pictures=2), dict(megapixels=1.2), dict(previews=False)):
        assert ref(**changes) is None
    for changes in (dict(network_dim=64), dict(network_alpha=16), dict(auto_batch=True),
                    dict(optimizer_type="muon"), dict(optimizer_args="max_precond_dim=512"),
                    dict(optimizer_args="max_precond_dim=bad"), dict(compile_blocks="off"),
                    dict(context_lora_path="other"), dict(gradient_checkpointing=True)):
        assert ref(run={**run, **changes}) is None


def test_memory_preview_portable_anima_does_not_change_launch_budget(monkeypatch):
    from fizgig.families import vram_plan
    monkeypatch.setattr(vram_plan, "linear_shapes", lambda path: [(3072, 1536)])
    desc = SimpleNamespace(key="anima", train_memory={"bf16": (((.25, 8.), (1., 12.)), .1)},
                           train_memory_small={}, precisions=("bf16",), auto_precisions=(),
                           batch_gb=(0., 0.), display_name="Anima")
    driver = SimpleNamespace(max_blocks_to_swap=lambda: 26, precision_problem=lambda p,path: None)
    run = {**_portable_anima_recipe(), "dit_path":"mock"}
    def plan(run):
        return vram_plan.shared_plan(desc, driver, "bf16", 12, run=run,
            megapixels=.984064, pictures=3, previews=True, free_gb=15.,
            card_gb=16., margin_gb=.3, use_history=False)
    measured = plan(run)
    normal = plan({**run,"portable_reference_ordinary":False})
    assert measured["portable_memory_reference"]["advisory_only"]
    assert normal["portable_memory_reference"] is None
    for key in ("peak_gb","total_gb","fits","swap","precision","breakdown"):
        assert measured[key] == normal[key], key


def test_memory_preview_local_still_lora_observations(tmp_path):
    from fizgig.families import memory_calibration as mc
    model = tmp_path/"model.safetensors"
    model.write_bytes(b"header")
    root = tmp_path/"observations"
    run = {**_portable_anima_recipe(), "dit_path":str(model), "previews":True}
    result = {"precision":"bf16","swap":12,"peak_gb":10.}
    hw = {"gpu":"synthetic","bytes":16*2**30,"torch":"test"}
    profile = mc.profile("anima",run,result,.984064,3,hw)
    assert profile["still_lora"]
    assert profile == mc.profile("anima",{**run,"network_alpha":32.},result,.984064,3,hw)
    assert mc.profile("sdxl",run,result,.984064,3,hw)["still_lora"]
    assert mc.profile("krea2",run,result,.984064,3,hw) is None
    assert mc.profile("anima",{**run,"context_lora_path":"other"},result,.984064,3,hw) is None
    runtime = {"resolved_swap":12,"checkpointing":True,"compile":False}
    mc.record(profile,"a",predicted=10.,measured=7.,complete=False,runtime=runtime,path=root)
    assert not mc.matching(profile,path=root)
    mc.record(profile,"a",predicted=10.,measured=7.303,complete=True,runtime=runtime,path=root)
    mc.annotate(result,profile,path=root)
    assert result["local_calibration"]["training_reserved_gib"] == 7.303
    assert result["peak_gb"] == 10.
    for changed in (mc.profile("anima",run,{**result,"swap":13},.984064,3,hw),
                    mc.profile("anima",run,result,1.2,3,hw),
                    mc.profile("anima",run,result,.984064,3,{**hw,"gpu":"other"})):
        assert not mc.matching(changed,path=root)
    mc.record(profile,"b",predicted=10.,measured=8.,complete=True,
              runtime={**runtime,"compile":True},path=root)
    fresh = {"precision":"bf16","swap":12,"peak_gb":10.}
    mc.annotate(fresh,profile,path=root)
    assert len(fresh["local_calibration"]["variants"]) == 2
    assert "training_reserved_gib" not in fresh["local_calibration"]


def test_replay_memory_history_includes_layout_and_preview_area():
    from fizgig.families import vram_plan as p
    run = dict(network_type="lora", optimizer_type="puresoap", network_dim=32, global_replay=True)
    def key(swap, area):
        return p.recipe_key("krea2", "refined_int4", {**run, "preview_mp":area}, [], megapixels=1., pictures=1, swap=swap)
    assert len({key(24,.589824), key(26,.589824), key(24,1.048576)}) == 3



def test_krea2_standard_history_is_layout_and_preview_scoped():
    run = dict(network_type="lora", optimizer_type="polaris_me", network_dim=32)
    def key(swap, preview, area):
        return vram_plan.recipe_key("krea2", "int8", {**run, "previews": preview, "preview_mp": area},
                                    [], megapixels=.984064, pictures=1, swap=swap)
    assert len({key(24, True, 1.), key(26, True, 1.), key(26, False, 1.), key(26, True, .5)}) == 4


def test_stage_and_partial_history_cannot_raise_ordinary_estimate(tmp_path):
    h = str(tmp_path / "history.json")
    run = dict(network_type="lora", optimizer_type="polaris_me", network_dim=32)
    k = vram_plan.recipe_key("krea2", "int8", run, [], megapixels=.984064, pictures=1, swap=26)
    info = dict(training_reference_gib=9.448274415096808, card=12., gpu="RTX 4070 Ti")
    vram_plan.record(k, "partial", 9.448, 10.775, path=h, info={**info, "advisory_only": True})
    vram_plan.record(vram_plan.stage_history_key(k, 1), "stage1", 9.448, 10.775, path=h,
                     info={**info, "advisory_only": True, "stage_nominal_mp": 1., "allocated_peak_gib": 9.})
    assert vram_plan.learned(k, path=h)[0] == 0.
    obs = vram_plan.history_observation(k, path=h, card_gb=12., gpu="RTX 4070 Ti")
    assert obs["ordinary"]["reference_delta_gib"] == pytest.approx(1.326725584903192)
    assert obs["staged"][0]["reserved_peak_gib"] == 10.775
    assert obs["staged"][0]["allocated_peak_gib"] == 9.
    vram_plan.record(k, "complete", 9.448, 8., path=h, info=info)
    assert vram_plan.learned(k, path=h, allow_lower=True)[0] == 0.
    vram_plan.record(k, "complete", 9.448, 10.775, path=h, info=info)
    assert vram_plan.learned(k, path=h)[0] == pytest.approx(1.326725584903192)


def test_auto_swap_respects_exact_layout_history():
    desc = SimpleNamespace(train_memory={"int8": (((.25, 12.), (1., 12.)), .5)},
                           precisions=("int8",), auto_precisions=(), batch_gb=(0., 0.),
                           display_name="test", train_memory_small={})
    drv = SimpleNamespace(max_blocks_to_swap=lambda: 6)
    # 2 swaps ordinarily fit at 11 GiB; history on that exact layout makes
    # 3 the first fit. The correction must not be applied to 3 as well.
    assert quant.plan(desc, drv, "int8", -1, free_gb=11., margin_gb=0.)[1] == 2
    assert quant.plan(desc, drv, "int8", -1, free_gb=11., margin_gb=0.,
                      layout_extra_gb={("int8", 2): 1.327})[1] == 3



def test_stage_memory_history_separates_actual_stage_recipes_and_negative_evidence(tmp_path):
    h = str(tmp_path / "history.json")
    k = vram_plan.recipe_key("krea2", "int8", dict(network_type="lora", optimizer_type="polaris_me"),
                             [], megapixels=.984064, pictures=1, swap=26)
    info = dict(training_reference_gib=9.448274415096808, card=12., gpu="RTX 4070 Ti")
    legacy = "krea2|int8|lora|polaris_me|9ec4a615c8af6d3b02a505d4"
    vram_plan.record(legacy, "Bubblewolf_Krea2_v1", 9.448, 10.775, path=h, info=info)
    assert vram_plan.learned(k, path=h)[0] == 0.
    assert legacy in vram_plan._read(h)
    for nominal, peak in ((.5, 9.), (.25, 8.)):
        stage = vram_plan.stage_history_key(k, 2, nominal_mp=nominal, optimizer="puresoap", rank=8)
        vram_plan.record(stage, "run", 9.448, peak, path=h, info={
            **info, "stage_nominal_mp": nominal, "mp": .984064,
            "observed_min_mp": nominal, "advisory_only": True})
    vram_plan.record(k, "ordinary", 9.448, 8., path=h, info=info)
    obs = vram_plan.history_observation(k, path=h)
    assert len(obs["staged"]) == 2
    assert {s["nominal_mp"] for s in obs["staged"]} == {.25, .5}
    assert all(s["observed_max_mp"] == .984064 for s in obs["staged"])
    assert obs["ordinary"]["reference_delta_gib"] < 0.
    assert vram_plan.learned(k, path=h)[0] == 0.
