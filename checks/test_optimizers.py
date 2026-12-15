"""Prodigy and Muon optimizer support: catalog availability, vendored fallbacks, d * lr reporting, owns_its_rate,
UI form state forcing/unlocking (Prodigy locks LEARNING_RATE='1.0' and disables Adaptive LR; Muon keeps standard LR
and Adaptive LR while auto-filling RMS-matched args; clean reset on optimizer transitions), and launch plan."""

import builtins
import logging
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from fizgig.families import form, launch, registry  # noqa: E402
from fizgig.training.muon import Muon as FallbackMuon  # noqa: E402
from fizgig.training.optimizers import (  # noqa: E402
    MUON_DEFAULT_ARGS,
    PRODIGY_DEFAULT_ARGS,
    available_optimizers,
    create_optimizer,
    optimizer_lr,
    owns_its_rate,
    parse_optimizer_args,
    strip_muon_args,
    strip_prodigy_args,
)
from fizgig.training.prodigy import Prodigy as VendoredProdigy  # noqa: E402

NEW = ("prodigy", "muon", "automagic4")


def test_new_optimizers_listed():
    import importlib.util
    opts = available_optimizers()
    # adamw8bit needs bitsandbytes, which the public CPU checks don't install (it's listed only where it loads)
    want = NEW + ("automagic3", "adamw") + (("adamw8bit",) if importlib.util.find_spec("bitsandbytes") else ())
    for name in want:
        assert name in opts


def test_ui_lists_installed_optimizers_without_importing_native_packages(monkeypatch, tmp_path):
    # A package can exist even when importing its native library is expensive or
    # broken. Building all families' forms must never execute its __init__.
    package = tmp_path / "bitsandbytes"
    package.mkdir()
    marker = tmp_path / "imported"
    (package / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "raise RuntimeError('native runtime loaded')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "bitsandbytes", raising=False)
    for desc in registry.training_families():
        form.form(desc)
    assert "adamw8bit" in form._optimizers()
    assert "bitsandbytes" not in sys.modules
    assert not marker.exists()


def test_ui_omits_missing_dependencies_and_keeps_builtin_optimizers(monkeypatch):
    from fizgig.training import optimizers
    monkeypatch.setattr(optimizers.importlib.util, "find_spec", lambda name: None)
    opts = form._optimizers()
    assert "adamw8bit" not in opts and "adafactor" not in opts
    assert all(name in opts for name in (*NEW, "adamw", "automagic3"))


def test_runtime_discovery_still_probes_native_imports(monkeypatch):
    from fizgig.training import optimizers
    calls = []

    def load(name):
        calls.append(name)
        if name == "bitsandbytes":
            raise ImportError("no usable GPU binary")

    monkeypatch.setattr(optimizers.importlib, "import_module", load)
    opts = available_optimizers()
    assert "bitsandbytes" in calls and "transformers" in calls
    assert "adamw8bit" not in opts and "adafactor" in opts


# presets that pick a new optimizer by decision (Peter, 6 Nov 2026 - Muon's source-matching detail)
CHOSEN = {k: "muon" for k in ("qwen_image21", "krea2", "moss_image", "vimoo", "zimage", "zimage_base",
                                    "klein", "sdxl", "flux3", "anima", "anima_29b", "fibo2")}
from fizgig.training.step_log import StepLog, read as read_steplog  # noqa: E402

# single presets chosen on a new optimizer (Peter, 12 Nov 2026: H3 Image Standard on Automagic v4 at its 2.5e-4 ceiling)
PRESET_CHOSEN = {("minimax_image", "✨ MiniMax H3 Image Standard (rank 32, full model)"): "automagic4"}

def test_prodigy_and_muon_in_available_optimizers():
    opts = available_optimizers()
    assert "prodigy" in opts
    assert "muon" in opts
    assert "automagic3" in opts
    assert "adamw" in opts


def test_parse_optimizer_args_types_and_booleans():
    parsed = parse_optimizer_args(
        "weight_decay=0.01 betas=0.9,0.99 decouple=True safeguard_warmup=true "
        "use_bias_correction=false d_coef=1.5 adjust_lr_fn=match_rms_adamw"
    )
    assert parsed == {
        "weight_decay": 0.01,
        "betas": (0.9, 0.99),
        "decouple": True,
        "safeguard_warmup": True,
        "use_bias_correction": False,
        "d_coef": 1.5,
        "adjust_lr_fn": "match_rms_adamw",
    }


def test_strip_prodigy_and_muon_args():
    assert strip_prodigy_args(PRODIGY_DEFAULT_ARGS) == ""
    assert strip_prodigy_args("decouple=True weight_decay=0.01 d_coef=0.5 safeguard_warmup=True") == ""
    assert strip_prodigy_args("d_coef=2.0 slice_p=11 betas=0.9,0.99") == "betas=0.9,0.99"
    assert strip_prodigy_args("weight_decay=0.01") == "weight_decay=0.01"
    assert strip_prodigy_args("") == ""

    assert strip_muon_args(MUON_DEFAULT_ARGS) == ""
    assert strip_muon_args("adjust_lr_fn=match_rms_adamw weight_decay=0.02 momentum=0.9 ns_steps=5") == ""
    assert strip_muon_args("momentum=0.9 betas=0.9,0.99") == "betas=0.9,0.99"
    assert strip_muon_args("weight_decay=0.01") == "weight_decay=0.01"
    assert strip_muon_args("") == ""

def test_no_preset_picks_a_new_optimizer():
    """No preset picks a new optimizer, except the families in CHOSEN, whose presets all use their chosen one with
    its default arguments. A Fine-tune preset trains with Adafactor (#312)."""
    for desc in registry.training_families():
        for name, p in desc.presets or ():
            if name in ("PoLoRA", "PoLoRA (experimental)", "🪄 PoLoRA (experimental)", "🪄 PoLoRA") or str(p.get("OPTIMIZER_TYPE") or "").lower() == "polora":
                continue
            opt = str(p.get("OPTIMIZER_TYPE") or "").lower()
            if p.get("FAMILY_FT"):
                assert opt == "adafactor", (desc.key, name)
            elif (desc.key, name) in PRESET_CHOSEN:
                assert opt == PRESET_CHOSEN[(desc.key, name)], (desc.key, name)
            elif desc.key in CHOSEN:
                assert opt == CHOSEN[desc.key], (desc.key, name)
                if opt == "muon":
                    assert p.get("OPTIMIZER_ARGS") == MUON_DEFAULT_ARGS, (desc.key, name)
            else:
                assert opt not in NEW, (desc.key, name)


def test_prodigy_creation_defaults_and_overrides(caplog):
    p = [nn.Parameter(torch.randn(8, 8))]
    opt, label = create_optimizer("prodigy", p, 1.0)
    assert owns_its_rate(opt)
    g = opt.param_groups[0]
    assert g["lr"] == 1.0
    assert g["decouple"] is True
    assert g["weight_decay"] == pytest.approx(0.01)
    assert g["d_coef"] == pytest.approx(1.0)
    assert g["use_bias_correction"] is True
    assert g["safeguard_warmup"] is True
    assert optimizer_lr(opt) == pytest.approx(1e-6)

    # User overrides in Optimizer Args win over defaults
    p2 = [nn.Parameter(torch.randn(8, 8))]
    opt2, label2 = create_optimizer("prodigy", p2, 1.0, "d_coef=0.5 weight_decay=0.05 slice_p=11 use_bias_correction=False")
    g2 = opt2.param_groups[0]
    assert g2["d_coef"] == pytest.approx(0.5)
    assert g2["weight_decay"] == pytest.approx(0.05)
    assert g2["slice_p"] == 11
    assert g2["use_bias_correction"] is False
    assert "d_coef=0.5" in label2

    # Tiny CLI LR (< 0.1) is promoted to 1.0 with an info log
    p3 = [nn.Parameter(torch.randn(8, 8))]
    with caplog.at_level(logging.INFO):
        opt3, _ = create_optimizer("prodigy", p3, 1e-4)
    assert opt3.param_groups[0]["lr"] == 1.0
    assert "using lr=1.0" in caplog.text


def test_prodigy_vendored_fallback_when_prodigyopt_missing(monkeypatch):
    real_import = builtins.__import__

    def _no_prodigyopt(name, *args, **kwargs):
        if name == "prodigyopt" or name.startswith("prodigyopt."):
            raise ImportError("simulated missing prodigyopt")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "prodigyopt", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_prodigyopt)

    p = [nn.Parameter(torch.randn(8, 8))]
    opt, _ = create_optimizer("prodigy", p, 1.0)
    assert isinstance(opt, VendoredProdigy)
    assert owns_its_rate(opt)
    assert optimizer_lr(opt) == pytest.approx(1e-6)


def test_muon_creation_step_and_fallback():
    torch.manual_seed(7)
    lora_down = nn.Parameter(torch.randn(16, 64))
    lora_up = nn.Parameter(torch.zeros(64, 16))
    opt, label = create_optimizer("muon", [lora_down, lora_up], 1e-4)
    assert not owns_its_rate(opt)
    g = opt.param_groups[0]
    assert g["lr"] == pytest.approx(1e-4)
    assert g["adjust_lr_fn"] == "match_rms_adamw"
    assert g["weight_decay"] == pytest.approx(0.01)
    assert g["momentum"] == pytest.approx(0.95)
    assert g["nesterov"] is True
    assert g["ns_steps"] == 5
    assert optimizer_lr(opt) == pytest.approx(1e-4)

    x = torch.randn(4, 64)
    target = torch.randn(4, 64)
    down_before = lora_down.detach().clone()
    opt.zero_grad()
    loss = (((x @ lora_down.T) @ lora_up.T - target) ** 2).mean()
    loss.backward()
    opt.step()
    assert not torch.equal(lora_down, down_before)
    assert not torch.equal(lora_up, torch.zeros_like(lora_up))

    # Custom Muon args override defaults, and Prodigy keys are stripped cleanly
    p2 = [nn.Parameter(torch.randn(8, 16))]
    with pytest.raises(ValueError, match="duplicate optimizer arg 'weight_decay'"):
        create_optimizer("muon", p2, 2e-4, f"{PRODIGY_DEFAULT_ARGS} weight_decay=0.02")
    legacy = " ".join(t for t in PRODIGY_DEFAULT_ARGS.split() if not t.startswith("weight_decay="))
    opt2, _ = create_optimizer("muon", p2, 2e-4, f"{legacy} momentum=0.9 ns_steps=4 weight_decay=0.02")
    g2 = opt2.param_groups[0]
    assert g2["momentum"] == pytest.approx(0.9)
    assert g2["ns_steps"] == 4
    assert g2["weight_decay"] == pytest.approx(0.02)

    # Non-2D parameter transparently uses FallbackMuon without raising ValueError
    p_conv = [nn.Parameter(torch.randn(8, 4, 3, 3)), nn.Parameter(torch.randn(8))]
    opt_fb, _ = create_optimizer("muon", p_conv, 1e-4)
    assert isinstance(opt_fb, FallbackMuon)
    for t in p_conv:
        t.grad = torch.randn_like(t)
    before_conv = p_conv[0].detach().clone()
    opt_fb.step()
    assert not torch.equal(p_conv[0], before_conv)


def test_automagic4_owns_its_rate():
    opt, _ = create_optimizer("automagic4", [nn.Parameter(torch.randn(8, 8))], 1e-6)
    assert owns_its_rate(opt)


def test_automagic4_max_lr_is_the_optimizers_own_unless_set():
    """No ceiling of Fizgig's: v4 keeps its own max_lr (an overflow guard) unless Optimizer Args sets max_lr=."""
    opt, _ = create_optimizer("automagic4", [nn.Parameter(torch.randn(8, 8))], 1e-6)
    assert opt.param_groups[0]["max_lr"] > 1e-2
    opt, _ = create_optimizer("automagic4", [nn.Parameter(torch.randn(8, 8))], 1e-6, "max_lr=5e-4")
    assert opt.param_groups[0]["max_lr"] == 5e-4


def test_new_optimizers_never_fall_back_to_adamw():
    for name in NEW:
        with pytest.raises(ValueError):
            create_optimizer(name, [nn.Parameter(torch.randn(4, 4))], 1.0, "no_such_arg=1")

def test_prodigy_steps_adapt_d_and_steplog_records_effective_lr(tmp_path):
    torch.manual_seed(42)
    w = nn.Parameter(torch.randn(16, 16))
    target = torch.randn(16, 16)
    opt, _ = create_optimizer("prodigy", [w], 1.0, PRODIGY_DEFAULT_ARGS)
    slog = StepLog(str(tmp_path), "prodigy_run")

    lrs = []
    for step in range(1, 15):
        opt.zero_grad()
        loss = ((w - target) ** 2).mean()
        loss.backward()
        opt.step()
        cur_lr = optimizer_lr(opt)
        lrs.append(cur_lr)
        slog.add(step, 1, loss.item(), cur_lr)
    slog.flush()

    assert lrs[0] == pytest.approx(1e-6)
    assert max(lrs) > 1e-6
    assert max(lrs) < 0.1
    data = read_steplog(slog.path)
    assert len(data["points"]) == 14
    assert all(pt[3] is not None and pt[3] < 0.1 for pt in data["points"])
    assert data["points"][-1][3] == pytest.approx(lrs[-1], rel=1e-3)


def test_unknown_optimizer_at_high_lr_fails_closed(monkeypatch):
    p = [nn.Parameter(torch.randn(4, 4))]
    before = p[0].detach().clone()
    def forbidden(*args, **kwargs):
        pytest.fail("unknown optimizer must never substitute AdamW, even at a clamped rate")
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    with pytest.raises(ValueError, match="could not create nonexistent_optimizer"):
        create_optimizer("nonexistent_optimizer", p, 1.0)
    assert torch.equal(p[0], before)


def test_non_prodigy_and_non_muon_strip_foreign_kwargs():
    p = [nn.Parameter(torch.randn(4, 4))]
    with pytest.raises(ValueError, match="duplicate optimizer arg 'weight_decay'"):
        create_optimizer("adamw", p, 1e-4, f"{PRODIGY_DEFAULT_ARGS} {MUON_DEFAULT_ARGS}")
    foreign = " ".join(t for t in f"{PRODIGY_DEFAULT_ARGS} {MUON_DEFAULT_ARGS}".split()
                       if not t.startswith("weight_decay="))
    opt, label = create_optimizer("adamw", p, 1e-4, f"{foreign} weight_decay=.02 betas=.8,.98")
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(.02)
    assert opt.param_groups[0]["betas"] == (.8, .98)
    assert label.startswith("adamw")
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert not owns_its_rate(opt)

    opt_p, _ = create_optimizer("prodigy", [nn.Parameter(torch.randn(4, 4))], 1.0, MUON_DEFAULT_ARGS)
    assert owns_its_rate(opt_p)


def test_form_state_prodigy_and_muon_transitions(tmp_path):
    krea = registry.get("krea2")
    sdxl = registry.get("sdxl")

    # 1. Selecting prodigy locks LEARNING_RATE="1.0", disables global Adaptive LR, preserves image weights,
    #    and auto-fills PRODIGY_DEFAULT_ARGS
    vals = {
        **form.DEFAULTS,
        "OPTIMIZER_TYPE": "prodigy",
        "LEARNING_RATE": "1e-4",
        "OPTIMIZER_ARGS": "",
        "ADAPTIVE_LR": True,
        "KREA2_PER_IMAGE_LR": True,
        "KREA2_WARMUP_LOOK": True,
    }
    st = form.state(krea, vals)
    assert "LEARNING_RATE" in st["disabled"]
    assert "ADAPTIVE_LR" in st["disabled"]
    assert "KREA2_PER_IMAGE_LR" not in st["disabled"]
    assert "KREA2_WARMUP_LOOK" not in st["disabled"]
    assert "OPTIMIZER_ARGS" not in st["disabled"]
    assert {"ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX"} <= set(st["hidden"])
    assert st["force"]["LEARNING_RATE"] == "1.0"
    assert st["force"]["OPTIMIZER_ARGS"] == PRODIGY_DEFAULT_ARGS
    assert st["force"]["ADAPTIVE_LR"] is False
    assert "KREA2_PER_IMAGE_LR" not in st["force"]
    assert "KREA2_WARMUP_LOOK" not in st["force"]
    assert st["notes"]["OPTIMIZER_TYPE"].endswith("Per-image weighting and look warm-up remain available.")
    st_off = form.state(krea, {**vals, "KREA2_PER_IMAGE_LR": False})   # its own state is left as it is, either way
    assert "KREA2_PER_IMAGE_LR" not in st_off["force"] and "KREA2_PER_IMAGE_LR" not in st_off["disabled"]

    # 2. The server unlocks LEARNING_RATE without silently overwriting it, strips Prodigy args,
    #    auto-fills MUON_DEFAULT_ARGS, and keeps Adaptive LR available
    vals_muon = {**vals, **st["force"], "OPTIMIZER_TYPE": "muon"}
    st_muon = form.state(krea, vals_muon)
    assert "LEARNING_RATE" not in st_muon["disabled"]
    assert "ADAPTIVE_LR" not in st_muon["disabled"]
    assert "OPTIMIZER_ARGS" not in st_muon["disabled"]
    assert "LEARNING_RATE" not in st_muon["force"]
    assert "Caution" in st_muon["notes"]["LEARNING_RATE"]
    assert st_muon["force"]["OPTIMIZER_ARGS"] == MUON_DEFAULT_ARGS
    assert "Newton-Schulz" in st_muon["notes"]["OPTIMIZER_TYPE"]
    assert "match_rms_adamw" in st_muon["notes"]["OPTIMIZER_ARGS"]

    # 3. Switching from muon back to prodigy strips Muon args, locks LR="1.0", and fills PRODIGY_DEFAULT_ARGS
    vals_back_prodigy = {**vals_muon, **st_muon["force"], "LEARNING_RATE": "0.0001", "OPTIMIZER_TYPE": "prodigy"}
    st_back_prodigy = form.state(krea, vals_back_prodigy)
    assert st_back_prodigy["force"]["LEARNING_RATE"] == "1.0"
    assert st_back_prodigy["force"]["OPTIMIZER_ARGS"] == PRODIGY_DEFAULT_ARGS

    # 4. Switching from muon to adamw8bit clears MUON_DEFAULT_ARGS back to ""
    vals_adam = {**vals_muon, **st_muon["force"], "OPTIMIZER_TYPE": "adamw8bit"}
    st_adam = form.state(krea, vals_adam)
    assert st_adam["force"]["OPTIMIZER_ARGS"] == ""

    # 5. Server state warns about the old Prodigy LR and clears incompatible args
    st_sdxl = form.state(sdxl, {**vals, **st["force"], "OPTIMIZER_TYPE": "adamw"})
    assert "LEARNING_RATE" not in st_sdxl["force"]
    assert "Caution" in st_sdxl["notes"]["LEARNING_RATE"]
    assert st_sdxl["force"]["OPTIMIZER_ARGS"] == ""


def test_launch_plan_with_prodigy_and_muon(tmp_path):
    krea = registry.get("krea2")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "a.png").write_bytes(b"x")
    (img_dir / "a.txt").write_text("zwxem a photo", encoding="utf-8")
    models = {}
    for mf in krea.model_files:
        if mf.required or mf.pref_key == krea.training_adapter:
            f = tmp_path / f"{mf.pref_key}.safetensors"
            f.write_bytes(b"0")
            models[mf.pref_key] = str(f)

    # Prodigy plan
    inp_p = form.inputs(
        krea,
        {
            **form.DEFAULTS,
            "LORA_NAME": "test_prodigy",
            "LORA_OUTPUT_DIR": str(tmp_path / "out"),
            "DATASET_CONFIG": str(tmp_path / "dataset.toml"),
            "OPTIMIZER_TYPE": "prodigy",
            "LEARNING_RATE": "1.0",
            "OPTIMIZER_ARGS": "",
            "ADAPTIVE_LR": True,
        },
        models=models,
        python=sys.executable,
        repo_dir=str(tmp_path),
        image_folder=str(img_dir),
        cache_root=str(tmp_path / "cache"),
        samples_dir=str(tmp_path / "out" / "sample"),
    )
    pl_p = launch.plan(krea, inp_p)
    assert pl_p.problems == []
    cmd_p = pl_p.stages[-1].cmd
    assert cmd_p[cmd_p.index("--optimizer_type") + 1] == "prodigy"
    assert cmd_p[cmd_p.index("--learning_rate") + 1] == "1.0"
    assert "--adaptive_lr" not in cmd_p
    assert cmd_p[cmd_p.index("--optimizer_args") + 1] == PRODIGY_DEFAULT_ARGS

    # Muon plan (with stale Prodigy args in OPTIMIZER_ARGS: stripped and replaced with MUON_DEFAULT_ARGS)
    inp_m = form.inputs(
        krea,
        {
            **form.DEFAULTS,
            "LORA_NAME": "test_muon",
            "LORA_OUTPUT_DIR": str(tmp_path / "out2"),
            "DATASET_CONFIG": str(tmp_path / "dataset2.toml"),
            "OPTIMIZER_TYPE": "muon",
            "LEARNING_RATE": "1e-4",
            "OPTIMIZER_ARGS": PRODIGY_DEFAULT_ARGS,
            "ADAPTIVE_LR": False,
        },
        models=models,
        python=sys.executable,
        repo_dir=str(tmp_path),
        image_folder=str(img_dir),
        cache_root=str(tmp_path / "cache"),
        samples_dir=str(tmp_path / "out2" / "sample"),
    )
    pl_m = launch.plan(krea, inp_m)
    assert pl_m.problems == []
    cmd_m = pl_m.stages[-1].cmd
    assert cmd_m[cmd_m.index("--optimizer_type") + 1] == "muon"
    assert cmd_m[cmd_m.index("--learning_rate") + 1] == "0.0001"
    assert cmd_m[cmd_m.index("--optimizer_args") + 1] == MUON_DEFAULT_ARGS


def test_app_js_prodigy_and_muon_switch_and_reset():
    script = r"""
const fs = require("fs");
const code = fs.readFileSync("src/fizgig/web/static/app.js", "utf8");
const start = code.indexOf("const PRODIGY_DEFAULT_ARGS =");
const end = code.indexOf("// a combo row's dropdown:", start);
const snippet = code.slice(start, end);

let synced = [];
const S = {
  values: {OPTIMIZER_TYPE: "adamw8bit", LEARNING_RATE: "1e-4", OPTIMIZER_ARGS: "", ADAPTIVE_LR: true, KREA2_PER_IMAGE_LR: true, KREA2_WARMUP_LOOK: true},
  fam: {form: {presets: [{name: "std", values: {OPTIMIZER_TYPE: "adamw8bit", LEARNING_RATE: 0.0001}}]}}
};
const syncInputs = (keys) => { synced.push(...keys); };
const refreshStateSoon = () => {};
const saveStateSoon = () => {};
const sampleLiveSoon = () => {};
const saveTriggerSoon = () => {};
const ctxIsLiveRun = () => false;   // upstream 9.7: the form is not the live run here
const ctxKind = () => "draft";       // a fresh setup, not a queued or live run
const $ = () => ({value: ""});
// The isolated optimizer handler also references the timestep-map keys in the full page.
const keyStart = code.indexOf("const timestepMapKeys =");
const keyEnd = code.indexOf(";", keyStart) + 1;
if (keyStart < 0 || keyEnd <= keyStart) throw new Error("Missing timestep map keys");
const updateTimestepMap = () => {};
let stagePreviewCalls = 0;
const renderStagePreview = () => { stagePreviewCalls++; };

eval(code.slice(keyStart, keyEnd) + "\n" + snippet + "\nglobalThis.onValue = onValue; globalThis.PRODIGY_DEFAULT_ARGS = PRODIGY_DEFAULT_ARGS; globalThis.MUON_DEFAULT_ARGS = MUON_DEFAULT_ARGS;");

// 1. Switch to prodigy
onValue({key: "OPTIMIZER_TYPE"}, "prodigy");
if (S.values.LEARNING_RATE !== "1.0") throw new Error("Expected LR 1.0, got " + S.values.LEARNING_RATE);
if (S.values.OPTIMIZER_ARGS !== PRODIGY_DEFAULT_ARGS) throw new Error("Expected prodigy args, got " + S.values.OPTIMIZER_ARGS);
if (S.values.ADAPTIVE_LR !== false || S.values.KREA2_WARMUP_LOOK !== true) {
  throw new Error("Expected global adaptive off, look warmup preserved");
}
if (S.values.KREA2_PER_IMAGE_LR !== true) throw new Error("Expected per-image LR left on with prodigy");
if (synced.includes("KREA2_PER_IMAGE_LR")) throw new Error("per-image LR should not be touched by prodigy");

// 2. Switch from prodigy to muon
onValue({key: "OPTIMIZER_TYPE"}, "muon");
if (S.values.LEARNING_RATE !== "1e-4") throw new Error("Expected LR reset to 1e-4 for muon, got " + S.values.LEARNING_RATE);
if (S.values.OPTIMIZER_ARGS !== MUON_DEFAULT_ARGS) throw new Error("Expected muon args, got " + S.values.OPTIMIZER_ARGS);

// 3. Switch from muon to prodigy
onValue({key: "OPTIMIZER_TYPE"}, "prodigy");
if (S.values.LEARNING_RATE !== "1.0") throw new Error("Expected LR 1.0 for prodigy, got " + S.values.LEARNING_RATE);
if (S.values.OPTIMIZER_ARGS !== PRODIGY_DEFAULT_ARGS) throw new Error("Expected prodigy args from muon, got " + S.values.OPTIMIZER_ARGS);

// 4. Switch from prodigy to muon, then to adamw8bit
onValue({key: "OPTIMIZER_TYPE"}, "muon");
onValue({key: "OPTIMIZER_TYPE"}, "adamw8bit");
if (S.values.LEARNING_RATE !== "1e-4") throw new Error("Expected LR 1e-4 for adamw8bit, got " + S.values.LEARNING_RATE);
if (S.values.OPTIMIZER_ARGS !== "") throw new Error("Expected args cleared from muon, got " + S.values.OPTIMIZER_ARGS);

// 5. Switch to prodigy, then to automagic3
onValue({key: "OPTIMIZER_TYPE"}, "prodigy");
onValue({key: "OPTIMIZER_TYPE"}, "automagic3");
if (S.values.LEARNING_RATE !== "1e-6") throw new Error("Expected LR 1e-6 for automagic3, got " + S.values.LEARNING_RATE);
if (S.values.OPTIMIZER_ARGS !== "") throw new Error("Expected args cleared for automagic3, got " + S.values.OPTIMIZER_ARGS);
// 6. A LoRA -> Fine-tune -> LoRA roundtrip preserves the exact recipe.
const kind = {key:"FAMILY_KIND", sets:{"Fine-tune":{OPTIMIZER_TYPE:"adafactor",LEARNING_RATE:"2e-5",ADAPTIVE_LR:false}}};
S.values.FAMILY_KIND = "Standard LoRA";
Object.assign(S.values,{OPTIMIZER_TYPE:"polaris_me",OPTIMIZER_ARGS:"magnitude_scale=2.5 compile=False",LEARNING_RATE:"0.018",ADAPTIVE_LR:true});
const recipe = Object.fromEntries(["OPTIMIZER_TYPE","OPTIMIZER_ARGS","LEARNING_RATE","ADAPTIVE_LR"].map(k=>[k,S.values[k]]));
onValue(kind,"Fine-tune");
if(S.values.OPTIMIZER_TYPE!=="adafactor"||S.values.LEARNING_RATE!=="2e-5")throw new Error("Fine-tune recipe not applied");
onValue(kind,"Standard LoRA");
for(const [k,v] of Object.entries(recipe))if(S.values[k]!==v)throw new Error("LoRA recipe not restored: "+k);
if("_LORA_OPTIMIZER" in S.values)throw new Error("Stale LoRA recipe snapshot");
// 7. Legacy saved forms containing only the optimizer name still return safely.
Object.assign(S.values,{FAMILY_KIND:"Fine-tune",OPTIMIZER_TYPE:"adafactor",OPTIMIZER_ARGS:"",LEARNING_RATE:"2e-5",_LORA_OPTIMIZER:"muon"});
onValue(kind,"Standard LoRA");
if(S.values.OPTIMIZER_TYPE!=="muon"||S.values.LEARNING_RATE!=="1e-4"||S.values.OPTIMIZER_ARGS!==MUON_DEFAULT_ARGS)throw new Error("Legacy optimizer restore failed");
if (!stagePreviewCalls) throw new Error("Optimizer changes did not refresh the stage preview");
console.log("JS_OK");
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "JS_OK" in res.stdout


def test_lr_scheduler_in_optimizer_section():
    f = form.form(registry.get("krea2"))
    by_id = {s["id"]: [r["key"] for r in s["rows"]] for s in f["sections"]}
    opt_keys = by_id["optimizer"]
    other_keys = by_id["other"]
    assert "LR_SCHEDULER" in opt_keys
    assert "LR_WARMUP_STEPS" in opt_keys
    # Optimizer-specific controls remain together before the scheduler.
    assert opt_keys[opt_keys.index("OPTIMIZER_ARGS") + 1:opt_keys.index("LR_SCHEDULER")] == [
        "PURESOAP_BOUND", "POLORA_MAGNITUDE", "POLORA_CURVATURE", "POLORA_COMPILE"]
    assert opt_keys.index("LR_WARMUP_STEPS") == opt_keys.index("LR_SCHEDULER") + 1
    assert "LR_SCHEDULER" not in other_keys
    assert "LR_WARMUP_STEPS" not in other_keys


@pytest.mark.parametrize("opt", ("automagic3", "automagic4"))
def test_automagic_preserves_image_weights(opt):
    krea = registry.get("krea2")
    st = form.state(krea, {**form.DEFAULTS, "OPTIMIZER_TYPE": opt, "LEARNING_RATE": "1e-6",
                           "ADAPTIVE_LR": True, "KREA2_PER_IMAGE_LR": True, "KREA2_WARMUP_LOOK": True})
    assert "ADAPTIVE_LR" in st["disabled"] and st["force"]["ADAPTIVE_LR"] is False
    for key in ("KREA2_PER_IMAGE_LR", "KREA2_WARMUP_LOOK"):
        assert key not in st["disabled"] and key not in st["force"]


@pytest.mark.parametrize("opt,lr,keeps", [("prodigy", "1.0", True), ("automagic3", "1e-6", True),
                                          ("adamw8bit", "1e-4", True)])
def test_launch_per_image_lr_with_prodigy(tmp_path, opt, lr, keeps):
    krea = registry.get("krea2")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "a.png").write_bytes(b"x")
    (img_dir / "a.txt").write_text("zwxem a photo", encoding="utf-8")
    models = {}
    for mf in krea.model_files:
        if mf.required or mf.pref_key == krea.training_adapter:
            f = tmp_path / f"{mf.pref_key}.safetensors"
            f.write_bytes(b"0")
            models[mf.pref_key] = str(f)
    inp = form.inputs(krea, {**form.DEFAULTS, "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
                             "DATASET_CONFIG": str(tmp_path / "dataset.toml"), "OPTIMIZER_TYPE": opt,
                             "LEARNING_RATE": lr, "OPTIMIZER_ARGS": "", "ADAPTIVE_LR": True,
                             "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": True, "KREA2_WARMUP_LOOK": True},
                      models=models, python=sys.executable, repo_dir=str(tmp_path), image_folder=str(img_dir),
                      cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "out" / "sample"))
    pl = launch.plan(krea, inp)
    assert pl.problems == []
    cmd = pl.stages[-1].cmd
    assert ("--per_image_lr" in cmd) is keeps
    assert "--log_per_image_loss" in cmd
    if opt != "adamw8bit":
        assert "--adaptive_lr" not in cmd
    assert "--warmup_look_outliers" in cmd


def test_trainer_preserves_image_weighting_with_native_rate():
    import ast
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "families", "train.py"),
               encoding="utf-8").read()
    blk = src[src.index("    elif owns_its_rate(optimizer):        # native rate controller"):]
    blk = blk[:blk.index("    box_learning_rate = learning_rate")]
    assert "adaptive_lr = False" in blk
    assert "per_image_lr = False" not in blk and "warmup_look_outliers = False" not in blk
    assert "m = 1.0                        # Automagic v3 / Prodigy owns the rate" in src


def test_polora_factors_multiply_magnitude():
    import torch
    from fizgig.training.polora import Polora
    A, B = torch.nn.Parameter(torch.randn(2, 6)), torch.nn.Parameter(torch.zeros(4, 2))
    o = Polora(pairs=[(A, B)], lr=2e-2, magnitude_scale=2.0, compile=False)
    for img, want in ((0.5, 1.0), (1.1, 2.2), (1.2, 2.4)):
        o.set_magnitude_factors(image=img)
        assert abs(o.effective_magnitude() - want) < 1e-9
    o.set_magnitude_factors(image=1.0, adaptive=0.5)
    assert abs(o.effective_magnitude() - 1.0) < 1e-9
