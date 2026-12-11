"""Research-only epoch-boundary Vesper continuation metadata.

The normal trainer saves LoRA, optimizer and EMA tensors separately. This
sidecar preserves otherwise private selector and RNG state. It intentionally
does not enable old or mid-epoch checkpoints.
"""
import json
import math
from pathlib import Path
import torch
from fizgig.training.state_safety import capture_global_rng, restore_global_rng

NAME = "vesper-resume.pt"
VERSION = 1


def selector_state(driver):
    if not driver.selective_global_replay:
        return None
    meta = driver.selective_state_dict()
    anchors = {i: a.detach().cpu().clone() for i,a in driver._selective_anchor.items()}
    return {"meta": meta, "anchors": anchors,
            "pair_specs": driver._selective_pair_specs,
            "fast": bool(getattr(driver,"_vesper_fast",False)),
            "shadow": bool(getattr(driver,"_vesper_shadow",False)),
            "shadow_ema": getattr(driver,"_effective_shadow_ema",None)}


def restore_selector(driver, state):
    if not driver.selective_global_replay:
        if state is not None:
            raise ValueError("Vesper selector mode changed")
        return
    if not isinstance(state,dict):
        raise ValueError("Missing Vesper selector state")
    if (state["pair_specs"] != driver._selective_pair_specs
            or state["fast"] != bool(getattr(driver,"_vesper_fast",False))
            or state["shadow"] != bool(getattr(driver,"_vesper_shadow",False))):
        raise ValueError("Vesper selector or adapter scales changed")
    anchors = state["anchors"]
    blocks = driver._selective_params_by_block
    if set(anchors) != set(blocks):
        raise ValueError("Vesper anchor block layout changed")
    for i,a in anchors.items():
        if (not torch.is_tensor(a) or a.device.type != "cpu" or a.dtype != torch.float32
                or a.ndim != 1 or a.numel() != sum(p.numel() for p in blocks[i])
                or not bool(torch.isfinite(a).all())):
            raise ValueError("Invalid Vesper displacement anchor")
    meta = state["meta"]
    n = len(blocks)
    scores = meta["scores"]
    active = meta["active_blocks"]
    shadow = state["shadow_ema"]
    if (type(meta["optimizer_steps"]) is not int or meta["optimizer_steps"] < 0
            or len(scores) != n or any(v is not None and not math.isfinite(v) for v in scores)
            or not active or len(set(active)) != len(active)
            or any(type(i) is not int or not 0 <= i < n for i in active)
            or (shadow is not None and (len(shadow) != n or
                any(v is not None and not math.isfinite(v) for v in shadow)))):
        raise ValueError("Invalid Vesper selector history")
    driver.load_selective_state_dict(meta)
    driver._selective_anchor = {i:a.clone() for i,a in anchors.items()}
    driver._effective_shadow_ema = None if shadow is None else list(shadow)


def rng_state(noise, loader):
    if noise is None or loader is None:
        raise ValueError("Vesper requires both private generators")
    return {**capture_global_rng(), "noise": noise.get_state(), "loader": loader.get_state()}


def restore_rng(state, noise, loader):
    if noise is None or loader is None:
        raise ValueError("Vesper requires both private generators")
    if len(state.get("cuda",[])) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError("Vesper CUDA RNG device count changed")
    noise.set_state(state["noise"])
    loader.set_state(state["loader"])
    restore_global_rng(state)


def pack(driver, optimizer, noise, loader, datasets, *, case, profile, epoch, step,
         contract, rows, validation, initial, previous):
    if len(rows) != step or not initial or step != epoch*contract["steps_per_epoch"]:
        raise ValueError("Vesper resume requires a complete epoch audit")
    return {"version": VERSION, "case": case, "profile": profile, "epoch": epoch,
            "step": step, "contract": contract, "rows": list(rows),
            "validation": list(validation), "initial": initial,
            "previous": sorted(previous), "selector": selector_state(driver),
            "scales": list(optimizer._adapter_scales),
            "counter": getattr(optimizer,"_step_count",None),
            "rng": rng_state(noise,loader),
            "dataset_seeds": [getattr(ds,"seed",None) for ds in datasets]}


def read(path, output, case, profile):
    path = Path(path)
    if path.resolve().parent != Path(output).resolve():
        raise ValueError("Vesper resume must use a checkpoint from the same comparison arm")
    if not all((path/f).is_file() for f in
               (NAME,"training_state.json","optimizer.pt","ema.pt","rng.pt","lora.safetensors")):
        raise ValueError("Vesper checkpoint lacks the exact continuation sidecar or state")
    meta = json.loads((path/"training_state.json").read_text(encoding="utf-8"))
    if meta.get("mid_epoch") is not None:
        raise ValueError("Vesper resume requires an epoch boundary")
    state = torch.load(path/NAME,map_location="cpu",weights_only=True)
    if (state.get("version") != VERSION or state.get("case") != case
            or state.get("profile") != profile or state.get("epoch") != meta.get("epoch")
            or state.get("step") != meta.get("global_step")):
        raise ValueError("Vesper checkpoint recipe changed")
    return state


def restore(state, driver, optimizer, noise, loader, datasets, *, epoch, step, contract):
    if (state["epoch"] != epoch or state["step"] != step or state["contract"] != contract
            or epoch*contract["steps_per_epoch"] != step
            or not 0 < step < contract["epochs"]*contract["steps_per_epoch"]
            or len(state["rows"]) != step
            or [r.get("update") for r in state["rows"]] != list(range(1,step+1))
            or not state["initial"]
            or sorted(state["previous"]) != sorted(state["rows"][-1].get("active_blocks",[]))
            or any(not r.get("input_hash") for r in state["rows"])
            or list(optimizer._adapter_scales) != state["scales"]):
        raise ValueError("Vesper continuation dataset, audit or scales changed")
    if state["selector"] is not None and state["selector"]["meta"]["optimizer_steps"] != step:
        raise ValueError("Vesper selector update counter mismatch")
    counter = state["counter"]
    if counter is not None and (type(counter) is not int or counter != step or
                                not hasattr(optimizer,"_step_count")):
        raise ValueError("Vesper optimizer logging counter mismatch")
    seeds = state["dataset_seeds"]
    if len(seeds) != len(datasets) or any(s is not None and type(s) is not int for s in seeds):
        raise ValueError("Vesper dataset seed layout changed")
    if getattr(driver,"_vesper_same_state_gate",False):
        from fizgig.training.vesper import validate_fast_history
        prior,active=validate_fast_history(state["rows"])
        meta=state["selector"]["meta"] if state["selector"] else {}
        if meta.get("scores")!=prior or meta.get("active_blocks")!=active:
            raise ValueError("Vesper resumed selector disagrees with its audited history")
    restore_selector(driver,state["selector"])
    if counter is not None:
        optimizer._step_count = counter
    for ds,s in zip(datasets,seeds):
        if s is not None:
            ds.seed = s
    restore_rng(state["rng"],noise,loader)
