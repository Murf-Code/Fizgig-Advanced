"""Disposable Krea 2 calibration using matched epoch-eight LoRA and Muon-ME state."""
import hashlib
import json
import os
import math
from pathlib import Path
import statistics
from time import perf_counter

from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from fizgig.families.lora import FamilyLoRA
from fizgig.families.quant import load_base, pin_swap_requested
from fizgig.krea2.patch_experiment import read, save
from fizgig.krea2.patch_ratios import checksum
from fizgig.krea2.patch_sampling import Visit
from fizgig.krea2.staged_resolution import encode, step_loss
from fizgig.training.muon_me import MuonME

COUNTS = tuple(range(26, 13, -2))
GRIDS = ("25", "50", "75", "100")
MARGIN = 512 * 1024**2


def hardware():
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(name=gpu.name, bytes=gpu.total_memory, uuid=str(getattr(gpu, "uuid", "")),
                cuda=torch.version.cuda, torch=str(torch.__version__), pinned=pin_swap_requested(),
                ring=os.environ.get("FIZGIG_EXPERIMENTAL_STREAM_RING", "2"))


@torch.no_grad()
def prepare(root, driver):
    source = root.parent
    models = json.loads(read(source / "experiment.json"))["models"]
    config = json.loads(read(source / "A/work/config.json"))
    ready = source / "cache/ready.json"
    plan = json.loads(read(ready))
    if (len(plan["visits"]) != 8 * len(plan["sources"]) or config["plan"] != checksum(ready) or config["base"] != checksum(Path(models["krea2_raw_dit"]))
            or config["method"] != "global_replay" or config["precision"] != "int8"
            or config["swap"] != 26 or config["optimizer"] != "MuonME" or config["torch"] != str(torch.__version__)
            or plan["vae"] != checksum(Path(models["krea2_vae"]))):
        raise ValueError("Calibration requires the original INT8 Global Replay pilot and matching models.")
    # Select a real large-area bucket. Keep the same latent and conditioning across all swap counts.
    name = max(plan["tokens"], key=plan["tokens"].get)
    item = plan["sources"][name]
    folder = source / "cache" / str(item["index"])
    image = Image.open(folder / "native.png").convert("RGB")
    if hashlib.sha256(image.tobytes()).hexdigest() != item["pixels"]:
        raise ValueError("Native pilot pixels changed")
    for key, view in (("25", "small"), ("100", "native"), ("cond", "cond")):
        path = folder / f"{view}.safetensors"
        if checksum(path) != plan["files"][f"{item['index']}/{path.name}"]:
            raise ValueError(f"Changed pilot cache file {path.name}")
        save_file(load_file(str(path)), str(root / f"{key}.safetensors"))
    mask = None
    if item["mask"]:
        row = json.loads(read(source / "sources.json"))[item["index"]]
        path = source / row["mask"]
        if checksum(path) != item["mask"]:
            raise ValueError("Pilot mask changed")
        mask = Image.open(path).convert("L")
    torch.manual_seed(plan["seed"])
    vae = driver.load_vae(models["krea2_vae"], "cuda")
    for grid in ("50", "75"):
        size = tuple(max(16, round(n * math.sqrt(int(grid)/100) / 16) * 16) for n in image.size)
        frame = image.resize(size, Image.Resampling.LANCZOS)
        save_file(encode(driver, vae, frame, mask), str(root / f"{grid}.safetensors"))
    save(root / "inputs.json", dict(config=config, hardware=hardware(), image=name,
         files={p.name: checksum(p) for p in root.glob("*.safetensors")},
         dit=models["krea2_raw_dit"], resume=checksum(source / "A/work/resume.pt"),
         steps=len(plan["visits"]), visits=[v for v in plan["visits"] if v["source"] == name][:7]))


def change_swap(driver, model, params, count, device):
    if count == model.blocks_to_swap:
        return 0.
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    driver.enable_block_swap(model, count, device, send_only=True)
    if not hasattr(model.offloader, "copier") or model.offloader.S - model.offloader.B != count:
        raise RuntimeError("Requested H2D placement was unavailable")
    live = {id(p) for p in model.parameters()}
    if any(id(p) not in live or p.device.type != device.type for p in params):
        raise RuntimeError("LoRA parameter binding changed during block placement")
    if device.type == "cuda":
        torch.cuda.synchronize()
    return perf_counter() - start


def measure(driver, model, params, opt, batch, cond, visits, device):
    latent = batch["latent"].unsqueeze(0).to(device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    free = torch.cuda.mem_get_info()[0]
    for visit in visits:
        before = model.offloader.transfers["h2d_bytes"]
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = step_loss(driver, model, visit, latent, cond, batch.get("mask"))
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite calibration loss")
        driver.backward_training_loss()
        if any(p.grad is None for p in params):
            raise RuntimeError("Missing calibration gradients")
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        samples.append(dict(seconds=perf_counter()-start, loss=loss.item(), norm=norm.item(),
                            h2d_bytes=model.offloader.transfers["h2d_bytes"]-before))
        free = min(free, torch.cuda.mem_get_info()[0])
    opt.zero_grad(set_to_none=True)
    timed = samples[2:]
    return dict(swap=model.blocks_to_swap, streamed=model.offloader.S, ring=model.offloader.B,
                seconds=statistics.median(s["seconds"] for s in timed),
                width=latent.shape[-1]*8, height=latent.shape[-2]*8, samples=samples,
                min_free=free, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


def matches(row, reference):
    return len(row["samples"]) == len(reference["samples"]) and all(
        math.isclose(a[key], b[key], rel_tol=.002, abs_tol=1e-5)
        for a, b in zip(row["samples"], reference["samples"]) for key in ("loss", "norm"))


def choose(rows):
    selected = {}
    for grid in GRIDS:
        baseline = rows["26"][grid]
        best = baseline
        for run in rows.values():
            trial = run.get(grid)
            if (trial and trial["min_free"] >= MARGIN and matches(trial, baseline)
                    and trial["seconds"] < best["seconds"]):
                best = trial
        selected[grid] = best["swap"] if best["seconds"] < .97*baseline["seconds"] else 26
    return selected


def run(root, trial, driver):
    info = json.loads(read(root / "inputs.json"))
    config = info["config"]
    if hardware() != info["hardware"]:
        raise ValueError("GPU or software changed during calibration")
    verify = trial == "verify"
    rows = {}
    for count in COUNTS:
        path = root / f"{count}.json"
        if path.exists():
            rows[str(count)] = json.loads(read(path))["grids"]
    if not verify and trial != "26" and "25" not in rows[str(int(trial)+2)]:
        save(root / f"{trial}.json", dict(grids={}, status="skipped after smallest grid OOM"))
        return
    choices = choose(rows) if verify else {grid: int(trial) for grid in GRIDS}
    if any(checksum(root / name) != sha for name, sha in info["files"].items()):
        raise ValueError("Benchmark inputs changed")
    device = torch.device("cuda")
    driver.set_options({"training_method": config["method"]})
    model, swapped = load_base(driver, info["dit"], device, "int8", 26, send_only=True)
    if swapped != 26 or not hasattr(model.offloader, "copier") or model.offloader.S - model.offloader.B != 26:
        raise RuntimeError("The baseline requires 26 streamed blocks")
    model.requires_grad_(False).train()
    net = FamilyLoRA(model, driver, device=device)
    net.add_trainable(config["rank"], config["rank"], blocks={b.id for b in driver.block_map(model)[0].blocks})
    params = net.parameters()
    resume = root.parent / "A/work/resume.pt"
    if checksum(resume) != info["resume"]:
        raise ValueError("Pilot checkpoint changed during calibration")
    state = torch.load(resume, map_location="cpu", weights_only=True)
    if state["config"] != config or state["step"] != info["steps"]:
        raise ValueError("Unexpected pilot checkpoint")
    cond = load_file(str(root / "cond.safetensors"))
    visits = [Visit(**v) for v in info["visits"]]
    result = dict(grids={}, status="running")
    path = root / f"{trial}.json"
    for grid in (reversed(GRIDS) if verify else GRIDS):
        print(f"Testing {int(grid)/100:g} MP · {choices[grid]} swapped blocks", flush=True)
        try:
            with torch.no_grad():
                for name, p in net.named_parameters():
                    p.copy_(state["weights"][name])
            opt = MuonME(params, lr=config["lr"], weight_decay=.01)
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["cuda"])
            cost = change_swap(driver, model, params, choices[grid], device)
            batch = load_file(str(root / f"{grid}.safetensors"))
            row = measure(driver, model, params, opt, batch, cond, visits, device)
            del opt
        except torch.cuda.OutOfMemoryError:
            result.update(status="out of memory", failed_grid=grid)
            save(path, result)
            if verify or trial == "26":
                raise
            print(f"Candidate {trial} exhausted GPU memory at {grid}%. Ending this worker.", flush=True)
            return
        row["switch_seconds"] = cost
        result["grids"][grid] = row
        save(path, result)
        print(f"Median {row['seconds']:.3f} s/step · {row['min_free']/2**30:.2f} GiB free", flush=True)
    result["status"] = "complete"
    save(path, result)
    if verify:
        finish(root, info, rows, choices, result["grids"], driver, model, params, device)


def fixed_profile(root, info, baseline, repeat):
    """Recover only a complete 26-vs-26 repeat with finite measurements."""
    differences = {}
    for grid in GRIDS:
        first, second = baseline.get(grid), repeat.get(grid)
        for row in (first, second):
            if not row or row["swap"] != 26 or len(row["samples"]) != 7:
                return None
            if any(not math.isfinite(sample[key]) for sample in row["samples"] for key in ("loss", "norm")):
                return None
        if not matches(first, second):
            differences[grid] = {
                key: max(abs(a[key] - b[key]) for a, b in zip(first["samples"], second["samples"]))
                for key in ("loss", "norm")
            }
    if not differences:
        return None
    print(f"Warning: 26-block repeat differed. Maximum absolute deltas {differences}. "
          "Using the pilot's fixed 26 blocks for all grids. Adaptive swapping disabled.", flush=True)
    return dict(folder=root.name, hardware=info["hardware"], swaps=dict.fromkeys(GRIDS, 26),
                mode="fixed-baseline", repeat_deltas=differences)


def finish(root, info, rows, choices, verified, driver, model, params, device):
    restore = change_swap(driver, model, params, 26, device)
    fallback = fixed_profile(root, info, rows["26"], verified)
    if fallback:
        save(root / "fixed-baseline.json", fallback)
        return
    for grid, row in verified.items():
        base = rows["26"][grid]
        if not matches(row, base):
            raise ValueError(f"Loss or gradient norm differs from baseline at {grid}%")
        updates = info["steps"] * {"100": 1, "75": .25, "50": .25, "25": .5}[grid]
        savings = (base["seconds"] - row["seconds"]) * updates
        if row["min_free"] < MARGIN or savings <= row["switch_seconds"] + restore:
            choices[grid] = 26
    profile = dict(config=info["config"], hardware=info["hardware"], resume=info["resume"],
                   swaps=choices, restore_seconds=restore, verified=verified, trials=rows)
    save(root / "comparison.json", profile)
    print(f"Verified swap counts {choices}. Results in {root}", flush=True)


def profile_for(source, config, resume):
    for path in sorted(source.glob("Swap-*/comparison.json"), reverse=True):
        data = json.loads(read(path))
        if (data["config"] == config and data["resume"] == resume and data["hardware"] == hardware()
                and set(data["swaps"]) == set(GRIDS) and all(n in COUNTS for n in data["swaps"].values())):
            return dict(folder=path.parent.name, swaps=data["swaps"], hardware=data["hardware"])
    # Older workers wrote verify.json before rejecting the repeat. Never promote
    # those measurements to a verified profile or reuse a changed placement.
    if config.get("swap") == 26:
        for path in sorted(source.glob("Swap-*/verify.json"), reverse=True):
            root = path.parent
            if (root / "comparison.json").exists():
                continue
            try:
                info = json.loads(read(root / "inputs.json"))
                if info["config"] != config or info["resume"] != resume or info["hardware"] != hardware():
                    continue
                first = json.loads(read(root / "26.json"))
                repeat = json.loads(read(path))
                if first["status"] == repeat["status"] == "complete":
                    fallback = fixed_profile(root, info, first["grids"], repeat["grids"])
                    if fallback:
                        return fallback
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return None


def count_for(profile, arm, epoch):
    # The reinforced run interleaves full-size updates, so retain the full-size placement.
    if arm in ("Full", "Reinforced"):
        return profile["swaps"]["100"]
    grid = "75" if epoch < 10 else "50" if epoch < 12 else "25"
    return profile["swaps"][grid]
