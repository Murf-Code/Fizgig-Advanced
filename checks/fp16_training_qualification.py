"""Internal end-to-end training smoke runner for an explicit model/config matrix.

Requires actual NVIDIA CUDA, local model files, small representative datasets
and sample prompts. Run fp16_cuda_qualification.py first. This runner does
not qualify production admission or claim complete feature coverage.

Manifest format: {"cases": [{"id": "krea-standard", "family": "krea2",
"dit": "/absolute/model.safetensors", "vae": "/absolute/vae.safetensors",
"text_encoder": "/absolute/te.safetensors",
"dataset_config": "/absolute/dataset.toml", "sample_prompts": "/absolute/prompts.txt",
"train_args": ["--precision", "int8", "--blocks_to_swap", "26"],
"cache_args": []}]}
Run: python checks/fp16_training_qualification.py --manifest matrix.json --output new-report-folder
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import toml
from safetensors import safe_open
from fizgig.families.registry import FAMILIES
from fizgig.training.execution_precision import resolve_run_execution
from fp16_cuda_qualification import git_revision

# A manifest can specify actual workload flags, but cannot override the
# harness's controlled execution, output, state, identity and lifecycle flags.
OWNED = {
    "--family", "--stage", "--dataset_config", "--model", "--dit", "--vae",
    "--text_encoder", "--execution_precision", "--fp16_qualification_run",
    "--output_dir", "--output_name", "--max_train_epochs", "--resume",
    "--save_state", "--save_state_on_train_end", "--keep_last_n_states",
    "--save_every_n_epochs", "--save_until_epoch", "--save_every_n_epochs_after",
    "--sample_prompts", "--sample_every_n_epochs", "--sample_until_epoch",
    "--sample_every_n_epochs_after", "--device", "--finetune",
    "--share_worker", "--slider_prompts", "--stage_dataset_config",
    "--holdout_cache", "--keep_cache", "--skip_existing",
}


def args_checked(value):
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise ValueError("Extra arguments must be a list of strings")
    for x in value:
        if x.startswith("--"):
            flag = x.split("=", 1)[0]
            if any(owned.startswith(flag) for owned in OWNED):
                raise ValueError(f"Manifest cannot override harness flag: {flag}")
    return value


def local_file(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Expected an existing absolute file path: {value}")
    return path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def isolate_config(source, target):
    cfg = toml.load(str(source))
    if cfg.get("general", {}).get("holdout_file"):
        raise ValueError("Use a dedicated non-holdout smoke dataset; holdout qualification is separate")
    datasets = cfg.get("datasets") or []
    if not datasets:
        raise ValueError("Empty smoke dataset")
    for i, ds in enumerate(datasets):
        if ds.get("holdout_file"):
            raise ValueError("Holdout qualification is separate")
        for key in ("image_directory", "control_directory", "extra_reference_directory", "mask_directory"):
            if ds.get(key):
                path = Path(ds[key])
                if not path.is_absolute() or not path.is_dir():
                    raise ValueError(f"Invalid absolute dataset directory: {path}")
        if not ds.get("image_directory"):
            raise ValueError("Smoke dataset requires an image_directory")
        ds["cache_directory"] = str(target / f"cache-{i}")
    dest = target / "dataset.toml"
    dest.write_text(toml.dumps(cfg), encoding="utf-8")
    return dest


def run_stage(folder, name, script, tokens, timeout):
    cmd = [sys.executable, str(ROOT / "src" / "fizgig" / "families" / script), *map(str, tokens)]
    log = folder / (name + ".log")
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"{name} failed ({proc.returncode}); see {log}")
    return {"command": cmd, "log": str(log), "seconds": time.perf_counter() - start}


def state_info(path, epoch):
    md = json.loads((path / "training_state.json").read_text(encoding="utf-8"))
    if md.get("execution_precision") != "fp16" or md.get("epoch") != epoch:
        raise RuntimeError("State precision or epoch differs from requested workload")
    scaler = md.get("loss_scaler") or {}
    committed = scaler.get("committed_updates", 0)
    if type(committed) is not int or committed <= 0:
        raise RuntimeError("No committed optimizer update recorded")
    for name in ("lora.safetensors", "optimizer.pt", "rng.pt"):
        if not (path / name).is_file():
            raise RuntimeError(f"Missing resume artifact: {name}")
    return {"epoch": epoch, "global_step": md.get("global_step"),
            "committed_updates": committed, "overflow_updates": scaler.get("overflow_updates", 0),
            "scaler": scaler, "state": str(path)}


def check_adapter(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if not keys:
            raise RuntimeError("Empty adapter export")
        for key in keys:
            t = f.get_tensor(key)
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise RuntimeError(f"Nonfinite adapter tensor: {key}")
    return {"path": str(path), "sha256": digest(path), "tensor_count": len(keys)}


def changed_adapter(a, b):
    with safe_open(str(a), framework="pt", device="cpu") as x, safe_open(str(b), framework="pt", device="cpu") as y:
        if set(x.keys()) != set(y.keys()):
            raise RuntimeError("Adapter keys changed after resume")
        return any(not torch.equal(x.get_tensor(k), y.get_tensor(k)) for k in x.keys())


def samples(folder):
    media = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".wav", ".flac", ".mp3"}
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in (folder / "sample").rglob("*") if p.is_file() and p.suffix.lower() in media and p.stat().st_size}


def run_case(case, folder, timeout, record):
    family = case["family"]
    if family not in FAMILIES or not FAMILIES[family].training_ready:
        raise ValueError(f"Unknown/untrainable family: {family}")
    files = {key: local_file(case[key]) for key in
             ("dit", "vae", "text_encoder", "dataset_config", "sample_prompts")}
    train_args = args_checked(case.get("train_args", []))
    cache_args = args_checked(case.get("cache_args", []))
    if not files["sample_prompts"].read_text(encoding="utf-8").strip():
        raise ValueError("Sample prompts must not be empty")
    folder.mkdir()
    config = isolate_config(files["dataset_config"], folder)
    # Record actual model/input identities, not just filenames.
    record["inputs"] = {k: {"path": str(v), "sha256": digest(v)} for k, v in files.items()}
    record["isolated_dataset_config"] = str(config)
    common = ["--family", family, "--dataset_config", config,
              "--execution_precision", "fp16", "--fp16_qualification_run"]
    stages = record["stages"] = {}
    for stage, role in (("latents", "vae"), ("text", "text_encoder")):
        stages[stage] = run_stage(folder, stage, "cache.py", [*common,
            "--stage", stage, "--model", files[role], *cache_args], timeout)
    output = folder / "training"
    train = [*common, "--dit", files["dit"], "--vae", files["vae"],
             "--text_encoder", files["text_encoder"], "--output_dir", output,
             "--output_name", "qualification", "--save_state", "--save_state_on_train_end",
             "--keep_last_n_states", "2", "--save_every_n_epochs", "1",
             "--sample_prompts", files["sample_prompts"], "--sample_every_n_epochs", "1",
             *train_args]
    stages["train"] = run_stage(folder, "train", "train.py", [*train, "--max_train_epochs", "1"], timeout)
    first_state = output / "qualification-000001-state"
    record["first_state"] = state_info(first_state, 1)
    first = output / "qualification-000001.safetensors"
    record["first_adapter"] = check_adapter(first)
    before = samples(output)
    if not before:
        raise RuntimeError("First training epoch generated no preview media")
    stages["resume"] = run_stage(folder, "resume", "train.py", [*train,
        "--max_train_epochs", "2", "--resume", first_state], timeout)
    record["resumed_state"] = state_info(output / "qualification-000002-state", 2)
    if record["resumed_state"]["committed_updates"] <= record["first_state"]["committed_updates"]:
        raise RuntimeError("Resume recorded no additional committed optimizer update")
    final = output / "qualification.safetensors"
    record["final_adapter"] = check_adapter(final)
    if not changed_adapter(first, final):
        raise RuntimeError("Exported adapter tensors did not change on resume")
    after = samples(output)
    if not any(before.get(k) != v for k, v in after.items()):
        raise RuntimeError("Resume generated no new preview media")
    record["preview_files"] = sorted(after)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout-seconds", type=int, default=7200)
    a = p.parse_args(argv)
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"scope": "Internal real-model smoke cases; not full release qualification",
              "git_revision": git_revision(), "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "cases": [], "passed": False}
    try:
        if a.timeout_seconds <= 0:
            raise ValueError("Timeout must be positive")
        device = torch.device("cuda", 0)
        resolve_run_execution("fp16", device, qualification_run=True)
        report["device"] = torch.cuda.get_device_name(device)
        report["compute_capability"] = list(torch.cuda.get_device_capability(device))
        manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
        cases = manifest["cases"]
        ids = [c["id"] for c in cases]
        if (not ids or len(set(ids)) != len(ids)
                or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", i) for i in ids)):
            raise ValueError("Case IDs must be unique, nonempty, simple filenames")
        report["manifest_sha256"] = digest(a.manifest)
        for case in cases:
            result = {"id": case["id"], "family": case["family"], "passed": False}
            report["cases"].append(result)
            try:
                run_case(case, output / case["id"], a.timeout_seconds, result)
                result["passed"] = True
            except Exception:
                result["error"] = traceback.format_exc()
            print(f"{case['id']}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
            (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["families_missing"] = sorted(set(FAMILIES) - {c["family"] for c in report["cases"] if c["passed"]})
        report["passed"] = bool(report["git_revision"]) and all(c["passed"] for c in report["cases"])
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
