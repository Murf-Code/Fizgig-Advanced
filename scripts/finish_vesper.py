"""Repeat only Vesper's accelerated short arm, with a real epoch restart.

Run with the Fizgig venv from a closed Fizgig session. The original comparison
is read-only; a new sibling comparison receives copies of the two control audits.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def prepare(source, target):
    from fizgig.training import vesper
    from fizgig.web import optimizer_match as match
    source, target = Path(source).resolve(), Path(target).resolve()
    manifest = json.loads((source / match.MANIFEST).read_text(encoding="utf-8"))
    contract = manifest["dataset_contract"]
    if (contract.get("short") is not True or contract.get("epochs") != 2
            or contract.get("trajectory_trace") or contract.get("block27_diagnostic")
            or [r["__optimizer_match"] for r in manifest["settings"]] != list(vesper.COMPACT_CASES)):
        raise ValueError("Requires an existing ordinary two-epoch Vesper short comparison")
    vesper.verify_sources()
    vesper.require_fast_gate(source / vesper.FAST)
    vesper.require_input_control(source / vesper.FAST, vesper.FAST)
    folder = manifest["dataset"]
    if not Path(folder).is_dir():
        raise ValueError("Original dataset folder is missing")
    prompt = manifest["settings"][-1]["SAMPLE_PROMPT"]
    rows = match.vesper_settings(target, prompt, short=True)
    for old, new in zip(manifest["settings"], rows):
        differences = {k for k in old.keys() | new.keys()
                       if k not in ("LORA_NAME", "LORA_OUTPUT_DIR") and old.get(k) != new.get(k)}
        # Older short queues only saved the reference arm by default.
        # Enabling state saves for the new accelerated arm does not alter
        # either reused control or its training/input recipe.
        if (new["__optimizer_match"] == vesper.FAST and old.get("SAVE_STATE") is False
                and new.get("SAVE_STATE") is True):
            differences.discard("SAVE_STATE")
        if differences:
            raise ValueError(f"Original recipe differs for {new['__optimizer_match']}: {sorted(differences)}")
    target.mkdir(parents=False, exist_ok=False)
    for case in (vesper.FULL, vesper.REFERENCE):
        (target / case).mkdir()
        shutil.copy2(source / case / match.AUDIT, target / case / match.AUDIT)
    manifest.update(settings=rows, reused_controls_from=str(source))
    (target / match.MANIFEST).write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    match.refresh(target)
    vesper.require_fast_gate(target / vesper.FAST)
    return folder, rows[-1], contract


def run_stages(values, folder, *, resume="", pause=False):
    from fizgig.web import server
    _, _, plan = server._plan("krea2", values, folder, resume=resume)
    if plan.problems:
        raise RuntimeError("\n".join(plan.problems))
    for directory in plan.dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)
    for path, body in plan.files:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    out = Path(values["LORA_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    marker = out / ".pause_requested"
    if marker.exists():
        marker.unlink()
    env = server.gpu_env(dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
    for stage in plan.stages:
        print("\n=== " + stage.name + " ===", flush=True)
        if stage.name == "Training" and pause:
            marker.touch()
        with (out / ("restart-epoch2.log" if resume else "restart-epoch1.log")).open("a", encoding="utf-8") as log:
            proc = subprocess.Popen(stage.cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise RuntimeError(stage.name + " failed; see " + log.name)
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                raise
    if not pause and marker.exists():
        raise RuntimeError("Unexpected pause marker in final epoch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="Existing comparison folder with both completed controls")
    args = parser.parse_args()
    from fizgig.web import server, optimizer_match as match
    from fizgig.training import vesper
    from fizgig.web.port import is_fizgig, saved_port
    if is_fizgig(saved_port(server.load_prefs())):
        raise RuntimeError("Close Fizgig completely before running this standalone GPU test")
    if any(h.get("share") for h in server.load_prefs().get("helpers") or []):
        raise RuntimeError("Disable shared training helpers first")
    source = args.comparison.resolve()
    target = source.with_name(source.name + "-fast-retry-" + uuid.uuid4().hex[:6])
    folder, values, contract = prepare(source, target)
    print("Reusing both completed controls. New results:", target, flush=True)
    run_stages(values, folder, pause=True)
    out = Path(values["LORA_OUTPUT_DIR"])
    checkpoint = out / (values["LORA_NAME"] + "-000001-state")
    # Same admission checks as Resume, but use only the manifest recipe.
    frozen, epochs = match.vesper_continue_recipe(values, checkpoint)
    if epochs != 2:
        raise RuntimeError("Expected two epochs")
    print("\n=== Epoch 1 checkpoint verified; starting a new training process ===", flush=True)
    run_stages(frozen, folder, resume=str(checkpoint))
    report = match.refresh(target)
    fast = report["runs"][-1]
    print("\nReport:", target / match.REPORT, flush=True)
    if (fast.get("status") != "measured" or fast.get("compatibility") != "passed"
            or len(fast.get("steps", [])) != contract["steps_per_epoch"] * 2):
        raise RuntimeError("Accelerated arm did not pass; keep the report and both logs")
    print("Accelerated Vesper: both epochs completed and safety gates passed.", flush=True)


if __name__ == "__main__":
    main()
