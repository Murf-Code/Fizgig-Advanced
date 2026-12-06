"""Branch-only matched replay tests using Matrix's fixed-recipe queue pattern."""
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

LEGACY_ARMS = (
    ("01-baseline", "baseline"),
    ("02-diagnostic", "diagnostic"),
    ("03-keep-final", "keep-final"),
    ("04-baseline-repeat", "baseline"),
    ("05-keep-final-repeat", "keep-final"),
    ("06-parity-baseline", "parity-baseline"),
    ("07-parity-baseline-repeat", "parity-baseline"),
    ("08-parity-keep-final", "parity-keep-final"),
)
ARMS = (
    ("01-baseline", "baseline"),
    ("02-keep-blocks", "keep-blocks"),
    ("03-keep-blocks-repeat", "keep-blocks"),
    ("04-baseline-repeat", "baseline"),
    ("05-parity-baseline", "parity-baseline"),
    ("06-parity-baseline-repeat", "parity-baseline"),
    ("07-parity-keep-blocks", "parity-keep-blocks"),
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def dataset_problem(folder):
    if not folder or not Path(folder).is_dir():
        return "Choose a captioned Krea 2 dataset."
    from fizgig.dataset.masks import is_mask_file
    images = [p for p in Path(folder).iterdir()
              if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_mask_file(p)]
    if len(images) < 25:
        return "Use at least 25 pictures in the dataset root for 5 warmup and 20 measured updates."
    missing = [p.name for p in images if not p.with_suffix(".txt").is_file()]
    if missing:
        return "Missing .txt captions: " + ", ".join(missing[:5])
    return ""


def settings(group):
    from fizgig.families import form
    base = {**form.DEFAULTS,
            "FAMILY_KIND": "standard", "FAMILY_PRECISION": "Refined INT4",
            "NETWORK_TYPE": "LoRA (standard)", "NETWORK_DIM": "32", "NETWORK_ALPHA": "32",
            "LEARNING_RATE": "0.00045", "OPTIMIZER_TYPE": "muon_me",
            "OPTIMIZER_ARGS": "adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5",
            "GRADIENT_ACCUMULATION": "1", "BATCH_SIZE": "1", "BLOCKS_SWAP": "26",
            "KREA2_TRAINING_METHOD": "Global replay", "KREA2_SELECTIVE_BLOCK_CHECK": False,
            "DATASET_MEGAPIXELS": "0.75", "SEED": "42", "MAX_TRAIN_EPOCHS": "1",
            "SAVE_EVERY_N_EPOCHS": "1", "SAVE_STATE": False, "SAVE_STATE_ON_TRAIN_END": False,
            "SAMPLE_ENABLED": False, "SAMPLE_AT_FIRST": False, "VALIDATION_LOSS": False,
            "VALIDATION_HOLDOUT": False, "ADAPTIVE_LR": False, "COMPILE_BLOCKS": "Off",
            "FAMILY_EMA": "0.98 (recommended)", "KREA2_LOSS_WATCH": False,
            "KREA2_PER_IMAGE_LR": False, "KREA2_AUTO_RECAPTION": False, "KREA2_WARMUP_LOOK": False,
            "FAMILY_TRAINING_ADAPTER": False, "CONTEXT_LORA_PATH": "", "RESUME_TRAINING": "",
            "MASKED_TRAINING": False, "TRAIN_SUBFOLDERS": False, "FAMILY_TURBO_ON": False,
            "TRAINING_MAPS": False}
    return [{**base, "LORA_NAME": "replay-" + label,
             "LORA_OUTPUT_DIR": os.path.join(group, label), "__replay_bench": mode}
            for label, mode in ARMS]


def check_artifact(out_dir, mode):
    path = Path(out_dir) / ("replay-" + mode + (".pt" if mode.startswith("parity-") else ".json"))
    if not path.is_file() or path.stat().st_size == 0:
        return "Expected benchmark artifact is missing: " + path.name
    if not mode.startswith("parity-"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["summary"]["n"] != 20 or len(data["rows"]) != 25:
                return "Incomplete 25-update benchmark."
            if mode == "keep-blocks" and any(r.get("residency", {}).get("retained_count") != 8 or not 0 < r["residency"]["retained_bytes"] <= 288*1024*1024 for r in data["rows"]):
                return "Candidate did not retain eight inputs within the fixed byte cap."
        except (OSError, KeyError, TypeError, ValueError):
            return "Invalid benchmark report."
    return ""


@contextmanager
def telemetry(out_dir, env):
    """Collect device/host/shared memory outside the measured trainer."""
    proc = None
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / "telemetry.jsonl"
    gpu = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        with open(Path(out_dir) / "telemetry.log", "a", encoding="utf-8") as log:
            try:
                kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
                proc = subprocess.Popen([sys.executable, "-m", "fizgig.scripts.replay_bench_report",
                                         "sample", "--gpu", gpu, "--output", str(path)],
                                        stdout=log, stderr=log, env=env, **kw)
            except OSError:
                logger.exception("Replay telemetry sampler did not launch")
            yield
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def paired_speed_results(root):
    """ABBA speed comparison: reject mismatched initialization, order and layout."""
    import statistics
    reports = []
    for label, mode in ARMS[:4]:
        path = Path(root) / label / ("replay-" + mode + ".json")
        if not path.is_file():
            return {"status": "incomplete"}
        problem = check_artifact(path.parent, mode)
        if problem:
            return {"status": "invalid", "reason": problem}
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    first = reports[0]
    for report in reports[1:]:
        if report.get("initial_sha256") != first.get("initial_sha256") or report.get("metadata") != first.get("metadata"):
            return {"status": "unmatched", "reason": "Initial adapter or run metadata differ."}
        if [(r["step"], r["item_sha256"]) for r in report["rows"]] != [(r["step"], r["item_sha256"]) for r in first["rows"]]:
            return {"status": "unmatched", "reason": "Measured item order differs."}
    pairs = []
    for ai, bi in ((0,1), (3,2)):
        a = [r for r in reports[ai]["rows"] if r["warm"]]
        b = [r for r in reports[bi]["rows"] if r["warm"]]
        if len(a) != 20 or len(b) != 20:
            return {"status": "invalid", "reason": "Incomplete warm sample."}
        for x,y in zip(a,b):
            xr,yr = x["residency"],y["residency"]
            if xr["retained_count"] != 0 or yr["retained_count"] != 8 or xr["block_d2h_bytes"] != yr["block_d2h_bytes"] + yr["retained_bytes"] or xr["final_d2h_bytes"] != yr["final_d2h_bytes"]:
                return {"status": "invalid", "reason": "Snapshot payload mismatch."}
        am,bm = statistics.median(r["seconds"] for r in a),statistics.median(r["seconds"] for r in b)
        pairs.append(dict(baseline=ARMS[ai][0], candidate=ARMS[bi][0], baseline_median=am,
                          candidate_median=bm, percent_faster=100*(am-bm)/am,
                          paired_median_seconds_saved=statistics.median(x["seconds"]-y["seconds"] for x,y in zip(a,b)),
                          baseline_p90=reports[ai]["summary"].get("p90_seconds"),
                          candidate_p90=reports[bi]["summary"].get("p90_seconds")))
    return {"status": "matched", "pairs": pairs, "threshold_percent": 3.0,
            "repeatable_speed_gate": all(p["percent_faster"] >= 3.0 for p in pairs)}


def export_results(group, *, compare=False):
    """Export only the known arm logs/reports; retain raw weights and tensors locally."""
    import tempfile
    import zipfile
    root = Path(group)
    if not root.is_dir():
        raise ValueError("Choose an existing replay experiment folder.")
    legacy = (root / "02-diagnostic").is_dir()
    arms = LEGACY_ARMS if legacy else ARMS
    comparisons = []
    if compare:
        parity = [(root / label / ("replay-" + mode + ".pt"), mode) for label, mode in arms if mode.startswith("parity-")]
        first = parity[0][0]
        for label, other in (("baseline-repeat", parity[1][0]), (parity[2][1], parity[2][0])):
            row = {"comparison": label}
            if not first.is_file() or not other.is_file():
                row.update(status="missing", reason="Missing gradient artifact")
            else:
                try:
                    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
                    proc = subprocess.run([sys.executable, "-m", "fizgig.scripts.replay_bench_report",
                                           "compare", str(first), str(other)], capture_output=True,
                                          text=True, encoding="utf-8", errors="replace", timeout=300, **kw)
                    row.update(status="compared" if proc.returncode == 0 else "failed",
                               returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
                except (OSError, subprocess.SubprocessError) as exc:
                    row.update(status="failed", reason=str(exc))
            comparisons.append(row)
        (root / "gradient-comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    manifest = []
    target = root / "Replay-Results.zip"
    fd, temp = tempfile.mkstemp(prefix=".replay-results-", suffix=".zip", dir=root)
    os.close(fd)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for label, mode in arms:
                arm = root / label
                names = ["training.log", "telemetry.jsonl", "telemetry.log"]
                if not mode.startswith("parity-"):
                    names.append("replay-" + mode + ".json")
                present = []
                for name in names:
                    path = arm / name
                    if path.is_file():
                        archive.write(path, "Results-Summary/" + label + "/" + name)
                        present.append(name)
                manifest.append(dict(arm=label, mode=mode, included=present,
                                     missing=[name for name in names if name not in present],
                                     artifact_problem=check_artifact(arm, mode)))
            comparison_path = root / "gradient-comparisons.json"
            if comparison_path.is_file():
                archive.write(comparison_path, "Results-Summary/gradient-comparisons.json")
            if not legacy and compare:
                try:
                    speed = paired_speed_results(root)
                except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
                    speed = {"status": "invalid", "reason": str(exc)}
                archive.writestr("Results-Summary/paired-speed.json", json.dumps(speed, indent=2))
            archive.writestr("Results-Summary/manifest.json", json.dumps(manifest, indent=2))
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    logger.info("Compact replay results: %s", target)
    return target


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export an existing replay test group without raw tensors.")
    parser.add_argument("group")
    args = parser.parse_args()
    print(export_results(args.group, compare=True))
