"""Branch-only matched replay tests using Matrix's fixed-recipe queue pattern."""
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

ARMS = (
    ("01-baseline", "baseline"),
    ("02-diagnostic", "diagnostic"),
    ("03-keep-final", "keep-final"),
    ("04-baseline-repeat", "baseline"),
    ("05-keep-final-repeat", "keep-final"),
    ("06-parity-baseline", "parity-baseline"),
    ("07-parity-baseline-repeat", "parity-baseline"),
    ("08-parity-keep-final", "parity-keep-final"),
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
