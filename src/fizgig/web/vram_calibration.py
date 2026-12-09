"""Isolated, opt-in one-epoch VRAM benchmark. Never edits normal datasets or learns into production history."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

IMAGES = 24
TERMINAL = {"finished", "failed", "not_started", "removed", "stopped", "interrupted"}
LOCK = threading.RLock()
MARKER = "__vram_calibration"
SCHEMA = 1
STRESS_RESERVE_GIB = 1.0
STRESS_STOP_FREE_GIB = 0.5
GIB = 2**30


def is_stress(values):
    return bool(_case_id(values) and str(values.get("DATASET_MEGAPIXELS")) == "1.5")


def stress_plan_issue(plan, free_bytes, reserved_bytes):
    """A deliberately strict admission check for the optional stress case only."""
    if not plan or not plan.get("fits"):
        return "No verified estimated fit: " + str((plan or {}).get("reason") or "plan unavailable")
    peak = plan.get("peak_gb")
    if peak is None or not math.isfinite(float(peak)) or float(peak) < 0:
        return "Estimated peak unavailable"
    # Reserved bytes are already charged to the current process; free +
    # reserved is an upper bound on its available allocator budget.
    budget = (free_bytes + reserved_bytes) / GIB - STRESS_RESERVE_GIB
    if free_bytes < STRESS_RESERVE_GIB*GIB or peak > budget:
        return f"Estimated peak {peak:.2f} GiB exceeds guarded budget {budget:.2f} GiB"
    return None


def stress_pressure_reason(used, total, shared=None, baseline_shared=None):
    """Sampled dedicated pressure, not shared memory alone, triggers abort."""
    if not total or used is None:
        return None
    free = max(0,total-used)/GIB
    if free < STRESS_STOP_FREE_GIB:
        return f"Dedicated headroom {free:.2f} GiB below {STRESS_STOP_FREE_GIB:.2f} GiB"
    if (free < STRESS_RESERVE_GIB and shared is not None and baseline_shared is not None
            and shared-baseline_shared >= .5*GIB):
        return f"Dedicated headroom {free:.2f} GiB and shared GPU memory increased by {(shared-baseline_shared)/GIB:.2f} GiB"
    return None


def root():
    from fizgig.user_data import USER_DATA
    return Path(USER_DATA) / "vram_calibration"


def _json_safe(obj):
    if isinstance(obj,float) and not math.isfinite(obj):
        return None
    if isinstance(obj,dict):
        return {str(k):_json_safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(obj), indent=2, default=str, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _load():
    try:
        p = root() / "latest.json"
        sid = json.loads(p.read_text(encoding="utf-8"))["id"]
        if not re.fullmatch(r"[a-f0-9]{12}", sid):
            return None, None
        folder = root() / sid
        return folder, json.loads((folder / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return None, None


def _case_id(values):
    return str((values or {}).get(MARKER) or "")


def is_case(values):
    marker = _case_id(values)
    if not marker:
        return False
    with LOCK:
        _, m = _load()
        return bool(m and any(c["id"] == marker and c["lora"] == values.get("LORA_NAME") for c in m["cases"]))


def krea_matrix():
    """One factor at a time around known 12 GB replay recipes; not a full factorial."""
    base = dict(FAMILY_PRECISION="Refined INT4", BLOCKS_SWAP="26",
                KREA2_TRAINING_METHOD="Global replay", KREA2_SELECTIVE_BLOCK_CHECK=True,
                NETWORK_DIM="32", NETWORK_ALPHA="32", DATASET_MEGAPIXELS="1.0",
                OPTIMIZER_TYPE="muon_me", FAMILY_EMA="0.98 (recommended)")
    cases = []
    def add(label, **changes):
        cases.append((label, {**base, **changes}))
    add("refined-muon-me")
    for opt, args in (
        ("adamw", ""), ("adamw8bit", ""), ("pagedadamw8bit", ""),
        ("muon", ""), ("polaris_me", ""), ("polora", ""),
        ("lora_tsd", "research_r13=compact budget=snr_inv"),
        ("adafactor", ""), ("lion8bit", ""), ("ademamix8bit", ""),
        ("prodigyplus", ""), ("came", ""),
    ):
        add("optimizer-"+opt, OPTIMIZER_TYPE=opt, OPTIMIZER_ARGS=args)
    for cap in (512, 1024, 1536, 2048):
        add("puresoap-"+str(cap), OPTIMIZER_TYPE="puresoap", PURESOAP_BOUND=str(cap),
            OPTIMIZER_ARGS=f"max_precond_dim={cap} precondition_frequency=10 weight_decay=0.01",
            LEARNING_RATE="0.00025")
    for rank in (8, 16, 64):
        add("rank-"+str(rank), NETWORK_DIM=str(rank), NETWORK_ALPHA=str(rank))
    for mp in ("0.25", "0.5", "0.75"):
        add("mp-"+mp, DATASET_MEGAPIXELS=mp)
    for batch in (2, 4):
        add("batch-"+str(batch), BATCH_SIZE=str(batch))
    add("ema-off", FAMILY_EMA="Off")
    add("ema-cpu", FAMILY_EMA_CPU=True)
    add("replay-nonselective", KREA2_SELECTIVE_BLOCK_CHECK=False)
    add("standard", KREA2_TRAINING_METHOD="Standard", KREA2_SELECTIVE_BLOCK_CHECK=False)
    add("preview-off", SAMPLE_ENABLED=False)
    add("accum-4", GRADIENT_ACCUMULATION="4")
    add("refined-swap24", BLOCKS_SWAP="24")
    add("refined-swap22", BLOCKS_SWAP="22")
    add("refined-auto", BLOCKS_SWAP="Auto (detect from GPU)")
    add("native-int8", FAMILY_PRECISION="INT8 (8-bit, fastest)")
    add("native-int8-auto", FAMILY_PRECISION="INT8 (8-bit, fastest)", BLOCKS_SWAP="Auto (detect from GPU)")
    add("native-int8-22", FAMILY_PRECISION="INT8 (8-bit, fastest)", BLOCKS_SWAP="22")
    add("bf16-auto", FAMILY_PRECISION="bf16 (full precision)", BLOCKS_SWAP="Auto (detect from GPU)")
    add("joint-auto", FAMILY_PRECISION="Auto (fits your free VRAM)", BLOCKS_SWAP="Auto (detect from GPU)")
    add("observed-puresoap-1536-auto", OPTIMIZER_TYPE="puresoap", PURESOAP_BOUND="1536",
        OPTIMIZER_ARGS="max_precond_dim=1536 precondition_frequency=10 weight_decay=0.01",
        LEARNING_RATE="0.00025", BLOCKS_SWAP="Auto (detect from GPU)")
    # Exactly one high-resolution data point, after the ordinary Krea 2 suite.
    add("mp-1.5-stress", DATASET_MEGAPIXELS="1.5", NETWORK_DIM="16", NETWORK_ALPHA="16", SAMPLE_ENABLED=False)
    return cases


def other_matrix(desc):
    """Baseline and rank/area variation for locally configured still-image families."""
    from fizgig.families.launch import PRECISION_LABELS
    keys = tuple(desc.precisions or ())
    p = "int8" if "int8" in keys else "bf16" if "bf16" in keys else (keys[0] if keys else "auto")
    label = {**PRECISION_LABELS, **(desc.precision_labels or {})}.get(p, p)
    base = dict(FAMILY_PRECISION=label, BLOCKS_SWAP="Auto (detect from GPU)",
                NETWORK_DIM="16", NETWORK_ALPHA="16", DATASET_MEGAPIXELS="0.5",
                OPTIMIZER_TYPE="adamw8bit")
    return [("baseline", base), ("rank32-mp1", {**base, "NETWORK_DIM":"32",
             "NETWORK_ALPHA":"32", "DATASET_MEGAPIXELS":"1.0"})]


def generate_dataset(folder):
    from PIL import Image, ImageDraw
    import random
    folder.mkdir(parents=True, exist_ok=False)
    # Eight per aspect ratio; exact counts divisible by 2 and 4.
    # Preserve the original aspect ratios with enough source pixels for the
    # single 1.5 MP case without disabling No Upscale or changing datasets.
    for i in range(IMAGES):
        w, h = ((1280,1280), (1600,1120), (1120,1600))[i//8]
        rng = random.Random(7109+i)
        image = Image.new("RGB", (w,h), tuple(rng.randrange(35,190) for _ in range(3)))
        draw = ImageDraw.Draw(image)
        for j in range(48):
            x, y = rng.randrange(w), rng.randrange(h)
            dx, dy = rng.randrange(20,w//3), rng.randrange(20,h//3)
            color = tuple(rng.randrange(256) for _ in range(3))
            box = (x,y,min(w-1,x+dx),min(h-1,y+dy))
            if j%2:
                draw.ellipse(box, fill=color)
            else:
                draw.rectangle(box, fill=color)
        stem = folder / f"geometry-{i:02d}"
        image.save(stem.with_suffix(".png"))
        stem.with_suffix(".txt").write_text(
            f"abstract geometric composition, colorful circles and rectangles, study number {i+1}",
            encoding="utf-8")


def _common():
    from fizgig.families.form import DEFAULTS
    return {**DEFAULTS, "MAX_TRAIN_EPOCHS":"1", "BATCH_SIZE":"1", "GRADIENT_ACCUMULATION":"1",
            "SEED":"42", "LEARNING_RATE":"0.0004", "LR_SCHEDULER":"constant",
            "COMPILE_BLOCKS":"Off", "POLORA_COMPILE":False, "SAVE_STATE":False,
            "SAVE_STATE_ON_TRAIN_END":False, "SAVE_EVERY_N_EPOCHS":"1", "SAVE_LATER":False,
            "ENABLE_CACHE":True, "ENABLE_BUCKET":True, "BUCKET_NO_UPSCALE":True,
            "SAMPLE_ENABLED":True, "SAMPLE_AT_FIRST":False, "SAMPLE_EVERY_N_EPOCHS":"1",
            "SAMPLE_PROMPT":"an abstract composition of colorful geometric shapes",
            "SAMPLE_WIDTH":"1024", "SAMPLE_HEIGHT":"1024", "SAMPLE_STEPS":"10", "SAMPLE_SEED":"1234",
            "SAMPLE_CFG_SCALE":"1.0", "SAMPLE_LATER":False,
            "VALIDATION_LOSS":False, "VALIDATION_HOLDOUT":False,
            "BEST_CHECKPOINT_MODE":"Off", "ADAPTIVE_LR":False,
            "FAMILY_TRAINING_ADAPTER":False}


def estimate(cases):
    # Planning estimate only: 4.5 s/image at 1 MP on the user's 4070 Ti
    # plus model load/cache/preview/save and the queue's 10 s inter-run delay.
    low = high = 0.
    for c in cases:
        v = c["values"]
        mp = float(v["DATASET_MEGAPIXELS"])
        speed = 4.5 * (0.65 + 0.35*mp)
        if c["family"] != "krea2":
            speed *= 1.2
        low += IMAGES*speed + 55
        high += IMAGES*speed*2.0 + 180
        if v.get("SAMPLE_AT_FIRST"):
            low += 10
            high += 60
    return {"low_minutes":round(low/60), "high_minutes":round(high/60),
            "assumption":"4070 Ti reference, 4.5 s/image; 55–180 s fixed overhead/run; OOM and cold caches vary"}


def begin(families, *, hardware=None, revision=None):
    """families: installed descriptions, determined by server; no model downloads."""
    with LOCK:
        sid = uuid.uuid4().hex[:12]
        folder = root() / sid
        folder.mkdir(parents=True, exist_ok=False)
        generate_dataset(folder / "dataset")
        cases = []
        # Start with the Krea 2 reference when available: the sampling and
        # gradient regression was observed on that family. Keep all other
        # families in their original registry order.
        for desc in sorted(families, key=lambda d: d.key != "krea2"):
            matrix = krea_matrix() if desc.key == "krea2" else other_matrix(desc)
            for label, changes in matrix:
                i = len(cases)+1
                lora = f"vcal-{sid}-{i:03d}-{desc.key}-{label}".replace(".", "p")
                ident = f"{sid}:{i}"
                out = folder / "outputs" / lora
                values = {**_common(), **changes, "LORA_NAME":lora, "LORA_OUTPUT_DIR":str(out), MARKER:ident}
                if i == 1:
                    values.update(SAMPLE_ENABLED=True, SAMPLE_AT_FIRST=True, SAMPLE_EVERY_N_EPOCHS="1")
                cases.append(dict(id=ident, lora=lora, family=desc.key, label=label, values=values,
                                  image_folder=str(folder/"dataset"), output_dir=str(out), status="queued"))
        if not cases:
            raise ValueError("No locally configured photo models are available.")
        report = dict(schema=SCHEMA, id=sid, created_at=time.time(), revision=revision,
                      hardware=hardware, dataset_images=IMAGES, estimate=estimate(cases), cases=cases)
        _write(folder/"report.json",report)
        _write(root()/"latest.json",{"id":sid})
        _final_log(folder,report)
        return cases, summary()


def _observations(path):
    rows = []
    if path and Path(path).is_file():
        try:
            lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return rows
        for line in lines:
            if "[calibration-json] " in line:
                try:
                    row = json.loads(line.split("[calibration-json] ",1)[1])
                    if isinstance(row,dict):
                        rows.append(row)
                except ValueError:
                    pass
    return rows


def _final_log(folder, report):
    path = folder/"final.log"
    tmp = path.with_suffix(".log.tmp")
    with tmp.open("w", encoding="utf-8") as out:
        out.write("Fizgig VRAM calibration; all memory values GiB unless named bytes.\n")
        out.write(json.dumps({k:v for k,v in report.items() if k!="cases"}, indent=2, default=str)+"\n")
        for c in report["cases"]:
            out.write("\n=== "+c["family"]+" / "+c["label"]+" / "+c["status"]+" ===\n")
            out.write(json.dumps(c,indent=2,default=str)+"\n")
            p = folder/"logs"/(c["lora"]+".log")
            if p.is_file():
                out.write("--- trainer log ---\n")
                with p.open(encoding="utf-8",errors="replace") as src:
                    shutil.copyfileobj(src,out)
    os.replace(tmp,path)


def result(values, status, *, reason="", stats=None, log_path=None, progress=None, elapsed=None):
    """Persist every outcome. Only remove our own disposable LoRA weights after a finished run."""
    marker = _case_id(values)
    if not marker:
        return
    with LOCK:
        folder, report = _load()
        if report is None:
            return
        c = next((c for c in report["cases"] if c["id"]==marker and c["lora"]==values.get("LORA_NAME")),None)
        if c is None or c["status"] in TERMINAL:
            return
        c.update(status=status, reason=reason, ended_at=time.time(), elapsed_seconds=elapsed,
                 telemetry=stats or {}, progress=progress or {}, observations=_observations(log_path))
        if log_path and Path(log_path).is_file():
            dest = folder/"logs"/(c["lora"]+".log")
            dest.parent.mkdir(exist_ok=True)
            try:
                shutil.copyfile(log_path,dest)
                c["log"] = str(dest.relative_to(folder))
            except OSError as exc:
                c["log_copy_error"] = str(exc)
        if all(row["status"] in TERMINAL for row in report["cases"]):
            report["completed_at"] = time.time()
            report["wall_seconds"] = report["completed_at"]-report["created_at"]
        _write(folder/"report.json",report)
        _final_log(folder,report)
        if status=="finished":
            # Per-case output path is generated by us, never taken from a caller.
            d = folder/"outputs"/c["lora"]
            for name in (c["lora"]+".safetensors",c["lora"]+"-000001.safetensors"):
                try:
                    (d/name).unlink(missing_ok=True)
                except OSError:
                    pass


def reconcile(items):
    """A restart never relaunches an interrupted benchmark case silently."""
    with LOCK:
        folder, report = _load()
        if report is None:
            return
        pending = {_case_id(i.get("values")) for i in items}
        for c in report["cases"]:
            if c["status"] == "queued" and c["id"] not in pending:
                logs = sorted((root().parent/"logs").glob("*_"+c["lora"][:80]+".log"))
                result(c["values"],"interrupted",reason="Application restarted before case outcome was recorded",
                       log_path=str(logs[-1]) if logs else None)


def summary():
    with LOCK:
        folder, report = _load()
        if report is None:
            return None
        cases = report["cases"]
        counts = {}
        for c in cases:
            counts[c["status"]] = counts.get(c["status"],0)+1
        done = sum(c["status"] in TERMINAL for c in cases)
        return dict(id=report["id"], total=len(cases), done=done, counts=counts,
                    complete=done==len(cases), estimate=report["estimate"],
                    wall_seconds=report.get("wall_seconds"),
                    report=str(folder/"report.json"), log=str(folder/"final.log"))
