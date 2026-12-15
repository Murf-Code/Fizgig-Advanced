"""The run's per-step loss for the web UI's loss graph, and the "Sample now" / "Save now" requests it can make.

Loss: `<output_dir>/.fizgig_loss_<output_name>.jsonl`, one line a step - {"s": step, "e": epoch, "l": loss, "lr": lr} -
written in small batches. A run starting at step N first keeps only the lines up to N: a fresh run (N = 0) starts the
file empty, a resumed one carries on its own curve without the steps it is about to redo.

Requests: the web UI (or anything) drops `.sample_now` / `.save_now` / `.reclaim_now` into the output folder, as `.pause_requested` is
dropped for Pause; the trainer takes each once, after an optimizer step.
"""
import json
import os
from collections import OrderedDict
from copy import deepcopy
import threading

FLUSH_EVERY = 20


def loss_path(output_dir, output_name):
    return os.path.join(output_dir, f".fizgig_loss_{output_name}.jsonl")


def graph_path(output_dir, output_name):
    """Older progressive runs only wrote the research log in their dedicated work directory."""
    path = loss_path(output_dir, output_name)
    folder = os.path.normpath(output_dir)
    if (output_name.startswith("Progressive-") and os.path.basename(folder) == "Progressive"
            and os.path.basename(os.path.dirname(folder)) == output_name and not os.path.isfile(path)):
        return os.path.join(folder, "work", "steps.jsonl")
    return path


class StepLog:
    def __init__(self, output_dir, output_name, start_step=0):
        self.path = loss_path(output_dir, output_name)
        self.buf = []
        kept = []
        if start_step > 0:
            try:
                with open(self.path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            if int(json.loads(line)["s"]) <= start_step:
                                kept.append(line if line.endswith("\n") else line + "\n")
                        except (ValueError, KeyError, TypeError):
                            continue
            except OSError:
                pass
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                f.writelines(kept)
        except OSError:
            self.path = None                 # a read-only folder: the graph is simply not there

    def add(self, step, epoch, loss, lr=None):
        if self.path is None:
            return
        rec = {"s": int(step), "e": int(epoch), "l": round(float(loss), 6)}
        if lr is not None:
            rec["lr"] = float(f"{lr:.6g}")
        self.buf.append(json.dumps(rec) + "\n")
        if len(self.buf) >= FLUSH_EVERY:
            self.flush()

    def add_stage(self, step, label, optimizer, rank=None):
        if self.path is not None:
            record = dict(k="stage", s=step, label=label, optimizer=optimizer)
            if rank is not None:
                record["rank"] = int(rank)
            self.buf.append(json.dumps(record) + "\n")
            self.flush()

    def add_polora(self, step, factor_size, magnitude):
        """PoLoRA's average factor size ((avg sigma_A + avg sigma_B) / 2) and effective magnitude:
        {"k": "pf", "s", "f", "m"}. No "l", so step readers skip it."""
        if self.path is None:
            return
        self.buf.append(json.dumps({"k": "pf", "s": int(step), "f": float(f"{factor_size:.6g}"),
                                    "m": float(f"{magnitude:.6g}")}) + "\n")

    def add_validation(self, step, epoch, loss, per_t=None, seconds=None, seg=0, groups=None, phase=None):
        """A fixed validation check: {"k": "val", "s", "e", "v": mean, "vt": [per timestep], "vg": [per group],
        "sec"}. It has no "l", so anything reading only step lines skips it. "vg" is there only with 2 or 3
        validation groups (a group with nothing to score is null). Written straight away (one a check)."""
        if self.path is None:
            return
        rec = {"k": "val", "s": int(step), "e": int(epoch), "v": round(float(loss), 6)}
        if per_t:
            rec["vt"] = [round(float(x), 6) for x in per_t]
        if groups:
            rec["vg"] = [None if x is None else round(float(x), 6) for x in groups]
        if seconds is not None:
            rec["sec"] = round(float(seconds), 1)
        if seg:                      # a new section of the validation line (what's checked changed on a resume)
            rec["seg"] = int(seg)
        if phase == "stage_baseline":
            rec["phase"] = phase
        self.buf.append(json.dumps(rec) + "\n")
        self.flush()

    def add_difficult_images(self, step, epoch, stage, summary):
        """One completed-epoch observation; native step-log rollback also rolls back this graph."""
        if self.path is None:
            return
        rec = dict(k="difficult_images", s=int(step), e=int(epoch), stage=int(stage), summary=summary)
        self.buf.append(json.dumps(rec, allow_nan=False) + "\n")
        self.flush()

    def add_handoff_validation(self, step, stage, phase, loss, per_t, groups, *, snapshot, seg=0):
        """Diagnostic only: separate from ordinary validation and decisions."""
        if self.path is None:
            return
        rec = dict(k="handoff_validation", s=int(step), stage=int(stage), phase=phase,
                   v=round(float(loss), 9), vt=list(per_t or []), vg=list(groups or []),
                   snapshot=snapshot, seg=int(seg))
        self.buf.append(json.dumps(rec) + "\n")
        self.flush()

    def add_stop(self, step, epoch, best_step, best_epoch, best):
        """Early stop (training/early_stop.py): {"k": "stop", "s", "e", "bs": best step, "be": its epoch, "v": its
        validation loss} - where the run stopped and the check whose LoRA is the final one. Written straight away."""
        if self.path is None:
            return
        self.buf.append(json.dumps({"k": "stop", "s": int(step), "e": int(epoch), "bs": int(best_step),
                                    "be": int(best_epoch), "v": round(float(best), 6)}) + "\n")
        self.flush()

    def flush(self):
        if self.path is None or not self.buf:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.writelines(self.buf)
        except OSError:
            pass
        self.buf = []


def take_request(output_dir, what):
    """True once when `.sample_now` / `.save_now` (what = "sample" / "save") is waiting; the flag is removed."""
    p = os.path.join(output_dir, f".{what}_now")
    if not os.path.exists(p):
        return False
    try:
        os.remove(p)
    except OSError:
        return False                         # already taken (or not ours to remove): don't act twice
    return True


def epoch_means(rows):
    """[[last step of the epoch, epoch, mean raw loss], ...] - one point an epoch."""
    out, cur, acc = [], None, []
    for r in list(rows) + [None]:
        if r is None or r[1] != cur:
            if acc:
                out.append([acc[-1][0], cur, round(sum(a[2] for a in acc) / len(acc), 6)])
            if r is None:
                break
            cur, acc = r[1], []
        acc.append(r)
    return out


def running_avg(rows):
    """kohya's avr_loss (train_util LossRecorder): the first epoch the mean of every step so far; after that a window
    of one epoch's steps, each step position's newest loss replacing the one before. [[step, avg], ...]"""
    out, slots, total, first, cur, pos = [], [], 0.0, None, None, 0
    for r in rows:
        if first is None:
            first = r[1]
        if r[1] != cur:
            cur, pos = r[1], 0
        else:
            pos += 1
        if cur == first or not slots:
            slots.append(r[2])
            total += r[2]
        else:
            i = pos % len(slots)
            total += r[2] - slots[i]
            slots[i] = r[2]
        out.append([r[0], round(total / len(slots), 6)])
    return out


def _thin(seq, max_points):
    k = max(1, -(-len(seq) // max(1, max_points)))
    out = seq[::k]
    if seq and out[-1] is not seq[-1]:
        out.append(seq[-1])
    return out


def _read_uncached(path, max_points=4000):
    """The graph's data: {"points": [[step, epoch, loss, lr], ...] (every k-th when longer than max_points, the
    last always kept), "epochs": [[epoch, first step], ...], "steps": total, and the trend views, worked out from
    every step: "epoch_mean", "running_avg" and "val"
    ([[step, epoch, loss, [per timestep]], ...], the fixed validation checks), "val_groups" (the checks of a run
    with 2 or 3 validation groups: [[step, epoch, [mean of each group], seg], ...], [] otherwise - the "val" rows
    keep their shape), and "stop": where an early stop finished the run ({step, epoch, best_step, best_epoch,
    best}) or None}."""
    stages, handoff, difficult = [], [], []
    rows, val, stop, pf, vgroups = [], [], None, [], []
    progressive = os.path.basename(path) == "steps.jsonl"
    default_lr = None
    if progressive:
        try:
            with open(os.path.join(os.path.dirname(path), "config.json"), encoding="utf-8") as config:
                settings = json.load(config)
            if settings.get("optimizer") == "MuonME":
                default_lr = float(settings["lr"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if progressive and "step" in d:
                        rows.append([int(d["step"]), int(d["epoch"]), float(d["loss"]), d.get("lr", default_lr)])
                        continue
                    if d.get("k") == "stage":
                        stage = [int(d["s"]), str(d["label"]), str(d["optimizer"])]
                        if d.get("rank") is not None:
                            stage.append(int(d["rank"]))
                        stages.append(stage)
                        continue
                    if d.get("k") == "stop":
                        stop = {"step": int(d["s"]), "epoch": int(d["e"]), "best_step": int(d["bs"]),
                                "best_epoch": int(d["be"]), "best": float(d["v"])}
                        continue
                    if d.get("k") == "pf":
                        pf.append([int(d["s"]), float(d["f"]), float(d["m"])])
                        continue
                    if d.get("k") == "difficult_images":
                        difficult.append(dict(step=int(d["s"]), epoch=int(d["e"]), stage=int(d["stage"]), **d["summary"]))
                        continue
                    if d.get("k") == "handoff_validation":
                        handoff.append(dict(step=int(d["s"]), stage=int(d["stage"]), phase=str(d["phase"]),
                                            loss=float(d["v"]), per_t=d.get("vt") or [], groups=d.get("vg") or [],
                                            snapshot=d.get("snapshot"), seg=int(d.get("seg") or 0)))
                        continue
                    if d.get("k") == "val":
                        phase = d.get("phase")
                        seg = int(d.get("seg") or 0)
                        val.append([int(d["s"]), int(d["e"]), float(d["v"]), d.get("vt") or []]
                                   + ([seg, phase] if phase == "stage_baseline" else [seg] if seg else []))
                        if d.get("vg"):
                            vgroups.append([int(d["s"]), int(d["e"]),
                                            [None if x is None else float(x) for x in d["vg"]],
                                            seg] + ([phase] if phase == "stage_baseline" else []))
                        continue
                    rows.append([int(d["s"]), int(d["e"]), float(d["l"]), d.get("lr")])
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
    except OSError:
        return None
    # Historical runs: infer only the unambiguous duplicate directly before
    # an actual later-stage start, never across different validation snapshots.
    starts = {s[0] - 1 for s in stages if s[1].startswith("Stage ") and not s[1].startswith("Stage 1 ·")}
    for step in starts:
        pair = [p for p in val if p[0] == step]
        if len(pair) != 2 or pair[0][1] != pair[1][1] or len(pair[1]) > 5:
            continue
        if (pair[0][4] if len(pair[0]) > 4 else 0) != (pair[1][4] if len(pair[1]) > 4 else 0):
            continue
        if len(pair[1]) == 4:
            pair[1].append(0)
        pair[1].append("stage_baseline")
        groups = [g for g in vgroups if g[0] == step and g[1] == pair[1][1]]
        if len(groups) == 2 and len(groups[1]) == 4:
            groups[1].append("stage_baseline")
    epochs, last = [], None
    for r in rows:
        if r[1] != last:
            epochs.append([r[1], r[0]])
            last = r[1]
    k = max(1, -(-len(rows) // max_points))
    # every k-th step, plus every step that carries a learning rate: the rate is recorded only now and then (every
    # 20th step), and a stride that misses those steps would leave the graph with no LR line at all
    pts = [r for i, r in enumerate(rows) if i % k == 0 or r[3] is not None]
    if rows and pts[-1] is not rows[-1]:
        pts.append(rows[-1])
    return {"points": pts, "epochs": epochs, "steps": len(rows), "stride": k, "epoch_mean": epoch_means(rows),
            "running_avg": _thin(running_avg(rows), max_points), "val": val, "val_groups": vgroups, "stop": stop,
            "polora": _thin(pf, max_points), **({"stages": stages} if stages else {}),
            **({"handoff_validation": handoff} if handoff else {}),
            **({"difficult_images": difficult} if difficult else {})}

_READ_CACHE_MAX = 4
_READ_CACHE_MAX_BYTES = 16 * 2**20
_READ_CACHE_MAX_POINTS = 100_000
_read_cache = OrderedDict()
_read_cache_lock = threading.Lock()


def _read_stamp(path):
    try:
        st = os.stat(path)
        return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size
    except OSError:
        return None


def read(path, max_points=4000):
    """Read exact graph history; reuse the complete calculation only for an unchanged file.

    Callers can add run-specific metadata or mutate results without touching the cache.
    Changed logs are fully recomputed, including append, rotation, truncate and resume.
    """
    stamp = _read_stamp(path)
    key = (os.path.normcase(os.path.abspath(path)), max_points)
    with _read_cache_lock:
        cached = _read_cache.get(key)
        if stamp is not None and cached and cached[0] == stamp:
            _read_cache.move_to_end(key)
        else:
            _read_cache.pop(key, None)
            cached = None
    if cached is not None:
        return deepcopy(cached[1])
    result = _read_uncached(path, max_points)
    if result is not None and stamp is not None and stamp[-1] <= _READ_CACHE_MAX_BYTES:
        n = sum(len(result[k]) for k in ("points", "epochs", "epoch_mean", "running_avg", "val", "val_groups", "polora"))
        if n <= _READ_CACHE_MAX_POINTS and stamp == _read_stamp(path):
            entry = (stamp, deepcopy(result))
            with _read_cache_lock:
                _read_cache[key] = entry
                _read_cache.move_to_end(key)
                while len(_read_cache) > _READ_CACHE_MAX:
                    _read_cache.popitem(last=False)
    return result
