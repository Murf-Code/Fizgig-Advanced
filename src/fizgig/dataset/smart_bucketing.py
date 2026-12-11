"""Versioned Smart Bucketing plans for fixed-batch still-image datasets.

Plans are computed once at launch, embedded in the dataset TOML, and consumed
unchanged by preflight, encoders and training. No source image is modified.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os

VERSION = 1
MIN_AREA = .85
MIN_CROP = .95


def crop_fraction(source, dest):
    # Fraction of source area retained by a cover resize + center crop.
    a, b = source[0] / source[1], dest[0] / dest[1]
    return min(a / b, b / a)


def acceptable(source, base, dest, min_area, min_crop):
    # No additional upscaling, even when the baseline permits upscaling.
    # With log input, source is only the baseline geometry, not the original.
    w, h = dest
    return (min(dest) > 0 and w <= base[0] and h <= base[1]
            and w * h >= min_area * base[0] * base[1]
            and crop_fraction(source, dest) >= min_crop * crop_fraction(source, base))


def batches(assignments, batch):
    return sum(math.ceil(n / batch) for n in Counter(assignments).values())


def summary(rows, assigned, batch):
    counts = Counter(assigned)
    steps = batches(assigned, batch)
    hist = Counter()
    for n in counts.values():
        q, r = divmod(n, batch)
        if q:
            hist[batch] += q
        if r:
            hist[r] += 1
    areas = [d[0] * d[1] / (b[0] * b[1]) for (_, b), d in zip(rows, assigned)]
    crops = [min(1.0, crop_fraction(s, d) / crop_fraction(s, b))
             for (s, b), d in zip(rows, assigned)]
    return dict(items=len(rows), buckets=len(counts), steps=steps,
                utilization=len(rows) / (steps * batch), batch_histogram=dict(sorted(hist.items())),
                changed=sum(b != d for (_, b), d in zip(rows, assigned)),
                mean_area_retained=sum(areas) / len(rows), min_area_retained=min(areas),
                mean_relative_crop_retained=sum(crops) / len(rows), min_relative_crop_retained=min(crops),
                mean_megapixels=sum(w * h for w, h in assigned) / len(rows) / 1e6)


def coarse(rows, batch, step, multiple, min_area, min_crop):
    grid = step * multiple
    out = []
    for source, base in rows:
        dest = tuple(x // grid * grid for x in base)
        out.append(dest if acceptable(source, base, dest, min_area, min_crop) else base)
    return out if batches(out, batch) < batches([b for _, b in rows], batch) else [b for _, b in rows]


def hybrid(rows, batch, min_area, min_crop):
    """Keep existing complete batches; merge only tails with compatible geometry.

    Greedy, deterministic, bounded candidate search. This is a heuristic, not an
    optimal packing proof. A merge reduces two partial chunks to one, and no
    image is duplicated or discarded. Per-image constraints use original bases.
    """
    out = [b for _, b in rows]
    by_shape = defaultdict(list)
    for i, b in enumerate(out):
        by_shape[b].append(i)
    tails = [ids[-(len(ids) % batch):] for _, ids in sorted(by_shape.items()) if len(ids) % batch]
    # Similar areas near each other; search both aspect and area orderings in separate trials.
    def trial(order):
        pending = sorted(tails, key=lambda ids: (order(rows[ids[0]][1]), rows[ids[0]][1], ids[0]))
        result = out.copy()
        while pending:
            group = pending.pop(0)
            dest = rows[group[0]][1]
            while len(group) < batch:
                best = None
                for j, other in enumerate(pending[:128]):
                    if len(group) + len(other) > batch:
                        continue
                    b = rows[other[0]][1]
                    d = min(dest[0], b[0]), min(dest[1], b[1])
                    joined = group + other
                    if not all(acceptable(*rows[i], d, min_area, min_crop) for i in joined):
                        continue
                    loss = sum(1 - d[0] * d[1] / math.prod(rows[i][1]) for i in joined)
                    score = (-len(joined), loss, d, j)
                    if best is None or score < best[0]:
                        best = score, j, d
                if best is None:
                    break
                _, j, dest = best
                group = group + pending.pop(j)
            for i in group:
                result[i] = dest
        return result
    candidates = [out, trial(lambda s: (math.prod(s), s[0] / s[1])),
                  trial(lambda s: (s[0] / s[1], math.prod(s)))]
    return min(candidates, key=lambda a: (batches(a, batch),
               sum(b != d for (_, b), d in zip(rows, a)),
               -sum(math.prod(d) for d in a)))



def repeat_hybrid(rows, batch, repeats, min_area, min_crop):
    """Merge compatible source groups using actual repeated batch counts.

    Every source still has exactly one cache geometry. Only move groups
    when the total number of physical batches strictly falls, including
    when the target is an existing third bucket. Complete native batches
    remain intact where possible; the fallback native plan is always valid.
    """
    assigned = [b for _,b in rows]
    def steps(n):
        return (n*repeats + batch-1)//batch
    # Rebuild after each successful merge so the next comparison reflects
    # the current inventory, not a stale tail count.
    for _ in range(min(len(rows), 128)):
        groups = defaultdict(list)
        for i,d in enumerate(assigned):
            groups[d].append(i)
        keys = sorted(groups, key=lambda d:(d[0]/d[1],math.prod(d),d))
        best = None
        for i,a in enumerate(keys):
            na = len(groups[a])
            if na*repeats % batch == 0:
                continue
            # Move the smallest number of whole sources needed to cover
            # the repeated tail. For repeats > batch, this can be one.
            ta = max(1, math.ceil((na*repeats % batch)/repeats))
            for b in keys[i+1:i+129]:
                nb = len(groups[b])
                if nb*repeats % batch == 0:
                    continue
                tb = max(1, math.ceil((nb*repeats % batch)/repeats))
                d = min(a[0],b[0]), min(a[1],b[1])
                ids = groups[a][-ta:] + groups[b][-tb:]
                if not all(acceptable(*rows[j],d,min_area,min_crop) for j in ids):
                    continue
                old = {k:len(groups.get(k,())) for k in {a,b,d}}
                new = dict(old)
                new[a] -= ta
                new[b] -= tb
                new[d] += ta+tb
                gain = sum(steps(n) for n in old.values())-sum(steps(n) for n in new.values())
                if gain <= 0:
                    continue
                loss = sum(1-math.prod(d)/math.prod(rows[j][1]) for j in ids)
                score = (-gain,loss,len(ids),d,i)
                if best is None or score < best[0]:
                    best = score,ids,d
        if best is None:
            break
        _,ids,d = best
        for j in ids:
            assigned[j] = d
    return assigned


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def header(path):
    from PIL import Image
    from fizgig.utils.upright import upright_size
    with Image.open(path) as image:
        return upright_size(image, path)


def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def make_plan(paths, selector, batch, repeats=1):
    """Use the tested hybrid. A repeated source must have one cache geometry."""
    names, rows = [], []
    for path in sorted(paths, key=lambda p: (stem(p), os.path.basename(p))):
        key = stem(path)
        if names and names[-1] == key:
            raise ValueError(f"Smart Bucketing: duplicate source stem {key}")
        size = header(path)
        base = selector.get_bucket_resolution(size)
        if min(base) <= 0:
            raise ValueError(f"Smart Bucketing: invalid native bucket for {key}")
        names.append(key)
        rows.append((size, tuple(base)))
    if not rows:
        return None
    native = [b for _, b in rows]
    # Divisible repeat counts can use a reduced logical packing size. For
    # other counts, try a source-level plan, then check actual repeated steps.
    effective = max(1, batch // repeats)
    dest = hybrid(rows, effective, MIN_AREA, MIN_CROP)
    def repeated_steps(assigned):
        return sum((n*repeats + batch-1)//batch for n in Counter(assigned).values())
    # A repeat count that does not divide the batch can leave a tail even
    # when the source-level packing size is 1. Evaluate actual repeated
    # steps instead of expanding every source into a large temporary list.
    candidates = [native, dest]
    if repeats > 1 and repeats % batch and batch % repeats:
        candidates.append(repeat_hybrid(rows, batch, repeats, MIN_AREA, MIN_CROP))
    dest = min(candidates, key=lambda a: (repeated_steps(a),
               sum(b != d for b,d in zip(native,a)), -sum(math.prod(d) for d in a)))
    return {"version": VERSION, "batch": batch, "repeats": repeats,
            "target": list(selector.resolution), "step": selector.reso_steps,
            "no_upscale": bool(selector.no_upscale),
            "items": {k: [list(s), list(b), list(d)] for k, (s, b), d in zip(names, rows, dest)}}


def decode(raw, *, batch, repeats, selector):
    if not raw:
        return None
    p = json.loads(raw)
    expected = (VERSION, batch, repeats, list(selector.resolution),
                selector.reso_steps, bool(selector.no_upscale))
    if not selector.no_upscale and len(selector.bucket_resolutions) == 1:
        raise ValueError("Smart Bucketing requires enabled aspect-ratio buckets")
    if tuple(p[k] for k in ("version", "batch", "repeats", "target", "step", "no_upscale")) != expected:
        raise ValueError("Smart Bucketing plan settings changed; rebuild the launch plan")
    if not isinstance(p["items"], dict) or not p["items"]:
        raise ValueError("Empty Smart Bucketing plan")
    for key, row in p["items"].items():
        if not isinstance(key, str) or len(row) != 3 or any(
                len(s) != 2 or any(type(x) is not int or x <= 0 for x in s) for s in row):
            raise ValueError("Malformed Smart Bucketing resolution")
        source, base, dest = map(tuple, row)
        if (base != selector.get_bucket_resolution(source)
                or any(v % selector.reso_steps for v in dest)
                or not acceptable(source, base, dest, MIN_AREA, MIN_CROP)):
            raise ValueError(f"Invalid Smart Bucketing assignment for {key}")
    return p


def validate_inventory(plan, paths):
    if plan is None:
        return
    actual = {}
    for path in paths:
        key = stem(path)
        if key in actual:
            raise ValueError(f"Smart Bucketing: duplicate source {key}")
        actual[key] = list(header(path))
    expected = {k: v[0] for k, v in plan["items"].items()}
    if actual != expected:
        raise ValueError("Smart Bucketing: image inventory or dimensions changed after planning; start again to rebuild")


def resolution(plan, key, size):
    row = plan["items"].get(key)
    if row is None or tuple(row[0]) != tuple(size):
        raise ValueError(f"Smart Bucketing: {key} is not in the frozen resolution plan at this size")
    return tuple(row[2])


def report(plan):
    rows = [(tuple(s), tuple(b)) for s, b, _ in plan["items"].values()
            for _repeat in range(plan["repeats"])]
    dest = [tuple(d) for _, _, d in plan["items"].values()
            for _repeat in range(plan["repeats"])]
    before = summary(rows, [b for _, b in rows], plan["batch"])
    after = summary(rows, dest, plan["batch"])
    return before, after


def report_line(plan):
    before, after = report(plan)
    hist = ", ".join(f"{size}x:{count}" for size, count in after["batch_histogram"].items())
    return (f"[smart buckets] {after['items']} items; {before['buckets']} -> {after['buckets']} buckets; "
            f"{before['steps']} -> {after['steps']} batches; utilization "
            f"{before['utilization']:.1%} -> {after['utilization']:.1%}; "
            f"mean area retained {after['mean_area_retained']:.2%}; batch sizes {hist}")


def snapshot(config):
    """The actual assignments, not just a hash, travel with the checkpoint."""
    rows = [[d.get("item_prefix", ""), json.loads(d["smart_bucket_plan"]) if d.get("smart_bucket_plan") else None]
            for d in config.get("datasets", [])]
    return rows if any(p is not None for _, p in rows) else None


def signature(config):
    """Path-independent identity of the frozen plans and dataset block order."""
    rows = snapshot(config)
    return hashlib.sha256(pack(rows).encode("utf-8")).hexdigest() if rows is not None else None


def require_resume(saved, current):
    if saved != current and (saved is not None or current is not None):
        raise ValueError("Smart Bucketing checkpoint layout changed. Restore the saved dataset, batch size and "
                         "Smart Bucketing setting, or start a new run from LoRA weights.")


def prepare_toml(text, desc, held_paths, *, saved_plans=None):
    """Plan each independent still-image dataset after hold-out selection."""
    import toml
    from fizgig.dataset.image_dataset import BucketSelector, glob_images
    from fizgig.training.holdout import held_stems
    config = toml.loads(text)
    general = config.get("general", {})
    messages = []
    datasets = config.get("datasets", [])
    if saved_plans is not None:
        if (not isinstance(saved_plans, list) or len(saved_plans) != len(datasets)
                or [row[0] for row in saved_plans] != [d.get("item_prefix", "") for d in datasets]):
            raise ValueError("Smart Bucketing checkpoint dataset blocks changed")
    for index, ds in enumerate(datasets):
        opts = {**general, **ds}
        batch, repeats = int(opts.get("batch_size", 1)), int(opts.get("num_repeats", 1))
        if batch <= 1 or not opts.get("enable_bucket", False):
            continue
        if opts.get("control_directory") or opts.get("extra_reference_directory"):
            continue
        folder = ds["image_directory"]
        if not os.path.isdir(folder):
            messages.append(f"[smart buckets] {folder}: generated or missing folder; native buckets retained")
            continue
        paths = glob_images(folder, caption_extension=opts.get("caption_extension"))
        held = held_stems(general.get("holdout_file"), folder, held_paths)
        paths = [p for p in paths if stem(p) not in held]
        selector = BucketSelector(tuple(opts["resolution"]), True,
                                  opts.get("bucket_no_upscale", False), desc.bucket_step)
        if saved_plans is None:
            p = make_plan(paths, selector, batch, repeats)
        else:
            # Keep the checkpoint's exact assignment even if future optimization
            # heuristics would select another equally good layout.
            saved = saved_plans[index][1]
            p = decode(pack(saved), batch=batch, repeats=repeats, selector=selector) if saved is not None else None
            validate_inventory(p, paths)
        if p is not None:
            ds["smart_bucket_plan"] = pack(p)
            messages.append(report_line(p))
    return toml.dumps(config) if signature(config) else text, messages
