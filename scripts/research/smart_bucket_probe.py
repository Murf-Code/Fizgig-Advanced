"""Read-only CPU experiment for still-image resolution bucketing (not the trainer)."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import random


def native(size, target, step, no_upscale):
    """Mirror BucketSelector.get_bucket_resolution for valid still dimensions."""
    w, h = size
    area = target[0] * target[1]
    if min(w, h) < step:
        raise ValueError(f"Image too small for model alignment: {size}")
    if no_upscale and w * h <= area:
        return w // step * step, h // step * step
    root = math.isqrt(area)
    sizes = set()
    for x in range(root // 2 // step * step, root + step, step):
        y = area // x // step * step
        sizes.update(((x, y), (y, x)))
    return min(sorted(sizes), key=lambda s: abs(s[0] / s[1] - w / h))


from sys import path as _sys_path
_sys_path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fizgig.dataset.smart_bucketing import crop_fraction, acceptable, batches, summary, coarse, hybrid


def read_log(path, expected_items, expected_steps, batch, repeats):
    if repeats != 1:
        raise ValueError("Log input already counts repeated items; use --repeats 1")
    pattern = re.compile(r"bucket: \((\d+),\s*(\d+)\), count: (\d+)")
    total = re.compile(r"total batches: (\d+)")
    groups, current = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.search(line)
        if m:
            w, h, n = map(int, m.groups())
            current.extend([((w, h), (w, h))] * n)
        m = total.search(line)
        if m:
            if (current and int(m[1]) == batches([b for _, b in current], batch)
                    and (expected_items is None or len(current) == expected_items)
                    and (expected_steps is None or int(m[1]) == expected_steps)):
                groups.append(current)
            current = []
    if len(groups) != 1:
        raise ValueError(f"Expected one matching still-image bucket block, found {len(groups)}; use a single-run log")
    return groups[0]


def read_folder(path, target, step, no_upscale, exclude, repeats):
    from PIL import Image
    # Research inventory, not a replacement for Fizgig's own dataset discovery.
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
    excluded = set(exclude)
    rows = []
    for f in sorted(path.iterdir(), key=lambda p: p.name):
        if not f.is_file() or f.suffix.lower() not in extensions or f.name in excluded:
            continue
        with Image.open(f) as im:
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError(f"Animated image not supported: {f.name}")
            s = im.size
        rows.extend([(s, native(s, target, step, no_upscale))] * repeats)
    return rows


def compare(rows, batch, step):
    base = [b for _, b in rows]
    report = {"native": summary(rows, base, batch)}
    for min_area, min_crop in ((.95, .99), (.90, .98), (.85, .95)):
        label = f"area{int(min_area*100)}_crop{int(min_crop*100)}"
        for method, assigned in (("grid2", coarse(rows, batch, step, 2, min_area, min_crop)),
                                 ("grid4", coarse(rows, batch, step, 4, min_area, min_crop)),
                                 ("hybrid", hybrid(rows, batch, min_area, min_crop))):
            report[f"{method}_{label}"] = summary(rows, assigned, batch)
    return report


def self_test():
    assert native((800, 801), (992, 992), 16, True) == (800, 800)
    assert native((2000, 2000), (992, 992), 16, True) == (992, 992)
    rows = [((800, 800), (800, 800))] * 8 + [((w, 704), (w, 704)) for w in (800, 816, 832, 848)]
    a = hybrid(rows, 4, .90, .94)
    assert a[:8] == [b for _, b in rows[:8]]
    assert batches(a, 4) == 3 and len(a) == len(rows)
    assert a == hybrid(rows, 4, .90, .94)
    assert hybrid(rows, 1, .90, .94) == [b for _, b in rows]
    far = [((400, 800), (400, 800)), ((800, 400), (800, 400))]
    assert hybrid(far, 4, .85, .95) == [b for _, b in far]
    rng = random.Random(42)
    for _ in range(40):
        rows = []
        for _ in range(rng.randint(1, 100)):
            b = rng.randrange(20, 65) * 16, rng.randrange(20, 65) * 16
            rows.append((b, b))
        base = [b for _, b in rows]
        for batch in (1, 2, 4, 8):
            for a in (hybrid(rows, batch, .85, .95), coarse(rows, batch, 16, 2, .85, .95),
                      coarse(rows, batch, 16, 4, .85, .95)):
                assert len(a) == len(rows) and batches(a, batch) <= batches(base, batch)
                assert all(acceptable(*row, d, .85, .95) for row, d in zip(rows, a))
                assert all(w % 16 == h % 16 == 0 for w, h in a)
                assert sum(k * v for k, v in summary(rows, a, batch)["batch_histogram"].items()) == len(rows)
    print("Smart bucketing CPU self-test passed (480 randomized strategy checks + fixed cases).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--folder", type=Path)
    src.add_argument("--log", type=Path)
    src.add_argument("--self-test", action="store_true")
    p.add_argument("--target", nargs=2, type=int, default=(992, 992))
    p.add_argument("--step", type=int, default=16)
    p.add_argument("--batch", type=int, default=4, help="Original run batch size for log verification")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--allow-upscale", action="store_true")
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--expected-items", type=int)
    p.add_argument("--expected-steps", type=int)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if min(a.target) < 2 * a.step or min(a.step, a.batch, a.repeats) < 1:
        p.error("Invalid target, alignment, batch or repeats")
    rows = (read_log(a.log, a.expected_items, a.expected_steps, a.batch, a.repeats) if a.log else
            read_folder(a.folder, a.target, a.step, not a.allow_upscale, a.exclude, a.repeats))
    if not rows or any(min(b) <= 0 or any(x % a.step for x in b) for _, b in rows):
        p.error("No valid aligned still-image rows")
    steps = batches([b for _, b in rows], a.batch)
    if ((a.expected_items is not None and len(rows) != a.expected_items)
            or (a.expected_steps is not None and steps != a.expected_steps)):
        p.error(f"Baseline mismatch: {len(rows)} items / {steps} steps; check dataset, exclusions and settings")
    report = dict(version=1, source_kind="bucket-log-proxy" if a.log else "image-headers",
                  baseline_settings=dict(target=a.target, step=a.step, no_upscale=not a.allow_upscale,
                                         batch=a.batch, repeats=a.repeats, excludes=a.exclude),
                  comparisons={str(b): compare(rows, b, a.step) for b in sorted({2, 4, 8, a.batch})})
    data = json.dumps(report, indent=2)
    if a.output:
        # Refuse to overwrite previous evidence.
        with a.output.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
