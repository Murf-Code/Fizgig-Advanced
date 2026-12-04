"""Windows WDDM shared GPU memory, independent of the training/CUDA context.

The performance counter is system-wide across GPU adapters, not per-process
and not necessarily on the selected CUDA adapter. Pinned staging, display
allocations and other programs can contribute; this is not proof of paging.
Missing counters (including localized names) return None, never a fake zero.
"""
import csv
import math
import os
import subprocess


COUNTER = r"\GPU Adapter Memory(*)\Shared Usage"


def parse_shared_bytes(output):
    """Read the latest complete typeperf sample, avoiding aggregate double count."""
    try:
        rows = list(csv.reader(output.splitlines()))
    except (csv.Error, TypeError, AttributeError):
        return None
    for i, header in enumerate(rows):
        cols = [(j, name.lower()) for j, name in enumerate(header)
                if name.lower().endswith(r"\shared usage") and "gpu adapter memory(" in name.lower()]
        if not cols:
            continue
        totals = [(j, n) for j, n in cols if "gpu adapter memory(_total)" in n]
        if len(totals) > 1:
            return None
        cols = totals or cols
        if len({name for _, name in cols}) != len(cols):
            return None
        for row in reversed(rows[i+1:]):
            if len(row) != len(header):
                continue
            try:
                vals = [float(row[j]) for j, _ in cols]
                if all(math.isfinite(v) and v >= 0 for v in vals):
                    return int(sum(vals))
            except (ValueError, IndexError, OverflowError):
                continue
    return None


def read_windows_shared_bytes():
    if os.name != "nt":
        return None
    try:
        result = subprocess.run(["typeperf", COUNTER, "-sc", "1"],
                                capture_output=True, text=True, errors="replace",
                                timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return parse_shared_bytes(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
