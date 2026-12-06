"""Fine-tune schedule text derived from the shared web memory preview."""
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _num(values, key, default):
    try:
        return max(1, int(float(str(values.get(key) or default).strip())))
    except ValueError:
        return None


def _options(desc, values):
    """The family's own fine-tune settings (H3's Blocks range), as the desktop hands them to the planner."""
    from fizgig.families.form import _option_values
    vals, out = _option_values(desc, values), {}
    for o in desc.options:
        for t in o.resolve(vals.get(o.key, o.default)):
            k, eq, v = t.partition("=")
            if eq and not k.startswith(("--", "aux:")):
                out[k] = v
    return out


def line(desc, values, model_path, env=None, *, result=None):
    """Schedule text from the SAME preview result as the graph. No second planner/cache."""
    rot, every, per = (_num(values, "FAMILY_FT_ROTATIONS", 10), _num(values, "FAMILY_FT_SAVE_EVERY", 1),
                       _num(values, "FAMILY_FT_ROTATE_EVERY", 1))
    if None in (rot, every, per):
        return "Rotations, checkpoint cadence and epochs per part are whole numbers of 1 or more.", False
    fallback = (f"{rot} rotation(s), a checkpoint + preview every {every}. How many parts a rotation has is planned "
                "from the free memory at Start; the log shows the epochs.")
    result = result or {}
    if result.get("pending"):
        return "Working out how a rotation splits on this card…", True
    count = result.get("ft_window_count", 0)
    if not count or result.get("unavailable"):
        return fallback, False
    cyc, total = count * per, rot * count * per
    at = range(cyc * every, total + 1, cyc * every)
    shown = ", ".join(str(e) for e in at[:5]) + (f", ... {at[-1]}" if len(at)>5 else "")
    free = result.get("free_gb")
    prefix = f"On this card ({free:.1f} GiB free): " if isinstance(free, (int, float)) else "Reference: "
    try:
        gb = os.path.getsize(model_path) / 1e9
    except (OSError, TypeError):
        gb = 0
    return (prefix + f"a rotation is {count} window(s) x {per} epoch(s) = {cyc} epochs"
            + (" - frozen blocks stream from system memory" if result.get("ft_streamed") else "")
            + f". {rot} rotation(s) = {total} epochs."
            + (f" Checkpoint + preview at epoch {shown}" if shown else " No periodic checkpoint before the final output")
            + (f" (~{gb:.0f} GB each)" if gb else "") + ". The log confirms the plan at Start."), False


if __name__ == "__main__":        # the subprocess: [family, model path, megapixels, options json, max parts, batch GB]
    from fizgig.families.registry import get
    from fizgig.utils.device import plannable_free_vram
    fam, path, mp, opts, cap = sys.argv[1:6]
    free = plannable_free_vram()
    extra = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0      # Batch size: the pictures past the first
    plan = get(fam).load_driver().ft_card_plan(path, free - extra, mp=float(mp) if mp else None,
                                               options=json.loads(opts), max_parts=int(cap or 0))
    # a depth split (prefix, lo, hi) stays apart from a list of whole parts: JSON would make both lists
    wins = [{"split": list(w)} if isinstance(w, tuple) else w for w in plan[0]] if plan and plan[0] else None
    print(json.dumps([wins, plan[1], free] if wins else None))
