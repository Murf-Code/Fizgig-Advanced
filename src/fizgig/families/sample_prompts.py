"""Trailing fixed seeds for ordinary training preview prompts (#420)."""

import re

_MAX_SEED = "9223372036854775807"
_TRAILER = re.compile(r"[ \t]+--seed(?:[ \t]+|=)([0-9]+)$")


def _parse_seed(digits):
    digits = digits.lstrip("0") or "0"
    if len(digits) > len(_MAX_SEED) or (len(digits) == len(_MAX_SEED) and digits > _MAX_SEED):
        return None
    return int(digits)


def split_line(line):
    """Strip only a valid trailing --seed N/--seed=N, leaving other dashes as text."""
    line = str(line).strip()
    match = _TRAILER.search(line)
    if match and (seed := _parse_seed(match[1])) is not None:
        return line[:match.start()].rstrip(), seed
    return line, None


def prompt_entries(raw, *, legacy_flags=False):
    """Canonical nonblank, noncomment preview records, in render order.

    The launcher historically drops old inline options while a live override
    passes its prompt text verbatim. Interpret the seed before that cleanup.
    """
    lines = raw.splitlines() if isinstance(raw, str) else (raw or ())
    entries = []
    for line in lines:
        if line is None or not str(line).strip() or str(line).lstrip().startswith("#"):
            continue
        text, seed = split_line(line)
        if legacy_flags:
            text = text.split(" --", 1)[0].strip()
        if text:
            entries.append((text, seed))
    return entries


def parse_seed_list(raw, count):
    """CLI/launch transport: an empty entry keeps the usual seed plus index."""
    if raw is None:
        return None
    parts = raw.split(",")
    if len(parts) != count or any(part and (not re.fullmatch(r"[0-9]+", part)
                                            or _parse_seed(part) is None) for part in parts):
        raise ValueError("--sample_prompt_seeds needs one seed (or empty entry) per preview prompt")
    return [_parse_seed(part) if part else None for part in parts]


def round_seeds(base, seeds, count):
    """Keep scalar behavior when no prompt is pinned; otherwise resolve the full round."""
    if seeds is None or not any(seed is not None for seed in seeds):
        return base
    if len(seeds) != count:
        raise ValueError("Preview seeds do not match the prompt count")
    return [base + i if seed is None else seed for i, seed in enumerate(seeds)]


def seed_at(seed, index):
    return int(seed[index]) if isinstance(seed, (list, tuple)) else int(seed) + index
