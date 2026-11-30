"""Pure-binary budget planning and archive validation for the LB2 sweep."""
import math

CAPS = (("075", 3), ("100", 4), ("150", 6), ("200", 8))


def path_bytes(m, n, r):
    if min(m, n, r) < 1 or r > min(m, n):
        raise ValueError("invalid binary path dimensions")
    return (m*r+7)//8 + (n*r+7)//8 + 2*(m+n+r)


def native_bytes(m, n, r):
    if min(m, n, r) < 1 or r > min(m, n):
        raise ValueError("invalid native rank")
    return (m*r+7)//8 + (n*r+7)//8 + 4*r


def equal_rank(m, n, cap, limit):
    """Two independent paths; each is bounded, their sum may be overcomplete."""
    if min(m, n, cap, limit) < 1:
        raise ValueError("positive budget and dimensions required")
    lo, hi = 0, min(m, n, limit)
    while lo < hi:
        mid = (lo+hi+1)//2
        if 2*path_bytes(m, n, mid) <= cap:
            lo = mid
        else:
            hi = mid-1
    return lo


def plans(m, n, limit=2048):
    baseline = native_bytes(m, n, min(512, m, n))
    caps = [("matched512", baseline)] + [(name, m*n*q//32) for name, q in CAPS]
    out = {}
    seen = {}
    for name, cap in caps:
        r = equal_rank(m, n, cap, limit)
        if not r:
            out[name] = {"cap_bytes": cap, "status": "infeasible"}
            continue
        size = 2*path_bytes(m, n, r)
        out[name] = {"cap_bytes": cap, "ranks": [r, r], "payload_bytes": size,
                     "effective_bits": 8*size/(m*n), "dense_mac_ratio": 2*r*(m+n)/(m*n),
                     "decoded_bf16_bytes": 2*(2*r*(m+n+1)+2*(m+n)),
                     "status": "alias" if r in seen else "ready"}
        if r in seen:
            out[name]["alias_of"] = seen[r]
        else:
            seen[r] = name
    return out


def finalists(rows, count=2):
    """Common budget choices, equal projection weight, no duplicate rank signatures."""
    if not rows or count < 1:
        raise ValueError("nonempty projections and positive count required")
    ranked = []
    for name in rows[0]:
        if any(name not in row for row in rows):
            continue
        entries = [row[name] for row in rows]
        if any(e.get("status") != "finished" for e in entries):
            continue
        scores = [float(e["development"]["objective"]) for e in entries]
        if not all(math.isfinite(s) and s >= 0 for s in scores):
            raise ValueError("invalid development score")
        ranked.append((sum(scores)/len(scores), sum(e["payload_bytes"] for e in entries), name))
    ranked.sort()
    return [name for _, _, name in ranked[:count]]
