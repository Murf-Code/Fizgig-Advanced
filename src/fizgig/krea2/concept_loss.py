"""Experimental observational full/crop comparison. No extra GPU passes.
Compare within stage, nominal MP and timestep band; never infer causal tag loss.
Only completed epochs contribute, and each source gets one vote per tag.
"""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median


WINDOW = 4
MIN_SOURCES = 2
MIN_PEERS = 3
BOOST = 1.10


def summarize(rows, tags, stage):
    """Rows: [epoch, stage, source, view, mp, band, raw_loss].
    tags maps (source, mp) to verified rare tags. Report only matched bands.
    """
    cells = defaultdict(list)
    for e, s, key, view, mp, band, loss in rows:
        if s == stage:
            cells[mp, band, view, key].append(loss)
    means = {k: sum(v) / len(v) for k, v in cells.items()}
    peers = defaultdict(dict)
    for (mp, band, view, key), value in means.items():
        peers[mp, band, view][key] = value
    pairs = defaultdict(list)
    for (mp, band, view, key), crop in means.items():
        if view != "crop" or (mp, band, "whole", key) not in means:
            continue
        whole = means[mp, band, "whole", key]
        c = [v for k, v in peers[mp, band, "crop"].items() if k != key]
        w = [v for k, v in peers[mp, band, "whole"].items() if k != key]
        if min(len(c), len(w)) < MIN_PEERS:
            continue
        cb, wb = median(c), median(w)
        if min(cb, wb, whole) <= 1e-12:
            continue
        ratio = (crop / cb) / (whole / wb)
        pairs[key, mp].append(dict(band=band, whole=whole, crop=crop,
                                   relative_ratio=ratio))
    images, groups = [], defaultdict(dict)
    for (key, mp), bands in sorted(pairs.items()):
        ratio = median(b["relative_ratio"] for b in bands)
        images.append(dict(source=key, mp=mp, bands=bands, relative_ratio=ratio))
        for tag in tags.get((key, mp), ()):
            groups[tag, mp][key] = ratio
    output, weights = [], {}
    for (tag, mp), sources in sorted(groups.items()):
        ratio = median(sources.values())
        consistent = sum(v >= 1.15 for v in sources.values())
        eligible = (len(sources) >= MIN_SOURCES and ratio >= 1.25
                    and consistent / len(sources) >= .75)
        output.append(dict(tag=tag, mp=mp, sources=sources, relative_ratio=ratio,
                           eligible=eligible))
        if eligible:
            for key, value in sources.items():
                if value >= 1.15:
                    weights[key, mp] = BOOST
    return images, output, weights


def audit_tags(records):
    """Use only vision-confirmed tags and actual dataset frequency."""
    tags = {}
    for row in records:
        if row.get("fallback") or not row.get("source_count"):
            continue
        key = Path(row["source"]).stem
        mp = float(row["mp"])
        limit = max(2, int(.15 * row["source_count"]))
        chosen = {tag for tag in row.get("visible", {})
                  if 2 <= row.get("tag_counts", {}).get(tag, 0) <= limit}
        if (key, mp) in tags:
            raise ValueError("Ambiguous crop audit source: " + key)
        tags[key, mp] = chosen
    return tags


class ConceptWatch:
    def __init__(self, output_dir, audit_path, *, resume=False, start_epoch=0):
        self.path = Path(output_dir) / "concept-loss-prototype.json"
        self.tags = audit_tags(json.loads(Path(audit_path).read_text(encoding="utf-8")))
        self.rows, self.pending, self.weights = [], [], {}
        self.stage = None
        self.completed = start_epoch
        if resume and self.path.is_file():
            prior = json.loads(self.path.read_text(encoding="utf-8"))
            # Never reuse measurements beyond the restored checkpoint.
            self.rows = [r for r in prior.get("rows", []) if r[0] <= start_epoch]
        elif self.path.exists():
            self.path.unlink()

    def begin(self, stage, epoch):
        self.stage = stage
        self.pending = []
        self.rows = [r for r in self.rows if r[0] >= epoch - WINDOW]
        _, _, self.weights = summarize(self.rows, self.tags, stage)

    def observe(self, epoch, key, view, mp, timestep, loss):
        if key.startswith("reg:") or not math.isfinite(loss) or loss < 0:
            return
        if not math.isfinite(timestep) or not 0 <= timestep <= 1:
            return
        band = min(3, int(timestep * 4))
        self.pending.append([epoch, self.stage, key, view, mp, band, loss])

    def multiplier(self, key, view, mp, base):
        # Do not override existing throttling, warm-up, exclusion or boosts.
        if view != "crop" or abs(base - 1.) > 1e-8:
            return base
        return base * self.weights.get((key, mp), 1.)

    def boundary(self, epoch, *, complete=True):
        if complete:
            self.rows.extend(self.pending)
        self.pending = []
        self.rows = [r for r in self.rows if r[0] > epoch - WINDOW]
        images, groups, self.weights = summarize(self.rows, self.tags, self.stage)
        report = dict(version=1, epoch=epoch, stage=self.stage,
                      method="observational; same stage/MP/timestep band; peer normalized",
                      images=images, groups=groups, rows=self.rows,
                      next_crop_weights=[dict(source=k, mp=mp, multiplier=v)
                                         for (k, mp), v in sorted(self.weights.items())])
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.path)
        return report
