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
    # Combine alternate crop observations per source for peer references,
    # but retain each crop's own comparison and verified tags.
    pool = defaultdict(list)
    for (mp, band, view, key), values in cells.items():
        pool[mp, band, view.split(":", 1)[0], key].extend(values)
    peers = defaultdict(dict)
    for (mp, band, view, key), values in pool.items():
        peers[mp, band, view][key] = sum(values) / len(values)
    pairs = defaultdict(list)
    for (mp, band, view, key), crop in means.items():
        if view.split(":", 1)[0] != "crop" or (mp, band, "whole", key) not in means:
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
        pairs[key, mp, view].append(dict(band=band, whole=whole, crop=crop,
                                         relative_ratio=ratio))
    images, groups = [], defaultdict(lambda: defaultdict(list))
    for (key, mp, view), bands in sorted(pairs.items()):
        ratio = median(b["relative_ratio"] for b in bands)
        identity = (key, mp) if view == "crop" else (key, mp, view)
        images.append(dict(source=key, mp=mp, bands=bands, relative_ratio=ratio,
                           **({"view": view} if view != "crop" else {})))
        for tag in tags.get(identity, ()):
            groups[tag, mp][key].append((identity, ratio))
    output, weights = [], {}
    for (tag, mp), variants in sorted(groups.items()):
        sources = {key: median(v for _, v in values) for key, values in variants.items()}
        ratio = median(sources.values())
        consistent = sum(v >= 1.15 for v in sources.values())
        eligible = (len(sources) >= MIN_SOURCES and ratio >= 1.25
                    and consistent / len(sources) >= .75)
        output.append(dict(tag=tag, mp=mp, sources=sources, relative_ratio=ratio,
                           eligible=eligible))
        if eligible:
            for key, value in sources.items():
                if value >= 1.15:
                    for identity, variant_ratio in variants[key]:
                        if variant_ratio >= 1.15:
                            weights[identity] = BOOST
    return images, output, weights


def difficulty_scores(rows, stage):
    """One vote per source; compare unweighted losses only in matching stage/MP/view/timestep cells."""
    cells = defaultdict(list)
    for epoch, s, key, view, mp, band, loss in rows:
        if s == stage and math.isfinite(loss) and loss >= 0:
            cells[mp, view.split(":", 1)[0], band, key].append(loss)
    peers = defaultdict(dict)
    for (mp, view, band, key), values in cells.items():
        peers[mp, view, band][key] = sum(values) / len(values)
    ratios = defaultdict(list)
    for values in peers.values():
        if len(values) < MIN_PEERS + 1:
            continue
        reference = median(values.values())
        if reference <= 1e-12:
            continue
        for key, value in values.items():
            ratios[key].append(value / reference)
    return {key: median(values) for key, values in ratios.items()}


def difficulty_summary(rows, stage, epoch, cohort=None):
    """Fix top/bottom quartiles once; never silently reselect difficult images."""
    scores = difficulty_scores(rows, stage)
    if cohort is None and len(scores) >= 8 and len({r[0] for r in rows if r[1] == stage}) >= 2:
        keys = sorted(scores, key=lambda k: (scores[k], k))
        n = max(1, len(keys) // 4)
        cohort = dict(epoch=epoch, difficult=keys[-n:], easy=keys[:n])
    def measure(keys):
        values = [scores[k] for k in keys if k in scores]
        # Missing members are not treated as recovered; avoid drawing poorly covered cohorts.
        return dict(value=round(sum(values) / len(values), 6)
                    if values and len(values) * 2 >= len(keys) else None,
                    observed=len(values), total=len(keys))
    return cohort, dict(difficult=measure(cohort["difficult"] if cohort else []),
                        easy=measure(cohort["easy"] if cohort else []),
                        average=measure(list(scores)), sources=len(scores),
                        baseline_epoch=cohort["epoch"] if cohort else None)


def audit_tags(records):
    """Use only vision-confirmed tags and actual dataset frequency."""
    tags = {}
    for row in records:
        if row.get("fallback") or not row.get("source_count"):
            continue
        key = row.get("source_key") or Path(row["source"]).stem
        mp = float(row["mp"])
        limit = max(2, int(.15 * row["source_count"]))
        if "exposures" in row:
            for entry in row["exposures"]:
                tags[key, mp, "crop:" + entry["key"]] = {
                    tag for tag in entry.get("visible", {})
                    if 2 <= entry.get("tag_counts", {}).get(tag, 0) <= limit}
            continue
        chosen = {tag for tag in row.get("visible", {})
                  if 2 <= row.get("tag_counts", {}).get(tag, 0) <= limit}
        if (key, mp) in tags:
            raise ValueError("Ambiguous crop audit source: " + key)
        tags[key, mp] = chosen
        for variant in row.get("variants", []):
            # Keep the weighting policy unchanged (2–15%); crop coverage
            # itself may include rarer or more frequent tags up to 25%.
            tags[key, mp, "crop:" + variant["key"]] = {
                tag for tag in variant.get("visible", {})
                if 2 <= variant.get("tag_counts", {}).get(tag, 0) <= limit}
    return tags


class ConceptWatch:
    def __init__(self, output_dir, audit_path, *, resume=False, start_epoch=0):
        self.path = Path(output_dir) / "concept-loss-prototype.json"
        self.tags = audit_tags(json.loads(Path(audit_path).read_text(encoding="utf-8")))
        self.rows, self.pending, self.weights = [], [], {}
        self.stage = None
        self.completed = start_epoch
        self.difficulty_cohort = None
        if resume and self.path.is_file():
            prior = json.loads(self.path.read_text(encoding="utf-8"))
            # Never reuse measurements beyond the restored checkpoint.
            self.rows = [r for r in prior.get("rows", []) if r[0] <= start_epoch]
            cohort = prior.get("difficulty_cohort")
            if isinstance(cohort, dict) and cohort.get("epoch", start_epoch + 1) <= start_epoch:
                self.difficulty_cohort = cohort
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
        if view.split(":", 1)[0] != "crop" or abs(base - 1.) > 1e-8:
            return base
        identity = (key, mp) if view == "crop" else (key, mp, view)
        return base * self.weights.get(identity, 1.)

    def boundary(self, epoch, *, complete=True):
        if complete:
            self.rows.extend(self.pending)
        self.pending = []
        self.rows = [r for r in self.rows if r[0] > epoch - WINDOW]
        images, groups, self.weights = summarize(self.rows, self.tags, self.stage)
        difficulty = None
        if complete:
            self.difficulty_cohort, difficulty = difficulty_summary(self.rows, self.stage, epoch, self.difficulty_cohort)
        report = dict(version=1, epoch=epoch, stage=self.stage,
                      difficulty_cohort=self.difficulty_cohort, difficulty=difficulty,
                      method="observational; same stage/MP/timestep band; peer normalized",
                      images=images, groups=groups, rows=self.rows,
                      next_crop_weights=[dict(source=identity[0], mp=identity[1], multiplier=v,
                                              **({"view": identity[2]} if len(identity) > 2 else {}))
                                         for identity, v in sorted(self.weights.items())])
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.path)
        return report
