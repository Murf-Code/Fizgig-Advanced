import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fizgig.krea2.concept_loss import ConceptWatch, audit_tags, summarize


def example():
    rows = []
    for epoch in (1, 2):
        for key in ("a", "b", "c", "d", "e", "f", "g", "h"):
            rows.append([epoch, 0, key, "whole", .5, 1, 2.])
            rows.append([epoch, 0, key, "crop", .5, 1, 2. if key in ("a", "b") else 1.])
    return rows


def test_groups_and_view_normalization():
    rows = example()
    tags = {("a", .5): {"necklace"}, ("b", .5): {"necklace"}, ("c", .5): {"single"}}
    images, groups, weights = summarize(rows, tags, 0)
    assert len(images) == 8
    assert weights == {("a", .5): 1.1, ("b", .5): 1.1}
    assert groups[0]["tag"] == "necklace" and groups[0]["relative_ratio"] == 2
    assert not groups[1]["eligible"]
    assert summarize(rows, tags, 1) == ([], [], {})
    # Different timestep or MP never forms a pair.
    for row in rows:
        if row[3] == "crop":
            row[5] = 2
    assert summarize(rows, tags, 0) == ([], [], {})


def test_audit_and_resume(tmp_path):
    audit = tmp_path / "audit.json"
    records = [dict(source=key + ".png", mp=.5, source_count=20,
                    visible={"necklace": .9, "common": .99, "unique": .95},
                    tag_counts={"necklace": 2, "common": 15, "unique": 1})
               for key in ("a", "b")]
    audit.write_text(json.dumps(records))
    assert audit_tags(records) == {("a", .5): {"necklace"}, ("b", .5): {"necklace"}}
    watch = ConceptWatch(tmp_path, audit)
    watch.begin(0, 1)
    assert watch.multiplier("a", "crop", .5, 1.) == 1.
    for epoch, stage, key, view, mp, band, loss in example():
        if epoch == 1:
            watch.observe(epoch, key, view, mp, .4, loss)
    report = watch.boundary(1)
    assert len(report["next_crop_weights"]) == 2
    watch.begin(0, 2)
    assert watch.multiplier("a", "crop", .5, 1.) == 1.1
    assert watch.multiplier("a", "whole", .5, 1.) == 1.
    assert watch.multiplier("a", "crop", .5, .5) == .5
    assert watch.multiplier("a", "crop", .5, 0.) == 0.
    assert watch.multiplier("a", "crop", .5, 1.1) == 1.1
    watch.observe(2, "a", "crop", .5, .4, 99.)
    watch.boundary(2, complete=False)
    assert all(r[0] == 1 for r in watch.rows)
    restored = ConceptWatch(tmp_path, audit, resume=True, start_epoch=1)
    restored.begin(0, 2)
    assert restored.multiplier("a", "crop", .5, 1.) == 1.1
    restored.begin(1, 2)
    assert restored.multiplier("a", "crop", .5, 1.) == 1.


def test_difficulty_fixed_cohorts_and_stage_normalization():
    from fizgig.krea2.concept_loss import difficulty_summary
    rows = []
    for e in (1, 2):
        for i in range(8):
            rows.append([e, 0, str(i), "whole", 1., 0, float(i + 1)])
    cohort, first = difficulty_summary(rows, 0, 2)
    assert cohort["difficult"] == ["6", "7"] and cohort["easy"] == ["0", "1"]
    assert first["difficult"]["value"] > first["easy"]["value"]
    changed = [[3, 1, str(i), "crop", .5, 1, float(8-i)*100] for i in range(8)]
    same, second = difficulty_summary(rows + changed, 1, 3, cohort)
    assert same == cohort
    assert second["difficult"]["value"] < second["easy"]["value"]
    _, missing = difficulty_summary(changed[:5], 1, 4, cohort)
    assert missing["difficult"]["value"] is None
    _, unmatched = difficulty_summary([[3, 1, str(i), "crop", .5, i, 2.] for i in range(4)], 1, 3, cohort)
    assert unmatched["average"]["value"] is None


def test_variant_tag_attribution_does_not_double_count_sources():
    rows = example()
    # Additional crop from a single source cannot constitute a second
    # matching source, and its tags cannot leak into the primary view.
    rows.extend([[1, 0, "a", "crop:variant", .5, 1, 3.],
                 [2, 0, "a", "crop:variant", .5, 1, 3.]])
    tags = {("a", .5): {"book"}, ("a", .5, "crop:variant"): {"book", "stripe"}}
    images, groups, weights = summarize(rows, tags, 0)
    assert len(images) == 9
    assert all(len(g["sources"]) == 1 and not g["eligible"] for g in groups)
    assert not weights
    tags[("b", .5)] = {"stripe"}
    _, groups, weights = summarize(rows, tags, 0)
    assert weights.get(("a", .5, "crop:variant")) == 1.1
    assert weights.get(("b", .5)) == 1.1
    assert ("a", .5) not in weights
