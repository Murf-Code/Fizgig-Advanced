"""The same cases are exercised by the Workbench Node tests."""
import json
from pathlib import Path
from fizgig.dataset.annotation_format import parse_annotation
from fizgig.dataset.tag_variants import TagSettings, make_variant


def test_shared_formats():
    for raw, override, delimiter, kind, tags in json.loads(Path(__file__).with_name("annotation_format_cases.json").read_text(encoding="utf-8")):
        item = parse_annotation(raw, override, delimiter)
        assert item.kind == kind, raw
        assert list(item.tags) == tags, raw
        assert item.original == raw
        if kind == "hybrid":
            assert item.with_tags(["new"]) == "new" + item.suffix


def test_hybrid_training_only_modifies_tags():
    raw = "trigger, wolf, blue eyes, forest\r\n\r\nA wolf has blue eyes."
    settings = TagSettings(shuffle=True, keep_first=1, tag_dropout=1.0)
    assert make_variant(raw, settings, 0) == "trigger\r\n\r\nA wolf has blue eyes."
