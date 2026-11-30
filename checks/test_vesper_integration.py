import json
import pytest
from fizgig.training import vesper
from fizgig.web import optimizer_match as match

def test_four_matched_recipes(tmp_path):
    rows = match.vesper_settings(tmp_path/"run", "fixed prompt")
    assert [r["__optimizer_match"] for r in rows] == list(vesper.CASES)
    assert [match.expected_updates(r["__optimizer_match"]) for r in rows] == [78]*4
    assert [r["KREA2_SELECTIVE_BLOCK_CHECK"] for r in rows] == [True,False,True,True]
    assert all(r["MAX_TRAIN_EPOCHS"] == "6" and not r["KREA2_SELECTIVE_COMPENSATION"] for r in rows)
    assert [r["MAX_GRAD_NORM"] for r in rows] == ["1.0","0","0","0"]
    assert all(r["OPTIMIZER_ARGS"] == vesper.COMPACT_ARGS for r in rows[1:])
    assert all(r["OPTIMIZER_TYPE"] == "lora_tsd" and float(r["LEARNING_RATE"]) == .005 for r in rows)

def shadow_rows():
    rows = [{"inactive_state_unchanged": True} for _ in range(78)]
    for step in (8,16,24):
        rows[step-1]["selective_probe"] = {"speed_shadow": dict(step=step,pairs=224,
            blocks={i:dict(matched=True,missing=False) for i in range(28)},
            valid_reference_blocks=28, invalid_pairs=0, pair_mismatches=0,
            mask_match=True, fallbacks=1,reference_pair_seconds=2.,candidate_pair_seconds=1.)}
    return rows

def test_gate_requires_complete_match_and_unchanged_state(tmp_path):
    folder = tmp_path/vesper.REFERENCE
    folder.mkdir()
    p = folder/match.AUDIT
    output = tmp_path/vesper.FAST
    with pytest.raises(RuntimeError):
        vesper.require_fast_gate(output)
    rows = shadow_rows()
    assert vesper.shadow_gate(rows)["passed"]
    assert vesper.shadow_gate(rows)["pair_speedup"] == 2
    def save():
        p.write_text(json.dumps(dict(case=vesper.REFERENCE,status="measured",steps=rows)))
    save()
    vesper.require_fast_gate(output)
    rows[7]["selective_probe"]["speed_shadow"]["mask_match"] = False
    save()
    with pytest.raises(RuntimeError):
        vesper.require_fast_gate(output)
    rows[7]["selective_probe"]["speed_shadow"]["mask_match"] = True
    rows[8]["inactive_state_unchanged"] = False
    save()
    with pytest.raises(RuntimeError):
        vesper.require_fast_gate(output)

def test_missing_compact_fails_closed(monkeypatch,tmp_path):
    monkeypatch.setattr(vesper,"__file__",str(tmp_path/"vesper.py"))
    with pytest.raises(ValueError, match="exact compact"):
        vesper.verify_sources()
