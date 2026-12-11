"""Large-dataset learning-rate advice belongs only to the original AdamW8bit recipe."""
from types import SimpleNamespace

import pytest

from fizgig.families import form


@pytest.mark.parametrize("optimizer", [
    "adamw", "pagedadamw8bit", "muon", "muon_me", "polora", "polaris_me",
    "lora_tsd", "vesper_me", "puresoap", "ademamix8bit", "lion8bit",
    "adafactor", "prodigy", "automagic3", "automagic4", "", "future_optimizer",
])
def test_other_optimizers_do_not_inherit_adamw8bit_hint(monkeypatch, optimizer):
    monkeypatch.setattr(form, "_picture_count", lambda _: 285)
    desc = SimpleNamespace(lr_hint=(2e-4, 125))
    values = {"OPTIMIZER_TYPE": optimizer, "LEARNING_RATE": "0.00025"}
    assert form._lr_hint(desc, values, "standard", "dataset") is None


@pytest.mark.parametrize("optimizer", ["adamw8bit", " AdamW8bit "])
def test_original_recipe_retains_hint(monkeypatch, optimizer):
    monkeypatch.setattr(form, "_picture_count", lambda _: 285)
    desc = SimpleNamespace(lr_hint=(2e-4, 125))
    values = {"OPTIMIZER_TYPE": optimizer, "LEARNING_RATE": "0.00025"}
    key, note = form._lr_hint(desc, values, "standard", "dataset")
    assert key == "LEARNING_RATE"
    assert "285 images" in note and "AdamW8bit" in note and "1e-4" in note


@pytest.mark.parametrize("count, rate, kind, enabled", [
    (125, "0.00025", "standard", True),
    (285, "0.0001", "standard", True),
    (285, "0.00025", "finetune", True),
    (285, "0.00025", "standard", False),
])
def test_original_hint_keeps_existing_thresholds(monkeypatch, count, rate, kind, enabled):
    monkeypatch.setattr(form, "_picture_count", lambda _: count)
    desc = SimpleNamespace(lr_hint=(2e-4, 125) if enabled else None)
    values = {"OPTIMIZER_TYPE": "adamw8bit", "LEARNING_RATE": rate}
    assert form._lr_hint(desc, values, kind, "dataset") is None
