"""Planner refusals remain actionable without exposing internal errors."""
from types import SimpleNamespace

from fizgig.families import quant
from fizgig.training.optimizer_metadata import OptimizerConfigError
from fizgig.web import batch_plan


def test_incompatible_base_preview_keeps_optimizer_inventory(monkeypatch):
    desc = SimpleNamespace(key="fixture", own_plan=False, train_memory={"int8": (((1.0, 10.0),), 0)},
                           precisions=("int8",), auto_precisions=("int8",))
    driver = SimpleNamespace(precision_problem=lambda *_: "internal /private/model.safetensors")
    inventory = {"optimizer_components": [["State", 0.5]]}
    monkeypatch.setattr(batch_plan, "optimizer_preview", lambda *_: inventory)
    result = batch_plan.preview_plan_result(
        desc, driver, {"network_type": "lora"}, ("auto", 0, 1.0, 1),
        lambda n: quant.plan(desc, driver, "auto", 0, free_gb=10, megapixels=1.0,
                             pictures=n, dit_path="/private/model.safetensors"),
        free=10, card_gb=12,
    )
    assert result["unavailable"]
    assert "No compatible base precision for Auto" in result["reason"]
    assert "select a compatible training model" in result["reason"]
    assert "/private/" not in result["reason"]
    assert result["optimizer_components"] == inventory["optimizer_components"]


def test_preview_does_not_expose_unexpected_value_errors():
    desc = SimpleNamespace(key="fixture", own_plan=False, train_memory=True)

    def invalid(_):
        raise ValueError("No compatible base precision for Auto: /private/unexpected")

    result = batch_plan.preview_plan_result(
        desc, None, {"network_type": "lokr"}, ("auto", 0, 1.0, 1), invalid,
        free=10, card_gb=12,
    )
    assert result["unavailable"]
    assert "Check the Fizgig server console" in result["reason"]
    assert "/private/" not in result["reason"]


def test_fine_tune_config_error_becomes_preview_message(monkeypatch):
    from fizgig.families import launch

    monkeypatch.setattr(batch_plan, "request", lambda *_a, **_kw: ("auto", 0, 1.0, 1))
    monkeypatch.setattr(launch, "batch_auto", lambda *_: False)

    def invalid(*_a, **_kw):
        raise OptimizerConfigError("Choose a supported fine-tune optimizer.")

    monkeypatch.setattr(batch_plan, "run_for", invalid)
    result, pending = batch_plan.preview(SimpleNamespace(key="fixture"), {}, {})
    assert result == {"unavailable": True, "reason": "Choose a supported fine-tune optimizer."}
    assert not pending
