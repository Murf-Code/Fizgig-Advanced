"""The optional updater filter doesn't change defaults, fallback, or existing files."""
import json

import pytest

from fizgig.scripts import fetch_turbo_lora as update


@pytest.fixture
def updater(tmp_path, monkeypatch):
    repo = tmp_path / "fizgig"
    data = repo / "user_data"
    data.mkdir(parents=True)
    monkeypatch.delenv("FIZGIG_USER_DATA", raising=False)
    monkeypatch.delenv(update.MY_MODELS_ONLY_ENV, raising=False)
    asked, lines = [], []
    monkeypatch.setattr(update, "ensure_lora", lambda key, *_a, **_kw: asked.append(key) or key)

    def run(prefs):
        (data / "prefs.json").write_text(json.dumps(prefs), encoding="utf-8")
        asked.clear()
        lines.clear()
        result = update.ensure_all(repo_dir=str(repo), log=lines.append)
        assert list(result) == [e[0] for e in update.LORAS]
        return list(asked), list(lines)

    return repo, run


def test_every_default_asset_has_a_model():
    assert {entry[0] for entry in update.LORAS} == set(update.LORA_MODELS)


@pytest.mark.parametrize("value", [None, "", "0", "no", "false", "off"])
def test_default_fetches_all_assets_without_inspecting_preferences(updater, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, value)
    _, run = updater
    monkeypatch.setattr(update, "_load_prefs", lambda *_: pytest.fail("filter should not inspect Preferences"))
    assert run({}) == ([e[0] for e in update.LORAS], [])


def test_filter_uses_advanced_krea_raw_key_and_ignores_shared_or_optional_assets(updater, monkeypatch):
    monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, "1")
    _, run = updater
    prefs = {
        "krea2_text_encoder": "/weights/captioner.safetensors",
        "krea2_refined_int4": "/weights/packed-only.safetensors",
        "krea2_turbo_dit": "/weights/preview-only.safetensors",
        "qwen21_turbo_dit": "/weights/preview-only.safetensors",
        "qwen21_dit": "  ",
        "minimax_dit": {"invalid": "not a path"},
    }
    asked, lines = run(prefs)
    assert not asked and len(lines) == len(update.LORAS) and all("not downloaded" in line for line in lines)
    asked, lines = run({**prefs, "krea2_raw_dit": "  /offline-drive/raw.safetensors  "})
    assert asked == ["krea2_turbo_lora"] and len(lines) == len(update.LORAS) - 1


@pytest.mark.parametrize("h3_base_key", ["minimax_dit", "minimax_ref_dit"])
def test_h3_variants_and_qwen_base_get_their_defaults(updater, monkeypatch, h3_base_key):
    monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, "yes")
    _, run = updater
    asked, lines = run({h3_base_key: "h3.safetensors", "qwen21_dit": "qwen.safetensors"})
    assert asked == ["minimax_training_adapter", "minimax_ref_training_adapter",
                     "qwen21_turbo_lora", "qwen21_training_adapter"]
    assert len(lines) == 1 and "Krea 2 RAW" in lines[0]


def test_filter_uses_active_profile_and_leaves_skipped_assets_alone(updater, tmp_path, monkeypatch):
    monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, "1")
    repo, _ = updater
    monkeypatch.setattr(update, "REPO_DIR", str(repo))
    profile = tmp_path / "other-gpu"
    profile.mkdir()
    monkeypatch.setenv("FIZGIG_USER_DATA", str(profile))
    (repo / "user_data" / "prefs.json").write_text('{"minimax_dit":"h3.safetensors"}', encoding="utf-8")
    models = repo / "user_data" / "models"
    models.mkdir()
    existing = models / update.LORAS[1][1]
    existing.write_bytes(b"existing asset")
    prefs = profile / "prefs.json"
    original = json.dumps({"krea2_raw_dit": "raw.safetensors", "qwen21_training_adapter": "custom.safetensors"})
    prefs.write_text(original, encoding="utf-8")
    result = update.ensure_all(repo_dir=str(repo), log=lambda _: None)
    assert [key for key, found in result.items() if found] == ["krea2_turbo_lora"]
    assert prefs.read_text(encoding="utf-8") == original
    assert existing.read_bytes() == b"existing asset"


@pytest.mark.parametrize("content", ["{damaged", "[]"])
def test_unreadable_preferences_skip_optional_network_and_preserve_the_file(updater, monkeypatch, content):
    monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, "1")
    repo, _ = updater
    prefs = repo / "user_data" / "prefs.json"
    prefs.write_text(content, encoding="utf-8")
    monkeypatch.setattr(update, "ensure_lora", lambda *_a, **_kw: pytest.fail("unexpected download"))
    lines = []
    assert all(v is None for v in update.ensure_all(repo_dir=str(repo), log=lines.append).values())
    assert "Preferences could not be read" in lines[0]
    assert prefs.read_text(encoding="utf-8") == content


def test_preview_start_fallback_ignores_updater_flag(updater, monkeypatch):
    monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, "1")
    repo, _ = updater
    assert update.ensure_turbo_lora(repo_dir=str(repo)) == "krea2_turbo_lora"


def test_reference_only_h3_keeps_its_shared_decoder(updater, monkeypatch):
    from fizgig.minimax import taeh3

    repo, run = updater
    calls = []
    monkeypatch.setattr(taeh3, "fetch", lambda directory, **_kw: calls.append(directory) or True)
    run({"minimax_ref_dit": "ref.safetensors"})
    assert update.ensure_taeh3(repo_dir=str(repo)) is None  # preserve env-unset behavior
    monkeypatch.setenv(update.MY_MODELS_ONLY_ENV, "1")
    assert update.ensure_taeh3(repo_dir=str(repo))
    assert calls == [str(repo / "user_data" / "models")]
