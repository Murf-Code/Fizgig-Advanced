"""Fixed preview seeds preserve legacy prompt routes and deterministic filenames."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from fizgig.families import form, launch
from fizgig.families.description import SamplingSettings
from fizgig.families.registry import get
from fizgig.families.sample_prompts import parse_seed_list, prompt_entries, round_seeds, split_line


@pytest.mark.parametrize(("line", "expected"), [
    ("A mid-century--modern chair --seed 77", ("A mid-century--modern chair", 77)),
    ("a forest --seed=0  ", ("a forest", 0)),
    ("a --seed 77, or a forest", ("a --seed 77, or a forest", None)),
    ("a --seed -1", ("a --seed -1", None)),
    ("a --seed 9223372036854775808", ("a --seed 9223372036854775808", None)),
    ("a --d 77", ("a --d 77", None)),
    ("--seed 77", ("--seed 77", None)),
])
def test_seed_is_only_its_valid_trailing_option(line, expected):
    assert split_line(line) == expected


def test_exact_round_defaults_and_cli_validation():
    assert prompt_entries("a --w 512 --seed 9\n # note\nb", legacy_flags=True) == [("a", 9), ("b", None)]
    assert prompt_entries("a --w 512 --seed 9") == [("a --w 512", 9)]  # live legacy text unchanged
    requested = parse_seed_list("77,,0,77", 4)
    assert round_seeds(1000, requested, 4) == [77, 1001, 0, 77]
    assert round_seeds(2200, requested, 4) == [77, 2201, 0, 77]
    assert round_seeds(1000, None, 4) == 1000
    assert round_seeds(1000, [None] * 4, 4) == 1000
    for bad in ("77", "77,bad", "77,-1"):
        with pytest.raises(ValueError, match="one seed"):
            parse_seed_list(bad, 2)


def sample_launch(tmp_path, text):
    d = get("anima")
    s = form.inputs(d, {**form.DEFAULTS, "LORA_NAME": "mine", "SAMPLE_ENABLED": True,
                        "SAMPLE_PROMPT": text, "SAMPLE_SEED": "0"},
                    models={}, python="python", repo_dir=".", image_folder=str(tmp_path),
                    cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "sample"))
    s.update(DATASET_CONFIG=str(tmp_path / "data.toml"), LORA_OUTPUT_DIR=str(tmp_path))
    p = launch.LaunchPlan()
    cmd = launch.train_command(d, s, p)
    return cmd, next(body for path, body in p.files if path.endswith("_prompts.txt"))


def test_real_sample_launch_separates_seed_from_encoder_text(tmp_path):
    cmd, body = sample_launch(tmp_path, "trigger, a portrait --w 512 --seed 77\na forest\n# note\na portrait --seed 77")
    assert body == "trigger, a portrait\na forest\na portrait\n"
    assert cmd[cmd.index("--sample_prompt_seeds") + 1] == "77,,77"
    assert cmd[cmd.index("--sample_seed") + 1] == "0"
    cmd, body = sample_launch(tmp_path, "a portrait --w 512\na motion--blur portrait")
    assert body == "a portrait\na motion--blur portrait\n"
    assert "--sample_prompt_seeds" not in cmd


def test_live_sample_endpoint_persists_form_then_trainer_strips_seed(tmp_path, monkeypatch):
    from fizgig.web import server
    from fizgig.families.train import _read_sample_override
    active = dict(server._run, family="anima", output_dir=str(tmp_path),
                  proc=NS(poll=lambda: None), values={})
    monkeypatch.setattr(server, "_run", active)
    h = object.__new__(server.Handler)
    h._host_ok = lambda: True
    h._api_ok = lambda *a, **kw: True
    h.headers = {"X-Fizgig-Token": server.TOKEN}
    h.json = lambda data, code=200, **kw: (data, code)
    h.path = "/api/run/sample_override"
    raw = "trigger woman --seed 77\n# ignored\nwoman --seed 77\nwoman, standing --w 512"
    h._body = lambda: {"on": True, "prompts": raw, "seed": "0", "form": {"SAMPLE_PROMPT": raw}}
    assert h._post() == ({"ok": True, "on": True}, 200)
    assert active["values"]["SAMPLE_PROMPT"] == raw
    live = _read_sample_override(str(tmp_path))
    assert live["prompts"] == ["trigger woman", "woman", "woman, standing --w 512"]
    assert live["prompt_seeds"] == [77, 77, None] and live["seed"] == 0
    raw = "same prompt --seed 33"
    assert h._post()[1] == 200
    assert _read_sample_override(str(tmp_path))["prompt_seeds"] == [33]


@pytest.mark.parametrize("pathway", ["local", "helper", "helper-checkpoint"])
@pytest.mark.parametrize("fixed", [False, True])
def test_seeds_match_actual_generation_and_filenames(tmp_path, monkeypatch, pathway, fixed):
    import torch
    from fizgig.families.train import _render_previews
    from fizgig.families.preview_worker import Worker

    got = []
    def generate(_dit, cond, _w, _h, *, seed, **kw):
        got.append((cond, seed))
        return seed

    def save_preview(seed, path):
        assert str(seed) == Path(path).stem.split("_")[-1]
        return [path]

    monkeypatch.setattr(torch.compiler, "set_stance", lambda _: nullcontext())
    driver = NS(generate=generate, park_for=lambda *args: None, decode=lambda _v, x, *_: x,
                save_preview=save_preview)
    dit = torch.nn.Linear(1, 1)
    net = NS(set_enabled=lambda *a: None, load_trainable=lambda _: 1,
             has=lambda _: False, add_file=lambda *a: None, move_adapter=lambda *a: None)
    conds = ["trigger woman", "woman", "motion blur"]
    seed = [77, 77, 102] if fixed else 100
    if pathway == "local":
        files = _render_previews(driver, dit, net, None, conds, str(tmp_path), 1,
                                 output_name="mine", steps=2, cfg=1.0, neg=None, width=64, height=64, seed=seed)
    else:
        w = object.__new__(Worker)
        w.driver, w.dit, w.net, w.vae = driver, dit, net, None
        w.ck = {"name": "sample"} if pathway == "helper-checkpoint" else None
        w.desc = NS(preview_speed=lambda: None, preview_checkpoint_sampling=SamplingSettings("fixture", 2, 1.0))
        w.lowmem, w.swapped, w.speed, w.look, w.precision = False, False, None, None, "int8"
        w._conds = lambda job: (conds, None)
        job = dict(lora="adapter", epoch=1, output_name="mine", steps=2, cfg=1.0,
                   width=64, height=64, seed=100, out=str(tmp_path))
        if fixed:
            job["prompt_seeds"] = seed
        files = w.run(job)["files"]
    assert got == list(zip(conds, [77, 77, 102] if fixed else [100, 101, 102]))
    assert len(files) == 3 and dit.training
