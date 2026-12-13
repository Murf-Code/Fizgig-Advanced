import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch
from PIL import Image

from fizgig.families import quant
from fizgig.families.krea2 import KREA2
from fizgig.web import patch_queue, queue, server
from test_krea2_global_replay import _tiny_dit


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "_q", dict(queue._q, items=[], timer=None, held=False))
    monkeypatch.setattr(queue, "QUEUE_FILE", str(tmp_path / "queue.json"))
    monkeypatch.setattr(server, "_run", dict(server._run, state="idle", proc=None))
    img = tmp_path / "portrait.png"
    Image.new("RGB", (768, 1366)).save(img)
    Image.new("L", (768, 1366), 255).save(tmp_path / "portrait-masklabel.png")
    monkeypatch.setattr(server, "pref_path", lambda prefs, key: str(img))
    monkeypatch.setattr(server, "load_prefs", lambda: {})
    monkeypatch.setattr(server, "folder_trigger", lambda _: "testfox")
    monkeypatch.setattr(server.captions, "status", lambda: {"state": "idle"})
    return dict(family="krea2", values=dict(LORA_OUTPUT_DIR=str(tmp_path), MASKED_TRAINING=True,
                                           SAMPLE_PROMPT="testfox --seed 99"), image_folder=str(tmp_path))


def test_single_start_persists_all_and_protects_queue(setup, monkeypatch):
    started = []

    def start(*args, pilot):
        assert len(json.loads(Path(queue.QUEUE_FILE).read_text())) == 5
        started.append(pilot)
        return {"ok": True}

    monkeypatch.setattr(server, "_start_one", start)
    assert server._start_patch_queue(setup)["ok"]
    assert [r["pilot"]["arm"] for r in started] == ["A"]
    assert [r["pilot"]["arm"] for r in queue._q["items"]] == list("BMCD")
    with pytest.raises(ValueError, match="existing queue"):
        server._start_patch_queue(setup)
    queue.load()
    assert queue.status()["held"]
    first = queue.status()["items"][0]["id"]
    queue.move(first, 1)
    assert not queue.update(first, "anima", {}, "", "", "")
    assert queue.get(first)["pilot"]["arm"] == "B"
    with pytest.raises(ValueError, match="baseline"):
        patch_queue.launch_plan(queue.get(first), server.BASE_DIR)


def test_no_partial_batch_on_failure_or_busy(setup, monkeypatch):
    monkeypatch.setitem(server._run, "state", "running")
    with pytest.raises(ValueError, match="current run"):
        server._start_patch_queue(setup)
    server._run["state"] = "idle"

    def fail(*args, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(queue, "write_json", fail)
    with pytest.raises(OSError):
        server._start_patch_queue(setup)
    assert not queue.status()["items"]


def test_stage_failure_holds_pilot(setup, monkeypatch, tmp_path):
    queue.add("krea2", {}, str(tmp_path), "B", str(tmp_path))
    monkeypatch.setattr(server, "append_log", lambda *args: None)
    monkeypatch.setattr(server, "_log_where", lambda: "")
    monkeypatch.setattr(server, "_popen", lambda *a, **kw: SimpleNamespace(stdout=[], wait=lambda: 1))
    monkeypatch.setattr(server.history, "end", lambda *a: None)
    monkeypatch.setattr(server.push_notifications, "emit", lambda *a: None)
    server._run.update(values={}, lora="A", family="krea2", pause=False)
    server._run_stages([SimpleNamespace(name="FaPS training", cmd=[])], str(tmp_path))
    assert queue.status()["held"] and server._run["state"] == "failed"


def test_faps_phase_updates_preserve_training_counts(setup, monkeypatch, tmp_path):
    lines = []
    monkeypatch.setattr(server, "append_log", lines.append)
    monkeypatch.setattr(server.history, "end", lambda *a: None)
    monkeypatch.setattr(server.history, "feed_loss", lambda *a: None)
    monkeypatch.setattr(server.push_notifications, "emit", lambda *a: None)
    monkeypatch.setattr(queue, "on_run_ended", lambda *a: None)
    from fizgig.web import pod_stop
    monkeypatch.setattr(pod_stop, "maybe_start", lambda *a: None)

    def training():
        yield "[FaPS] Verifying base model on disk\n"
        assert server._run["progress"]["note"] == "Verifying base model on disk"
        yield "[training-progress] epoch 16/16 start step 360/384, 0/24 in epoch\n"
        yield "detail steps: 384/384 [00:00<00:00, 3.00s/it, avr_loss=0.1]\n"

    def previews():
        yield "[FaPS] Rendering Preview 1/42\n"
        progress = server._run["progress"]
        assert progress["note"] == "Rendering Preview 1/42"
        assert progress["step"] == 384 and progress["epoch_step"] == 24

    streams = iter((training(), previews()))
    monkeypatch.setattr(server, "_popen", lambda *a, **kw: SimpleNamespace(stdout=next(streams), wait=lambda: 0))
    server._run.update(values={}, lora="Detail10", family="krea2", pause=False)
    server._run_stages([SimpleNamespace(name=name, cmd=[]) for name in ("FaPS training", "FaPS matched previews")],
                       str(tmp_path))
    assert server._run["state"] == "completed"
    assert server._run["progress"]["percent"] == 100
    assert not server._run["progress"]["note"]
    assert "Stage 2/2 · FaPS matched previews" in "".join(lines)


@pytest.fixture
def cpu_pilot(setup, monkeypatch):
    """Run generated commands through the real parser with a tiny CPU DiT and synthetic codecs."""
    monkeypatch.syspath_prepend(str(Path(server.BASE_DIR) / "scripts"))
    import krea2_patch_pilot as pilot

    class CPU:
        cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                               get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state,
                               max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0,
                               Event=lambda **kw: SimpleNamespace(record=lambda: None, elapsed_time=lambda _: 0),
                               empty_cache=lambda: None)

        def device(self, _):
            return torch.device("cpu")

        def __getattr__(self, key):
            return getattr(torch, key)

    monkeypatch.setattr(pilot, "torch", CPU())
    driver = KREA2.load_driver()
    monkeypatch.setattr(pilot, "KREA2", SimpleNamespace(load_driver=lambda: driver))
    monkeypatch.setattr(driver, "load_vae", lambda *a: None)
    monkeypatch.setattr(driver, "encode_images", lambda _, imgs: [torch.randn(2, imgs[0].shape[0]//8,
                                                                               imgs[0].shape[1]//8)])
    monkeypatch.setattr(driver, "load_text_encoder", lambda *a: None)
    monkeypatch.setattr(driver, "unload_text_encoder", lambda *a: None)
    monkeypatch.setattr(driver, "encode_text", lambda *a: [dict(hidden_states=torch.randn(3, 1, 16),
                                                               attention_mask=torch.ones(3, dtype=torch.bool))])
    monkeypatch.setattr(driver, "generate", lambda *a, **kw: torch.ones(1, 2, 1, 4, 4))
    monkeypatch.setattr(driver, "decode", lambda *a: Image.new("RGB", (8, 8)))
    base = _tiny_dit(patch=2)
    monkeypatch.setattr(quant, "load_base", lambda *a, **kw: (copy.deepcopy(base), 0))
    seen = []

    def start(*args, pilot):
        _, _, plan = patch_queue.launch_plan(pilot, server.BASE_DIR)
        for d in plan.dirs:
            Path(d).mkdir(parents=True)
        for path, text in plan.files:
            Path(path).write_text(text, encoding="utf8")
        for stage in plan.stages:
            argv = stage.cmd[2:]
            if argv[1] == "train":
                argv += ["--swap", "0", "--rank", "2"]
            monkeypatch.setattr(sys, "argv", argv)
            runner.main()
        seen.append(pilot["pilot"].get("arm", "review"))
        return {"ok": True}

    runner = pilot
    monkeypatch.setattr(server, "_start_one", start)
    folder = Path(setup["image_folder"])
    Image.new("RGB", (768, 1366), "red").save(folder / "second.png")
    (folder / "portrait.txt").write_text("Ferwildir, fox, running", encoding="utf8")
    (folder / "second.txt").write_text("fox, FERWILDIR, sleeping", encoding="utf8")
    setup["values"].update(SAMPLE_PROMPT="unrelated --seed 77", SAMPLE_SEED=99)
    return pilot, driver, seen, folder


@pytest.fixture
def fake_tagger(monkeypatch):
    from fizgig.dataset import taggers

    class FakeTagger:
        categories = {"fox": 0, "jumping": 0, "sleeping": 0}

        def __init__(self, folder):
            pass

        def scores(self, image):
            return dict(fox=.9, jumping=.8, sleeping=.6)

        def close(self):
            pass

    fake = SimpleNamespace(Tagger=FakeTagger, KEEP_SCORE=.2)
    monkeypatch.setattr(taggers, "research_tagger", lambda: ("fake", fake, "fake"))


def test_reinforcement_queue(setup, cpu_pilot, fake_tagger, monkeypatch, capsys):
    runner, driver, seen, folder = cpu_pilot
    setup["values"]["MASKED_TRAINING"] = False  # Synthetic latent sizes differ from real mask grids.
    monkeypatch.setattr(driver, "encode_images", lambda _, imgs: [torch.randn(2, 8, 8) if imgs[0].shape[0] > 700 else torch.randn(2, 4, 4)])
    for n in range(23):
        Image.new("RGB", (640, 640), (n+1, 128, 0)).save(folder / f"extra{n}.png")
        (folder / f"extra{n}.txt").write_text(f"Ferwildir, fox, jumping, tag{n}")
    response = server._start_patch_queue({**setup, "reinforcement": True})
    assert response.get("ok"), response
    sweep = Path(response["output"])
    for _ in range(4):
        queue.start_next(server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen[-5:] == ["Full16", "R00", "R05", "R10", "R20"]
    results = json.loads((sweep / "comparison.json").read_text())["arms"]
    assert len({r["checkpoint"] for r in results.values()}) == 1
    assert (sweep / "Full16/work/epoch10.pt").exists()
    assert results["R00"]["native"] == 0
    assert results["Full16"]["native"] == results["R00"]["updates"]
    assert set(results["Full16"]["validation"]) == {"10", "16"}
    assert len(json.loads((sweep / "unblind-key.json").read_text())) == 12
    assert ZipFile(sweep / "images.zip").testzip() is None
    from fizgig.training.progress import TrainingProgressTracker
    tracker = TrainingProgressTracker()
    updates = [tracker.consume(line) for line in capsys.readouterr().out.splitlines()]
    final = [u for u in updates if u and u["kind"] == "training"][-1]
    assert final["step"] == final["total_steps"] == 384
    assert server.sample_info(results["R20"]["samples"]["16-1"])["epoch"] == 16
    for arm in seen[-4:]:
        r = results[arm]
        assert r["crops"] == r["whole"]
        assert r["total_seconds"] == r["shared_seconds"] + r["continuation_seconds"]
    assert [results[a]["native"] for a in seen[-4:]] == [0, 8, 14, 28]
    assert len(json.loads((sweep / "stages.json").read_text())["validation_tags"]) == 1
    assert "ferwildir" not in (sweep / "sources.json").read_text().lower()
    assert "ferwildir" not in (sweep / "comparison.json").read_text().lower()
    fork = sweep / "Full16/work/epoch10.pt"
    fork.write_bytes(b"invalid fork")
    with pytest.raises(ValueError, match="Changed epoch 10 fork"):
        monkeypatch.setattr(sys, "argv", ["pilot", "train", str(sweep / "cache"), str(folder / "portrait.png"),
                                        "R10", str(sweep / "retry/work"), "--resume", str(fork), "--queue-name", "retry"])
        runner.main()


@pytest.mark.parametrize("retired", [False, True])
def test_all_stages_one_click(setup, cpu_pilot, fake_tagger, monkeypatch, retired):
    runner, driver, seen, folder = cpu_pilot
    if retired:
        monkeypatch.setattr(server, "folder_trigger", lambda _: "ferwildir")
    response = server._start_patch_queue(setup)
    assert response.get("ok"), response
    for _ in range(4):
        queue.start_next(server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen == list("ABMCD")
    root = Path(response["output"])
    comparison = json.loads((root / "comparison.json").read_text())
    texts = [p for p, _ in comparison["prompts"]]
    assert set(texts) == {"fox, running", "fox, sleeping"}
    assert [seed for _, seed in comparison["prompts"]] == [99, 100]
    assert all(r["updates"] == 16 for r in comparison["arms"].values())
    sources = json.loads((root / "sources.json").read_text())
    assert any(s.get("mask") for s in sources)
    if retired:
        assert {s["caption"] for s in sources} == set(texts)
    else:
        assert all(s["caption"] == "testfox" for s in sources)
    for arm in seen:
        previews = sorted((root / arm / "sample").glob("*.png"))
        assert len(previews) == 2
        preview = previews[0]
        info = server.sample_info(preview.name)
        assert info["epoch"] == 8 and info["idx"] == 0
        assert server.epoch_prompts(str(preview.parent), info["run"]) == {"8": texts}
        assert (root / arm / (info["run"] + ".safetensors")).exists()
    key = json.loads((root / "unblind-key.json").read_text())
    with ZipFile(root / "images.zip") as archive:
        assert set(archive.namelist()) == set(key) | {"prompts.json"}
        assert set(key.values()) == {"base", *seen}

    original = (root / "images.zip").read_bytes()
    calls = []
    monkeypatch.setattr(driver, "generate", lambda *a, **kw: calls.append(kw["seed"]) or torch.ones(1, 2, 1, 4, 4))
    train = runner.train
    monkeypatch.setattr(runner, "train", lambda *a: pytest.fail("review retrained"))
    setup["values"]["SAMPLE_PROMPT"] = "changed"
    (folder / "portrait.txt").write_text("Ferwildir, fox, jumping", encoding="utf8")
    (root / "cache/prompt-1.safetensors").write_bytes(b"stale embedding")
    encoded = []
    encode = driver.encode_text
    monkeypatch.setattr(driver, "encode_text", lambda te, captions: encoded.extend(captions) or encode(te, captions))
    response = server._start_patch_queue({**setup, "review": True})
    assert response.get("ok"), response
    review = Path(response["output"])
    assert set(encoded) == {"", "fox, jumping", "fox, sleeping"}
    assert {r["source"] for r in json.loads((review / "prompt-sources.json").read_text())} == {"portrait.png", "second.png"}
    assert review.parent == root and seen == list("ABMCD") + ["review"]
    assert (root / "images.zip").read_bytes() == original
    assert len(set(calls)) == 6 and calls == calls[:6] * 5 and not {99, 100}.intersection(calls)
    key = json.loads((review / "unblind-key.json").read_text())
    with ZipFile(review / "images.zip") as archive:
        assert set(archive.namelist()) == set(key) | {"prompts.json", "scores.csv", "README.txt"}
        assert len(archive.read("scores.csv").splitlines()) == 31
        for pair_folder, pair in json.loads(archive.read("prompts.json")).items():
            assert pair["prompt"] in ("fox, jumping", "fox, sleeping") and pair["seed"] in calls
            assert {v for k, v in key.items() if k.startswith(pair_folder + "/")} == {"base", *"ABCD"}
    monkeypatch.setattr(runner, "train", train)
    tags = review / "prompt-sources.json"
    tags.rename(review / "hidden.json")
    with pytest.raises(ValueError, match="dataset tags"):
        server._start_patch_queue({**setup, "ratios": True})
    assert not queue.status()["items"]
    (review / "hidden.json").rename(tags)
    saved = (review / "images.zip").read_bytes()
    expected = calls[:6]
    calls.clear()
    response = server._start_patch_queue({**setup, "ratios": True})
    assert response.get("ok"), response
    ratios = Path(response["output"])
    assert [job["pilot"]["arm"] for job in queue._q["items"]] == ["C75", "C100"]
    for _ in range(2):
        queue.start_next(server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen[-3:] == ["C25", "C75", "C100"] and calls == expected * 3
    assert (review / "images.zip").read_bytes() == saved
    result = json.loads((ratios / "comparison.json").read_text())
    assert [result["arms"][a]["detail_updates"] for a in seen[-3:]] == [4, 12, 16]
    assert {a for a, r in result["arms"].items() if r["reused"]} == {"A", "B", "C50"}
    mapping = json.loads((ratios / "unblind-key.json").read_text())
    with ZipFile(ratios / "images.zip") as archive:
        assert len(mapping) == 36 and len(archive.read("scores.csv").splitlines()) == 37
        for name, prompt in json.loads(archive.read("prompts.json")).items():
            assert prompt["seed"] in expected
            assert {v for k, v in mapping.items() if k.startswith(name + "/")} == set(result["arms"])
    from fizgig.krea2.patch_ratios import load_ratio
    (ratios / "conditioning/prompt-1.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="inputs changed"):
        load_ratio(ratios, result["plan"])
    calls.clear()
    Image.new("RGB", (1024, 1024), "blue").save(folder / "unused.png")
    (folder / "unused.txt").write_text("Ferwildir, blue, sky")
    (root / "selection.json").write_text(json.dumps({"unused": ["unused.png"]}))
    response = server._start_patch_queue({**setup, "staged": True})
    assert response.get("ok"), response
    stages = Path(response["output"])
    for _ in range(3):
        queue.start_next(server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen[-4:] == ["Full", "Descending", "Crops", "Reinforced"]
    assert calls == [expected[0], expected[3]] * 12
    report = json.loads((stages / "comparison.json").read_text())
    if retired:
        assert json.loads((stages / "stages.json").read_text())["validation_tags"] == ["blue, sky"]
    assert report["validation_images"] == ["unused.png"]
    assert "unused.png" in report["arms"]["Full"]["validation"]["8"]
    assert len(json.loads((stages / "unblind-key.json").read_text())) == 26
    for arm in seen[-4:]:
        records = [json.loads(line) for line in (stages / arm / "work/steps.jsonl").read_text().splitlines()]
        assert [r["step"] for r in records] == list(range(17, 33))
        assert sum(r["view"] == "native" for r in records) == {"Full":16, "Reinforced":2}.get(arm, 0)
        assert all((stages / arm / "work" / f"step-{n}.safetensors").exists() for n in (20, 24, 32))
    assert sum(s["crops"] for s in report["arms"]["Crops"]["stages"].values()) == 8
    from fizgig.krea2 import swap_calibration as swap

    monkeypatch.setattr(swap, "hardware", lambda: "cpu")
    monkeypatch.setattr(swap, "profile_for", lambda *args: dict(folder="cpu", hardware="cpu",
                                                                swaps=dict.fromkeys(swap.GRIDS, 0)))
    response = server._start_patch_queue({**setup, "combined": True})
    assert response.get("ok"), response
    combined = Path(response["output"])
    for _ in range(5):
        queue.start_next(server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen[-6:] == list(patch_queue.COMBINED)
    comparison = json.loads((combined / "comparison.json").read_text())
    assert set(comparison["arms"]) == set(patch_queue.COMBINED)
    assert {p["tag"] for p in comparison["rare"]} == {"jumping", "sleeping"}
    assert len(json.loads((combined / "rare/unblind-key.json").read_text())) == 14
    assert len(json.loads((combined / "unblind-key.json").read_text())) == 38
    for arm in seen[-5:]:
        stages = comparison["arms"][arm]["stages"].values()
        assert sum(s["crops"] for s in stages) == 7
        assert sum(s["full"] for s in stages) == 2
    assert all("ferwildir" not in t.lower() for t in encoded)
    if retired:
        assert "Ferwildir" in (folder / "portrait.txt").read_text()
        (folder / "second.txt").write_text("Ferwildir,")
    (folder / "portrait.txt").unlink()
    if not retired:
        (folder / "second.txt").write_text("testfox,", encoding="utf8")
    with pytest.raises(ValueError, match="No descriptive image tags"):
        runner.review(root / "new", driver)


def test_review_requires_previous_run(setup):
    with pytest.raises(ValueError, match="No completed"):
        server._start_patch_queue({**setup, "review": True})
    assert not queue.status()["items"]


def test_caption_selection(tmp_path):
    from fizgig.krea2.patch_experiment import dataset_prompts
    texts = ["fox, forest", "Forest, fox", "fox, forest, tree", "fox, ocean"]
    names = [f"{i}.png" for i in range(len(texts))]
    cfg = dict(folder=str(tmp_path), ext=".caption", images=names, trigger="fox")
    (tmp_path / "sources.json").write_text(json.dumps([{"source": n} for n in names]))
    for i, text in enumerate(texts):
        (tmp_path / f"{i}.caption").write_text(text, encoding="utf-8-sig")
    assert dataset_prompts(tmp_path, cfg, tmp_path, [1, 2]) == [[texts[0], 1], [texts[3], 2]]
    (tmp_path / "2.caption").unlink()
    (tmp_path / "3.caption").unlink()
    assert dataset_prompts(tmp_path, cfg, tmp_path, [1, 2]) == [[texts[0], 1]]


def test_swap_selection_and_reinforcement():
    from fizgig.krea2 import swap_calibration as swap
    def time_row(count, seconds, free=2**30, loss=.1):
        return dict(swap=count, seconds=seconds, min_free=free, samples=[dict(loss=loss, norm=1.)])
    rows = {"26": {g: time_row(26, 1.) for g in swap.GRIDS},
            "20": {"100": time_row(20, .5, free=1), "75": time_row(20, .99),
                   "50": time_row(20, .9), "25": time_row(20, .8)},
            "14": {"25": time_row(14, .5, loss=2.)}}
    profile = dict(swaps=swap.choose(rows))
    assert profile["swaps"] == {"100": 26, "75": 26, "50": 20, "25": 20}
    assert swap.count_for(profile, "Crops", 11) == 20
    assert swap.count_for(profile, "Reinforced", 14) == 26


def test_swap_round_trip_preserves_updates():
    from fizgig.krea2.swap_calibration import change_swap
    from fizgig.families.lora import FamilyLoRA
    from fizgig.training.muon_me import MuonME

    def run(counts):
        torch.manual_seed(100)
        driver = KREA2.load_driver()
        driver.set_options({"training_method": "global_replay"})
        model = _tiny_dit(layers=6).requires_grad_(False).train()
        device = torch.device("cpu")
        driver.enable_block_swap(model, 4, device, send_only=True)
        net = FamilyLoRA(model, driver, device=device)
        net.add_trainable(2, 2, blocks={b.id for b in driver.block_map(model)[0].blocks})
        params = net.parameters()
        opt = MuonME(params, lr=.00045)
        cond = dict(hidden_states=torch.randn(3, 1, 16), attention_mask=torch.ones(3, dtype=torch.bool))
        for count in counts:
            opt.zero_grad(set_to_none=True)
            change_swap(driver, model, params, count, device)
            driver.training_loss(model, torch.randn(1, 2, 4, 4), cond, torch.Generator().manual_seed(123))
            driver.backward_training_loss()
            opt.step()
        return [p.detach().clone() for p in params]
    expected = run([4, 4, 4, 4])
    actual = run([4, 3, 2, 4])
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_swap_benchmark_queue(setup, monkeypatch, tmp_path):
    from fizgig.krea2 import swap_calibration as swap
    source = tmp_path / "FaPS-20261212-test"
    source.mkdir()
    (source / "experiment.json").write_text(json.dumps(dict(folder=str(tmp_path))))
    (source / "images.zip").touch()
    (source / "cache").mkdir()
    (source / "cache/ready.json").touch()
    (source / "comparison.json").write_text(json.dumps(dict(arms={a: {"updates": 8} for a in "ABMCD"})))
    work = source / "A/work"
    work.mkdir(parents=True)
    (work / "step-8.safetensors").touch()
    with pytest.raises(ValueError, match="resume.pt"):
        server._start_patch_queue({**setup, "swap_benchmark": True})
    (work / "resume.pt").touch()
    commands = []

    def start(*args, pilot):
        _, _, plan = patch_queue.launch_plan(pilot, server.BASE_DIR)
        commands.extend(stage.cmd for stage in plan.stages)
        return {"ok": True}

    monkeypatch.setattr(server, "_start_one", start)
    response = server._start_patch_queue({**setup, "swap_benchmark": True})
    assert response["ok"] and commands[0][3] == "swap-prepare"
    assert [c[-1] for c in commands[1:]] == [str(n) for n in swap.COUNTS] + ["verify"]
    assert Path(response["output"]).parent == source


def test_combined_schedule_matches_crops_and_reinforcements():
    from fizgig.krea2.staged_resolution import COMBINED, combined_views, view_grid
    visits = [SimpleNamespace(epoch=e, source=str(i)) for e in range(8, 16) for i in range(24)]
    views = {a: combined_views(a, visits, 42) for a in COMBINED}
    assert views["Full"] == ["native"] * 192
    for arm, plan in list(views.items())[1:]:
        assert len(plan) == 192 and plan.count("native") == 20
        assert sum(v.startswith(("crop", "detail")) for v in plan) == 86
        assert [v == "native" for v in plan] == [v == "native" for v in views["StageA"]]
        assert [v.startswith(("crop", "detail")) for v in plan] == [
            v.startswith(("crop", "detail")) for v in views["StageA"]]
        grids = [view_grid(plan[i]) for i in (0, 48, 96)]
        assert grids == (["75", "50", "25"] if arm == "StageA" else
                         ["50", "50", "25"] if arm in ("StageB", "StageD") else ["25"]*3)
        assert any("Rare" in v for v in plan) == (arm in ("StageD", "StageE"))


def test_rare_tag_ranking_and_mask():
    from collections import Counter
    from fizgig.krea2.combined_crops import candidates, judge
    image = Image.new("RGB", (128, 128))
    image.paste("red", (64, 64, 128, 128))
    tagger = SimpleNamespace(categories={"hat": 0, "coat": 0, "fox": 0},
                             scores=lambda im: {"fox": 1., "hat": im.getpixel((0, 0))[0]/255, "coat": .05})

    def rate(pic):
        return judge(tagger, .2, "trigger, fox, hat, coat", pic, Counter(fox=10, hat=1, coat=4), 10)

    options = candidates(image, None, 25, (0, 0), rate)
    assert options[0]["caption"] == "trigger, fox"
    best = max(options, key=lambda c: c["score"])
    assert best["box"] == (64, 64, 128, 128) and best["visible"] == {"hat": 1.}
    mask = Image.new("L", image.size)
    mask.putpixel((0, 0), 255)
    assert candidates(image, mask, 25, (0, 0), rate) == options[:1]


def test_fixed_swap_recovery(tmp_path, monkeypatch):
    from fizgig.krea2 import swap_calibration as swap

    root = tmp_path / "Swap-20261212"
    root.mkdir()
    config = {"swap": 26}
    info = dict(config=config, hardware="gpu", resume="epoch8")
    monkeypatch.setattr(swap, "hardware", lambda: "gpu")
    swap.save(root / "inputs.json", info)
    baseline = {g: dict(swap=26, samples=[dict(loss=.1, norm=1.) for _ in range(7)]) for g in swap.GRIDS}
    swap.save(root / "26.json", dict(status="complete", grids=baseline))
    repeat = copy.deepcopy(baseline)
    repeat["100"]["samples"][2]["norm"] = 1.1

    def recover(status="complete"):
        swap.save(root / "verify.json", dict(status=status, grids=repeat))
        return swap.profile_for(tmp_path, config, "epoch8")

    assert recover("running") is None
    profile = recover()
    assert profile["mode"] == "fixed-baseline"
    assert set(profile["swaps"].values()) == {26}
    assert profile["repeat_deltas"]["100"]["norm"] == pytest.approx(.1)
    assert swap.profile_for(tmp_path, config, "different") is None
    assert swap.profile_for(tmp_path, dict(config, rank=64), "epoch8") is None
    swap.finish(root, info, {"26": baseline}, profile["swaps"], repeat, None,
                SimpleNamespace(blocks_to_swap=26), [], torch.device("cpu"))
    assert (root / "fixed-baseline.json").exists()
    assert not (root / "comparison.json").exists()
    repeat["25"]["swap"] = 14
    assert recover() is None
    repeat["25"]["swap"] = 26
    repeat["50"]["samples"].pop()
    assert recover() is None


def test_retired_cached_tags(tmp_path):
    review = tmp_path / "Review-01"
    review.mkdir()
    for name in ("review.json", "images.zip", "unblind-key.json"):
        (review / name).touch()
    sources = tmp_path / "sources.json"
    sources.write_text('[{"caption":"Ferwildir"}]')
    (review / "prompt-sources.json").write_text('[{"caption":"solo, ferwildir"}]')
    with pytest.raises(ValueError, match="fresh baseline"):
        patch_queue.tagged_review(tmp_path)
    sources.write_text('[{"caption":"solo"}]')
    with pytest.raises(ValueError, match="refresh"):
        patch_queue.tagged_review(tmp_path)


def test_reinforcement_matched_bursts():
    from fizgig.krea2.reinforcement import RATES, views
    assert views("Full16", 24, 42) == ["native"] * 384
    for count in range(1, 25):
        previous = None
        for arm in list(RATES)[1:]:
            schedule = views(arm, count, 42)
            assert len(schedule) == count*6
            assert schedule.count("detail") == schedule.count("small")
            assert abs(schedule.count("native") - count*6*RATES[arm]/100) <= 1
            if previous:
                assert all(a == b or b == "native" for a, b in zip(previous, schedule))
            previous = schedule
    assert [views(a, 24, 42).count("native") for a in list(RATES)[1:]] == [0, 8, 14, 28]


def test_progressive_one_run(setup, cpu_pilot, fake_tagger, monkeypatch):
    runner, driver, seen, folder = cpu_pilot
    from fizgig.krea2.progressive import normalize
    raw = dict(stages=[dict(mp=1.5, epochs=1), dict(mp=.25, epochs=4, rate=25),
                       dict(mp=.5, epochs=2)], reinforce=1, crops=50)
    assert normalize(raw)["epochs"] == 7
    result = server._start_patch_queue(dict(**setup, progressive=raw))
    assert result.get("ok"), result
    root = Path(result["output"])
    assert seen == ["Progressive"]
    work = root / "Progressive/work"
    rows = [json.loads(line) for line in (work / "steps.jsonl").read_text().splitlines()]
    assert len(rows) == 14
    assert [r["mp"] for r in rows] == [1.5]*2 + ([.25]*3+[1])*2 + [.5]*4
    for r in rows:
        assert r["width"] * r["height"] / 1024**2 == pytest.approx(r["mp"], rel=.1)
    assert all((work / f"step-{n}.safetensors").exists() for n in (2, 10, 14))
    report = json.loads((root / "result.json").read_text())
    assert [r["crops"] for r in report["stages"]] == [0, 3, 2]
    assert [r["corrections"] for r in report["stages"]] == [0, 2, 0]
    assert len(list((root / "Progressive/sample").glob("*_e000007_*.png"))) == 2
    assert "ferwildir" not in (root / "cache/ready.json").read_text().lower()


def test_progressive_validation_and_placement():
    from fizgig.krea2.progressive import assignments, normalize, Placement
    for bad in (None, [], {}, {"stages": [None, {}]},
                {"stages": [dict(mp=1, epochs=2), dict(mp=.5, epochs=0)]},
                {"stages": [dict(mp=1, epochs=2), dict(mp=.5, epochs=2, rate=10)], "reinforce": .5}):
        with pytest.raises(ValueError):
            normalize(bad)
    plan = normalize(dict(stages=[dict(mp=1.5, epochs=10), dict(mp=.25, epochs=6, rate=10)], crops=0))
    steps = assignments(plan, 24, 42)
    assert len(steps) == 384
    assert steps.count((2, "whole150")) == 14
    assert steps.count((2, "whole25")) == 130
    tuner = Placement()
    for _ in range(8):
        assert tuner.target(.25, 26, 2**31) == 26
    assert tuner.target(.25, 26, 2**31) == 25
    assert tuner.target(.25, 25, 2**29) == 26
    assert tuner.target(1.5, 21, 2**31) == 26


def test_progressive_full_dataset_without_tagger(setup, cpu_pilot, monkeypatch):
    from fizgig.dataset import taggers
    runner, driver, seen, folder = cpu_pilot
    monkeypatch.setattr(taggers, "research_tagger", lambda: pytest.fail("no crops requested"))
    monkeypatch.setattr(driver, "encode_images", lambda _, imgs: [torch.randn(2, 8, 8)])
    setup["values"]["MASKED_TRAINING"] = False
    for n in range(23):
        Image.new("RGB", (320, 320), (n+1, 128, 0)).save(folder / f"extra{n}.png")
        (folder / f"extra{n}.txt").write_text(f"Ferwildir, fox, tag{n}")
    raw = dict(stages=[dict(mp=.25, epochs=1), dict(mp=.5, epochs=1)], crops=0, adaptive=False)
    response = server._start_patch_queue(dict(**setup, progressive=raw))
    assert response.get("ok"), response
    root = Path(response["output"])
    cache = json.loads((root / "cache/ready.json").read_text())
    assert len(cache["sources"]) == 25
    assert all(set(item["views"]) == {"whole25", "whole50"} for item in cache["sources"].values())
    assert json.loads((root / "result.json").read_text())["updates"] == 50


def test_reinforcement_then_progressive(setup, cpu_pilot, fake_tagger, monkeypatch):
    runner, driver, seen, folder = cpu_pilot
    setup["values"]["MASKED_TRAINING"] = False
    monkeypatch.setattr(driver, "encode_images", lambda _, imgs: [torch.randn(2, 8, 8)])
    raw = dict(stages=[dict(mp=1.5, epochs=2), dict(mp=.25, epochs=3, rate=20)], reinforce=1)
    body = dict(**setup, reinforcement=True, progressive=raw)
    with pytest.raises(ValueError, match="at least two"):
        server._start_patch_queue(dict(body, progressive={"stages": []}))
    assert not seen and not queue.status()["items"]
    response = server._start_patch_queue(body)
    assert response.get("ok"), response
    remaining = json.loads(Path(queue.QUEUE_FILE).read_text())
    assert [item["pilot"]["arm"] for item in remaining] == ["R00", "R05", "R10", "R20", "Progressive"]
    sweep = Path(response["output"])
    custom = Path(remaining[-1]["pilot"]["root"])
    assert custom != sweep and not custom.exists()
    monkeypatch.setattr(queue, "schedule", lambda delay, starter: queue.start_next(starter))
    for _ in range(5):
        queue.on_run_ended("finished", seen[-1], server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen == ["Full16", "R00", "R05", "R10", "R20", "Progressive"]
    assert not queue.status()["items"]
    assert (sweep / "images.zip").is_file()
    report = json.loads((custom / "result.json").read_text())
    assert report["updates"] == 10
    assert [s["mp"] for s in report["stages"]] == [1.5, .25]
    archive, = folder.glob("FaPS-review-*.zip")
    with ZipFile(archive) as review:
        assert review.testzip() is None
        names = review.namelist()
        assert len([n for n in names if n.endswith("steps.jsonl")]) == 6
        assert len([n for n in names if n.endswith(".png")]) == 14
        assert {"reinforcement/comparison.json", "reinforcement/unblind-key.json",
                "progressive/result.json", "progressive/crop-audit.json"} <= set(names)
        assert not any(n.endswith((".pt", ".safetensors", ".zip")) or "/inputs/" in n or "/cache/" in n for n in names)
        assert set(json.loads(review.read("reinforcement/unblind-key.json"))) == {
            n.removeprefix("reinforcement/") for n in names if n.startswith("reinforcement/pair-")}


def test_detail_retention(setup, cpu_pilot, fake_tagger, monkeypatch):
    runner, driver, seen, folder = cpu_pilot
    setup["values"]["MASKED_TRAINING"] = False
    monkeypatch.setattr(driver, "encode_images", lambda _, imgs: [torch.randn(2, 8, 8)])
    (folder / "portrait.txt").write_text("solo, wolf, bara, character name")
    response = server._start_patch_queue(dict(**setup, reinforcement=True))
    source = Path(response["output"])
    for _ in range(4):
        queue.start_next(server._queue_starter)
    original = (source / "comparison.json").read_bytes()
    response = server._start_patch_queue(dict(**setup, retention=True))
    assert response.get("ok"), response
    root = Path(response["output"])
    for _ in range(2):
        queue.start_next(server._queue_starter)
        assert not queue.status()["held"], queue.status()
    assert seen[-3:] == ["Whole0", "Whole10", "Detail10"]
    assert original == (source / "comparison.json").read_bytes()
    with ZipFile(folder / f"FaPS-review-{root.name}.zip") as z:
        assert z.testzip() is None
        study = json.loads(z.read("comparison.json"))
        assert set(study["arms"]) == {"Full16", *"ABCDE"}
        assert study["arms"]["A"]["crops"] == study["arms"]["B"]["crops"] == 0
        assert study["arms"]["E"]["whole"] == 0
        assert len(json.loads(z.read("unblind-key.json"))) == 42
        assert "bara" not in z.read("prompts.json").decode()
        assert len([n for n in z.namelist() if n.startswith("details/")]) == 42
        assert not any(n.endswith((".pt", ".safetensors")) for n in z.namelist())
    (source / "R00/work/step-32.safetensors").write_bytes(b"bad")
    from fizgig.krea2.detail_retention import check
    with pytest.raises(ValueError, match="control R00"):
        check(root)


def test_progressive_placement_reuses_verified_speed_after_reclaim():
    from fizgig.krea2.progressive import Placement
    p = Placement()
    free = 3 * 1024**3
    cur = p.target(.25, 26, free)
    for seconds in (3.2, 3.0, 3.4):
        for _ in range(8):
            cur = p.target(.25, cur, free, seconds)
    assert cur == 25
    assert p.target(1, cur, free) == 26
    p.reset()
    assert p.target(.25, 26, free) == 26
    assert [p.target(.25, 26, free, 3.2) for _ in range(3)] == [26, 26, 25]
    p.reset()
    assert all(p.target(.25, 26, free-1024**3, 3.2) == 26 for _ in range(4))
    assert p.target(.25, 25, 512*1024**2, 4) == 26


def test_progressive_polaris_handoff(setup, cpu_pilot, fake_tagger, monkeypatch):
    pilot, driver, seen, folder = cpu_pilot
    instances = []
    original = pilot.MuonME

    def make_muon(params, **kwargs):
        instances.append(original(params, **kwargs))
        return instances[-1]

    monkeypatch.setattr(pilot, "MuonME", make_muon)
    raw = dict(stages=[dict(mp=1, epochs=1), dict(mp=.5, epochs=1), dict(mp=.25, epochs=1)],
               polaris_first=True)
    response = server._start_patch_queue(dict(**setup, progressive=raw))
    assert response.get("ok"), response
    root = Path(response["output"])
    assert seen == ["Progressive"] and len(instances) == 1
    stages = json.loads((root / "result.json").read_text())["stages"]
    assert [s["optimizer"] for s in stages] == ["Polaris-ME", "Muon-ME", "Muon-ME"]
    assert [s["lr"] for s in stages] == [.02, .00045, .00045]
    work = root / "Progressive/work"
    rows = [json.loads(line) for line in (work / "steps.jsonl").read_text().splitlines()]
    assert [r["optimizer"] for r in rows] == ["Polaris-ME"]*2 + ["Muon-ME"]*4
    assert torch.load(work / "resume.pt", weights_only=True)["optimizer_name"] == "Muon-ME"
    from fizgig.training import step_log
    graph = step_log.read(step_log.loss_path(work.parent, root.name))
    assert graph["steps"] == 6 and graph["epochs"] == [[1, 1], [2, 3], [3, 5]]
    assert [r[3] for r in graph["points"][:3]] == [.02, .02, .00045]
    assert [r[2] for r in graph["points"]] == [round(r["loss"], 6) for r in rows]
    archive, = folder.glob("FaPS-review-*.zip")
    with ZipFile(archive) as review:
        assert json.loads(review.read("progressive/result.json"))["stages"] == stages
        probes = json.loads(review.read("progressive/prompt-sources.json"))
        assert len(probes) == 3 and probes[-1]["seed"] == 1236
        assert probes[-1]["caption"].startswith("Ferwildir, solo, anthro")
        assert probes[-1]["caption"].endswith("watermark, confident expression, purple eyes")
        assert any(name.endswith("_1236.png") for name in review.namelist())
        assert b"Ferwildir" not in review.read("progressive/sources.json")
        assert not any(name.endswith((".safetensors", ".pt")) for name in review.namelist())
