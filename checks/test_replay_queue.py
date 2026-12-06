from fizgig.web import replay_queue


def test_matched_replay_recipe(tmp_path):
    jobs = replay_queue.settings(str(tmp_path))
    assert len(jobs) == 7
    assert len({v["LORA_OUTPUT_DIR"] for v in jobs}) == 7
    assert [v["__replay_bench"] for v in jobs[:4]] == ["baseline", "keep-blocks", "keep-blocks", "baseline"]
    assert [v["__replay_bench"] for v in jobs].count("parity-baseline") == 2
    for v in jobs:
        assert v["BATCH_SIZE"] == v["GRADIENT_ACCUMULATION"] == "1"
        assert v["BLOCKS_SWAP"] == "26" and v["DATASET_MEGAPIXELS"] == "0.75"
        assert v["FAMILY_PRECISION"] == "Refined INT4"
        assert not v["SAMPLE_ENABLED"] and not v["VALIDATION_HOLDOUT"]
        assert not v["KREA2_SELECTIVE_BLOCK_CHECK"]
        assert {k: x for k, x in v.items() if k not in ("LORA_NAME", "LORA_OUTPUT_DIR", "__replay_bench")} == {k: x for k, x in jobs[0].items() if k not in ("LORA_NAME", "LORA_OUTPUT_DIR", "__replay_bench")}


def test_artifact_gate(tmp_path):
    import json
    assert replay_queue.check_artifact(tmp_path, "baseline")
    p = tmp_path / "replay-baseline.json"
    p.write_text(json.dumps({"summary": {"n": 20}, "rows": [{}] * 25}))
    assert not replay_queue.check_artifact(tmp_path, "baseline")


def test_dataset_gate(tmp_path):
    assert replay_queue.dataset_problem(str(tmp_path))
    for i in range(25):
        (tmp_path / f"{i}.png").touch()
        (tmp_path / f"{i}.txt").touch()
    assert not replay_queue.dataset_problem(str(tmp_path))


def test_dataset_gate_excludes_mask_sidecars(tmp_path):
    for i in range(24):
        (tmp_path / f"{i}.png").touch()
        (tmp_path / f"{i}.txt").touch()
        (tmp_path / f"{i}-masklabel.png").touch()
    assert "at least 25" in replay_queue.dataset_problem(str(tmp_path))
    (tmp_path / "24.jpg").touch()
    (tmp_path / "24-MASKLABEL.PNG").touch()
    assert "24.jpg" in replay_queue.dataset_problem(str(tmp_path))
    (tmp_path / "24.txt").touch()
    assert not replay_queue.dataset_problem(str(tmp_path))


def test_compact_export_excludes_weights(tmp_path):
    import zipfile
    arm = tmp_path / replay_queue.ARMS[0][0]
    arm.mkdir()
    (arm / "training.log").write_text("test")
    (arm / "huge.safetensors").touch()
    (arm / "replay-parity-baseline.pt").touch()
    path = replay_queue.export_results(tmp_path)
    with zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {
            "Results-Summary/01-baseline/training.log", "Results-Summary/manifest.json"}
    assert (arm / "huge.safetensors").exists()
    assert (arm / "replay-parity-baseline.pt").exists()
    assert replay_queue.export_results(tmp_path) == path


def test_candidate_requires_bounded_eight_inputs(tmp_path):
    import json
    p = tmp_path / "replay-keep-blocks.json"
    data = {"summary": {"n": 20}, "rows": [{"residency": {"retained_count": 8, "retained_bytes": 288*1024*1024}} for _ in range(25)]}
    p.write_text(json.dumps(data))
    assert not replay_queue.check_artifact(tmp_path, "keep-blocks")
    data["rows"][0]["residency"]["retained_bytes"] += 1
    p.write_text(json.dumps(data))
    assert replay_queue.check_artifact(tmp_path, "keep-blocks")
