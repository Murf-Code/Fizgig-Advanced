"""Full-model harness smoke checks and pinned fixture integrity.

CPU CI verifies fixture metadata and CLI safety. Native FakeTensor launches
are opt-in and use a separate process, not the pytest CUDA context.
"""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from memsim import CardMeter, HEADERS, CAN_RUN, load_header, read_header, write_model_file


def test_header_fixture_inventory():
    headers = sorted(Path(HEADERS).glob("*.json.gz"))
    assert len(headers) >= 50
    for path in headers:
        h = load_header(path.name.removesuffix(".json.gz"))
        tensors = {k: v for k, v in h.items() if not k.startswith("__")}
        assert tensors, path.name
        for name, tensor in tensors.items():
            assert "dtype" in tensor and "shape" in tensor and "data_offsets" in tensor, (path.name, name)
            assert all(isinstance(x, int) and x >= 0 for x in tensor["shape"])
            a, b = tensor["data_offsets"]
            assert 0 <= a <= b


def test_header_only_file_roundtrip(tmp_path):
    h = {"weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33554432]}}
    path = write_model_file(h, tmp_path / "fixture.safetensors")
    assert read_header(path) == h
    assert os.path.getsize(path) < 1024


def test_cli_rejects_invalid_card_before_loading_models(tmp_path):
    cmd = [sys.executable, str(Path(__file__).with_name("run_memsim.py")), "krea2", "--card", "12", "--others", "12"]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert run.returncode != 0 and "Invalid simulated capacity" in run.stderr


@pytest.mark.skipif(not CAN_RUN or os.environ.get("FIZGIG_MEMSIM") != "1",
                    reason="requires opt-in CUDA-context full-model simulation")
@pytest.mark.parametrize("family", ["klein", "anima", "krea2"])
def test_full_model_launch_subprocess(tmp_path, family):
    path = tmp_path / "report.json"
    cmd = [sys.executable, str(Path(__file__).with_name("run_memsim.py")), family, "--card", "48",
           "--uncapped", "--megapixels", ".25", "--output", str(path),
           "--values", '{"SAMPLE_ENABLED":true,"OPTIMIZER_TYPE":"adamw","NETWORK_DIM":"8"}']
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:] + (path.read_text()[-4000:] if path.exists() else "")
    report = json.loads(path.read_text())
    assert report["simulated"] and not report["qualified"]
    assert report["error"] is None and report["ooms"] == 0 and not report["preview_failed"]
    assert any("train" in name.lower() for name in report["stages"])
    assert all(0 < allocated <= reserved for allocated, reserved in report["stages"].values())


def test_meta_dispatch_counts_storage_lifetimes_and_views():
    """Real torch dispatch and storage lifetimes, with no model data or CUDA."""
    import gc
    meter = CardMeter(cap=64 * 2**20, device_type="meta")
    with meter:
        base = torch.empty((1024, 1024), dtype=torch.float32, device="meta")
        assert meter.now == 4 * 2**20
        alias = base.view(-1)
        assert meter.now == 4 * 2**20
        independent = alias.clone()
        assert meter.now == 8 * 2**20
        del base
        gc.collect()
        assert meter.now == 8 * 2**20
        del alias, independent
        gc.collect()
        assert meter.now == 0
        meter.empty_cache()
        assert meter.reserved == 0


def test_meta_training_dispatch_tracks_forward_backward_and_adam_state():
    import gc
    meter = CardMeter(device_type="meta")
    with meter:
        model = torch.nn.Sequential(torch.nn.Linear(256, 128, device="meta"),
                                    torch.nn.GELU(), torch.nn.Linear(128, 64, device="meta"))
        opt = torch.optim.AdamW(model.parameters(), foreach=False, fused=False)
        inputs = torch.randn(8, 256, device="meta")
        resident = meter.now
        meter.reset_peaks()
        output = model(inputs)
        loss = output.square().mean()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        assert meter.peak > resident
        opt.step()
        assert len(opt.state) == len(list(model.parameters()))
        assert meter.now > resident
        opt.zero_grad(set_to_none=True)
        del loss, output, inputs, opt, model
        gc.collect()
        meter.empty_cache()
        assert meter.now == meter.reserved == 0


def test_cli_blocks_external_resume_before_model_import():
    cmd = [sys.executable, str(Path(__file__).with_name("run_memsim.py")), "krea2",
           "--values", '{"RESUME_TRAINING":"external-state"}']
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert run.returncode != 0 and "External input/output paths" in run.stderr
