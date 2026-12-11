"""CPU-only regression tests for the opt-in host EMA path."""
import threading

import pytest
import torch

from fizgig.training.ema import EMAWeights
from fizgig.training.epoch_safety import TransactionalEMA


@pytest.mark.parametrize("ema_class", [EMAWeights, TransactionalEMA])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ramp", [2, 10])
def test_host_ema_trajectory_preview_and_resume(ema_class, dtype, ramp):
    torch.manual_seed(42)
    net = torch.nn.Linear(7, 5, dtype=dtype)
    normal = ema_class(net, .98, ramp=ramp)
    host = ema_class(net, .98, ramp=ramp, on_cpu=True)
    resumed = None
    try:
        saved = None
        for step in range(30):
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn_like(p) * .125)
            normal.update()
            host.update()
            if resumed is not None:
                resumed.update()
            if step == 11:
                saved = host.state_dict()
                frozen = [s.clone() for s in saved["shadow"]]
                resumed = ema_class(net, .98, ramp=ramp, on_cpu=True)
                resumed.load_state_dict(saved)
            if step in (7, 19, 29):
                expected = normal.state_dict()
                assert host.n == expected["n"]
                assert all(torch.equal(x, y) for x, y in zip(host.shadow, expected["shadow"]))
                raw = [p.detach().clone() for p in net.parameters()]
                host.swap_in()
                assert all(torch.equal(p, s.to(p.dtype)) for p, s in zip(net.parameters(), normal.shadow))
                host.swap_out()
                assert all(torch.equal(p, r) for p, r in zip(net.parameters(), raw))
        assert all(torch.equal(x, y) for x, y in zip(host.shadow, resumed.shadow))
        assert all(torch.equal(x, y) for x, y in zip(saved["shadow"], frozen))
        host.reset_from_raw()
        assert host.n == 0
        assert all(torch.equal(s, p.detach().float()) for s, p in zip(host.shadow, net.parameters()))
    finally:
        host.close()
        if resumed is not None:
            resumed.close()


def test_host_ema_worker_uses_independent_snapshot(monkeypatch):
    net = torch.nn.Linear(2, 2)
    host = EMAWeights(net, .98, on_cpu=True)
    expected = EMAWeights(net, .98)
    entered, release = threading.Event(), threading.Event()
    average = host._average

    def delayed(shadows, snapshots, decay):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("test worker timed out")
        average(shadows, snapshots, decay)

    monkeypatch.setattr(host, "_average", delayed)
    try:
        with torch.no_grad():
            for p in net.parameters():
                p.add_(1)
        expected.update()
        host.update()
        assert entered.wait(5)
        assert host._job is not None
        with torch.no_grad():
            for p in net.parameters():
                p.add_(5)
        release.set()
        assert all(torch.equal(x, y) for x, y in zip(host.shadow, expected.shadow))
    finally:
        release.set()
        host.close()


def test_worker_failure_prevents_transaction_and_remains_visible(monkeypatch):
    net = torch.nn.Linear(2, 2)
    host = TransactionalEMA(net, .98, on_cpu=True)
    raw = [p.detach().clone() for p in net.parameters()]

    def broken(*args):
        raise RuntimeError("injected EMA failure")

    monkeypatch.setattr(host, "_average", broken)
    host.update()
    try:
        with pytest.raises(RuntimeError, match="injected EMA failure"):
            host.swap_in()
        host.assert_raw()
        assert all(torch.equal(p, r) for p, r in zip(net.parameters(), raw))
        with pytest.raises(RuntimeError, match="injected EMA failure"):
            host.state_dict()
    finally:
        with pytest.raises(RuntimeError, match="injected EMA failure"):
            host.close()
    assert host._pool is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native CUDA device required")
def test_cuda_snapshots_survive_next_update_and_preview(dtype, monkeypatch):
    # Use a non-default training stream and deliberately let the next write
    # queue before the worker is released. The event must fence the old copy.
    stream = torch.cuda.Stream()
    net = torch.nn.Linear(512, 256, dtype=dtype, device="cuda")
    host = TransactionalEMA(net, .98, on_cpu=True)
    expected = TransactionalEMA(net, .98)
    stream.wait_stream(torch.cuda.current_stream())
    entered, release = threading.Event(), threading.Event()
    average = host._average

    def delayed(shadows, snapshots, decay):
        assert all(s.is_pinned() and s.device.type == "cpu" for s in snapshots)
        entered.set()
        if not release.wait(10):
            raise RuntimeError("test worker timed out")
        average(shadows, snapshots, decay)

    monkeypatch.setattr(host, "_average", delayed)
    try:
        with torch.no_grad(), torch.cuda.stream(stream):
            for p in net.parameters():
                p.add_(1)
            expected.update()
            host.update()
            for p in net.parameters():
                p.add_(3)
        assert entered.wait(10)
        release.set()
        stream.synchronize()
        # The GPU and CPU FP32 averaging kernels may round differently.
        for actual, want in zip(host.shadow, expected.shadow):
            torch.testing.assert_close(actual, want.cpu(), rtol=1e-6, atol=1e-6)
        raw = [p.detach().clone() for p in net.parameters()]
        host.swap_in()
        host.swap_out()
        assert all(torch.equal(a,b) for a,b in zip(raw,net.parameters()))
    finally:
        release.set()
        host.close()


def test_cpu_average_waits_for_copy_completion(monkeypatch):
    host = EMAWeights(torch.nn.Linear(2,2), .98, on_cpu=True)
    calls = []
    class Event:
        def synchronize(self):
            calls.append("copy finished")
    snapshots = [p.detach().clone() for p in host.params]
    monkeypatch.setattr(host, "_snapshots", lambda: (snapshots, [Event()]))
    monkeypatch.setattr(host, "_average", lambda *a: calls.append("averaged"))
    try:
        host.update()
        host.sync()
        assert calls == ["copy finished", "averaged"]
    finally:
        host.close()


def test_cpu_ema_saved_setting_launch_and_planner(tmp_path):
    from fizgig.families import form, launch
    from fizgig.families.registry import get
    from fizgig.web import batch_plan
    desc = get("krea2")
    dit = tmp_path / "dit.safetensors"
    dit.touch()
    model = next(m for m in desc.model_files if m.role == "dit")
    files = {model.pref_key: str(dit)}
    values = {**form.DEFAULTS, "FAMILY_EMA": "0.98 (recommended)", "FAMILY_EMA_CPU": True}
    assert "FAMILY_EMA_CPU" not in form.state(desc, values)["hidden"]
    assert form.to_preset(desc, values)["FAMILY_EMA_CPU"] is True
    assert batch_plan.run_for(desc, values, files)["ema_on_cpu"]
    inputs = form.inputs(desc, values, models=files, python="python", repo_dir=str(tmp_path),
                         image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path))
    inputs.update(DATASET_CONFIG=str(tmp_path / "dataset.toml"), LORA_OUTPUT_DIR=str(tmp_path))
    cmd = launch.train_command(desc, inputs, launch.LaunchPlan())
    assert cmd[cmd.index("--ema_device")+1] == "cpu"
    off = {**values, "FAMILY_EMA": "Off"}
    assert "FAMILY_EMA_CPU" in form.state(desc, off)["hidden"]
    assert not batch_plan.run_for(desc, off, files)["ema_on_cpu"]
    gpu = {**values, "FAMILY_EMA_CPU": False}
    assert not batch_plan.run_for(desc, gpu, files)["ema_on_cpu"]


@pytest.mark.parametrize("ema_class", [EMAWeights, TransactionalEMA])
@pytest.mark.parametrize("on_cpu", [False, True])
@pytest.mark.parametrize("problem", ["count", "shape", "broadcast", "integer", "meta", "negative_step"])
def test_invalid_ema_checkpoint_rejected_before_mutation(ema_class, on_cpu, problem):
    net = torch.nn.Linear(7, 5)
    ema = ema_class(net, .98, on_cpu=on_cpu)
    try:
        ema.update()
        before = [s.clone() for s in ema.shadow]
        n = ema.n
        state = {"n": n + 10, "shadow": [s + 1 for s in before]}
        if problem == "count":
            state["shadow"].pop()
        elif problem == "shape":
            state["shadow"][-1] = torch.ones(6)
        elif problem == "broadcast":
            state["shadow"][-1] = torch.ones(1)
        elif problem == "integer":
            state["shadow"][-1] = torch.ones_like(before[-1], dtype=torch.int64)
        elif problem == "meta":
            state["shadow"][-1] = torch.empty_like(before[-1], device="meta")
        else:
            state["n"] = -1
        with pytest.raises(ValueError, match="EMA"):
            ema.load_state_dict(state)
        assert ema.n == n
        assert all(torch.equal(a, b) for a, b in zip(ema.shadow, before))
        ema.update()
        ema.sync()
        assert ema.n == n + 1
    finally:
        ema.close()


@pytest.mark.parametrize("ema_class", [EMAWeights, TransactionalEMA])
def test_ema_cannot_load_during_preview_transaction(ema_class):
    net = torch.nn.Linear(7, 5)
    ema = ema_class(net, .98, on_cpu=True)
    try:
        saved = ema.state_dict()
        raw = [p.detach().clone() for p in net.parameters()]
        ema.swap_in()
        try:
            with pytest.raises(RuntimeError, match="raw state"):
                ema.load_state_dict(saved)
        finally:
            ema.swap_out()
        assert all(torch.equal(p, r) for p, r in zip(net.parameters(), raw))
    finally:
        ema.close()
