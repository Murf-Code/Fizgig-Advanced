import copy
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from fizgig.families.krea2 import KREA2
from fizgig.families.lora import FamilyLoRA
from fizgig.krea2.tread_sampling import schedule, visit_loss
from fizgig.training.muon_me import MuonME
from test_krea2_global_replay import _tiny_dit


def test_matched_schedule_and_cursor():
    ids = [str(i) for i in range(24)]
    rng = torch.get_rng_state()
    rows = list(schedule(ids, 42, 2))
    assert len(rows) == 384 and torch.equal(rng, torch.get_rng_state())
    assert rows[79:] == list(schedule(reversed(ids), 42, 2))[79:]
    assert rows[:192] == list(schedule(ids, 42))
    assert len({r.noise_seed for r in rows}) == 384
    for i in range(16):
        assert sorted(r.source for r in rows if r.epoch == i) == sorted(ids)
    for row in rows[:2]:
        a, b, c, d, e = [row.route(arm, 4096, 28) for arm in "ABCDE"]
        assert a is None and len(b.keep) == 3072 and len(d.keep) == 1024
        assert set(d.keep) < set(c.keep) < set(b.keep)
        assert len(c.keep) == 2048 and c.keep == e.keep
        assert (b.start, b.end) == (7, 21) and (e.start, e.end) == (3, 25)
    with pytest.raises(ValueError):
        list(schedule(["s", "s"], 1))


@pytest.mark.parametrize("arm", list("ABCDE"))
def test_real_adapter_update_matches_replay(arm):
    torch.manual_seed(31)
    model = _tiny_dit(layers=8, patch=2).requires_grad_(False).train()
    driver = KREA2.load_driver()
    net = FamilyLoRA(model, driver)
    net.add_trainable(2, 2, blocks={f"block_{i}" for i in range(8)})
    v = next(schedule(["s"], 42, tokens=320))
    x = torch.randn(1, 2, 32, 40)
    route = v.route(arm, 320, 8)
    cond = {"hidden_states": torch.randn(3, 1, 16), "attention_mask": torch.tensor([True, True, False])}
    mask = torch.rand(1, 1, 32, 40)
    results = []
    for method in ("standard", "global_replay"):
        m, n = copy.deepcopy((model, net))
        driver.set_options({"training_method": method})
        if driver.global_replay:
            driver.enable_block_swap(m, 2, "cpu", supports_backward=True, send_only=True)
        else:
            driver.enable_gradient_checkpointing(m, True)
        params = n.parameters()
        opt = MuonME(params, lr=.00045, weight_decay=.01)
        loss = visit_loss(driver, m, v, route, x, cond, mask)
        if driver.global_replay:
            if route:
                pending = driver._pending_block_local
                assert pending["routing"].route == route
                active = pending["routing"].indices.numel()
                assert pending["block_inputs"][route.start].shape[1] == 256*((active+255)//256)
                assert pending["block_inputs"][route.end].shape[1] == 512
            driver.backward_training_loss()
            assert driver._pending_block_local is None
        else:
            loss.backward()
        assert all(p.grad is not None for p in params)
        gradients = torch.cat([p.grad.flatten() for p in params])
        opt.step()
        results.append((loss.detach(), gradients, torch.cat([(p - q).detach().flatten()
                                                             for p, q in zip(params, net.parameters())])))
    assert results[0][2].norm() > 0
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_preview_does_not_overwrite(tmp_path):
    Image.new("RGB", (128, 128)).save(tmp_path / "one.png")
    data = tmp_path / "sources.json"
    data.write_text(json.dumps([dict(image="one.png", caption="subject")]))
    cache = tmp_path / "preview"
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/krea2_tread_pilot.py"),
           "prepare", str(data), str(cache), "--preview"]
    subprocess.run(cmd, check=True)
    assert len(json.loads((cache / "plan.json").read_text())["visits"]) == 8
    assert (cache / "0/native.png").exists() and not (cache / "ready.json").exists()
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_pilot_continuation_and_export(tmp_path, monkeypatch):
    """Real loop and optimizer, synthetic encoders and CPU stand-ins for CUDA telemetry."""
    from types import SimpleNamespace
    from safetensors.torch import load_file
    from fizgig.families import quant
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import krea2_tread_pilot as pilot

    driver = KREA2.load_driver()
    image = tmp_path / "one.png"
    Image.new("RGB", (128, 128)).save(image)
    data = tmp_path / "sources.json"
    data.write_text(json.dumps([dict(image=image.name, caption="subject")]))
    cache = tmp_path / "cache"
    monkeypatch.setattr(driver, "load_vae", lambda *a: None)
    monkeypatch.setattr(driver, "encode_images", lambda _, images: [torch.randn(2, len(images[0])//8,
                                                                                 len(images[0])//8)])
    monkeypatch.setattr(driver, "load_text_encoder", lambda *a: None)
    monkeypatch.setattr(driver, "unload_text_encoder", lambda *a: None)
    monkeypatch.setattr(driver, "encode_text", lambda *a: [dict(hidden_states=torch.randn(3, 1, 16),
                                                               attention_mask=torch.ones(3, dtype=torch.bool))])
    pilot.prepare(SimpleNamespace(sources=data, cache=cache, seed=42, cycles=1, preview=False,
                                  vae=image, encoder=image), driver)
    base = _tiny_dit(layers=4, patch=2)
    monkeypatch.setattr(quant, "load_base", lambda *a, **kw: (copy.deepcopy(base), 0))

    class CpuTorch:
        cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                               get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state,
                               max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0,
                               Event=lambda **kw: SimpleNamespace(record=lambda: None, elapsed_time=lambda _: 0))

        def device(self, _):
            return torch.device("cpu")

        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(pilot, "torch", CpuTorch())

    def run(name, steps, resume=None):
        out = tmp_path / name
        args = SimpleNamespace(cache=cache, steps=steps, output=out, dit=image, arm="D", rank=2,
                               lr=.00045, swap=0, method="global_replay", resume=resume)
        pilot.train(args, driver)
        return out

    whole = run("whole", 3)
    first = run("first", 1)
    resumed = run("resumed", 3, first / "resume.pt")
    a, b = [load_file(str(folder / "step-3.safetensors")) for folder in (whole, resumed)]
    assert a and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    a, b = [torch.load(folder / "resume.pt", weights_only=True)["weights"] for folder in (whole, resumed)]
    assert all(torch.equal(a[k], b[k]) for k in a)
    state = torch.load(first / "resume.pt", weights_only=True)
    state["routes"][1]["keep"] = ()
    torch.save(state, first / "modified.pt")
    with pytest.raises(ValueError, match="route indices"):
        run("mismatch", 3, first / "modified.pt")
    (cache / "0/native.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache changed"):
        run("invalid", 3)
