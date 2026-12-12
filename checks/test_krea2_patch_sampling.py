import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from fizgig.families.krea2 import KREA2
from fizgig.families.lora import FamilyLoRA
from fizgig.krea2.patch_sampling import aligned_noise, pixel_views, schedule, visit_loss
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
    for src in ids:
        group = [r for r in rows[:192] if r.source == src]
        assert sum(r.view("M") == "native" for r in group) == 2
        for arm in "CD":
            assert sum(r.view(arm) == "detail" for r in group) == 4
        assert [r.view("D") for r in sorted(group, key=lambda r: r.sigma)] == ["detail"]*4 + ["small"]*4
    assert any(r.view("C") != r.view("D") for r in rows)
    with pytest.raises(ValueError):
        list(schedule(["s", "s"], 1))


def test_field_statistics_and_geometry():
    field = torch.randn(1024, 2, 16, 16, generator=torch.Generator().manual_seed(42))
    z = aligned_noise(field, "small", (0, 0))
    assert abs(z.var().item() - 1) < .02
    assert abs((z[..., 1:] * z[..., :-1]).mean().item()) < .02
    assert abs((field[..., ::2, ::2] * z).mean().item() - .5) < .02
    assert torch.equal(aligned_noise(field, "detail", (4, 6)), field[..., 6:14, 4:12])
    with pytest.raises(ValueError):
        aligned_noise(field, "detail", (9, 0))


def test_pixel_mask_pair():
    mask = Image.new("L", (1024, 1024))
    mask.paste(255, (256, 128, 384, 256))
    img = mask.convert("RGB")
    views = list(pixel_views(img, (256, 128), mask))
    _, px, weight = views[2]
    assert np.array_equal(px, np.array(img)[128:640, 256:768])
    assert weight.sum() == 256 and weight[0, 0, :16, :16].min() == 1
    for bad in [(1, 0), (528, 0), (512, 512)]:
        with pytest.raises(ValueError):
            list(pixel_views(img, bad, mask))


@pytest.mark.parametrize("arm", ["A", "B", "D"])
def test_real_adapter_update_matches_replay(arm):
    torch.manual_seed(31)
    # Larger patches keep CPU attention small while exercising actual pilot grids.
    model = _tiny_dit(patch=8).requires_grad_(False).train()
    driver = KREA2.load_driver()
    net = FamilyLoRA(model, driver)
    net.add_trainable(2, 2, blocks={"block_0", "block_1"})
    v = next(r for r in schedule(["s"], 42) if r.dynamic_detail)
    side = 128 if arm == "A" else 64
    x = torch.randn(1, 2, side, side)
    cond = {"hidden_states": torch.randn(3, 1, 16), "attention_mask": torch.tensor([True, True, False])}
    mask = torch.rand(1, 1, side, side)
    results = []
    for method in ("standard", "global_replay"):
        m, n = copy.deepcopy((model, net))
        driver.set_options({"training_method": method})
        params = n.parameters()
        opt = MuonME(params, lr=.00045, weight_decay=.01)
        loss = visit_loss(driver, m, v, arm, x, cond, (128, 256), mask)
        if driver.global_replay:
            driver.backward_training_loss()
        else:
            loss.backward()
        assert all(p.grad is not None for p in params)
        opt.step()
        results.append((loss.detach(), torch.cat([(p - q).detach().flatten()
                                                  for p, q in zip(params, net.parameters())])))
    assert results[0][1].norm() > 0
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_preview_does_not_overwrite(tmp_path):
    Image.new("RGB", (1024, 1024)).save(tmp_path / "one.png")
    data = tmp_path / "sources.json"
    data.write_text(json.dumps([dict(image="one.png", origin=[0, 0], caption="subject")]))
    cache = tmp_path / "preview"
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/krea2_patch_pilot.py"),
           "prepare", str(data), str(cache), "--preview"]
    subprocess.run(cmd, check=True)
    assert len(json.loads((cache / "plan.json").read_text())["visits"]) == 8
    assert (cache / "0/detail.png").exists() and not (cache / "ready.json").exists()
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_pilot_continuation_and_export(tmp_path, monkeypatch):
    """Real loop and optimizer, synthetic encoders and CPU stand-ins for CUDA telemetry."""
    from types import SimpleNamespace
    from safetensors.torch import load_file
    from fizgig.families import quant
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import krea2_patch_pilot as pilot

    driver = KREA2.load_driver()
    image = tmp_path / "one.png"
    Image.new("RGB", (1024, 1024)).save(image)
    data = tmp_path / "sources.json"
    data.write_text(json.dumps([dict(image=image.name, origin=[0, 0], caption="subject")]))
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
    base = _tiny_dit(patch=8)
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
    (cache / "0/detail.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache changed"):
        run("invalid", 3)


def test_static_ratios_are_nested_for_every_source():
    from fizgig.krea2.patch_sampling import ratio_view, schedule
    for seed in (42, 977):
        visits = list(schedule(["first", "second"], seed))
        for source in ("first", "second"):
            rows = [v for v in visits if v.source == source]
            sets = [{v.epoch for v in rows if ratio_view(v, seed, arm) == "detail"}
                    for arm in ("C25", "C50", "C75", "C100")]
            assert list(map(len, sets)) == [2, 4, 6, 8]
            assert sets[0] < sets[1] < sets[2] < sets[3]
            assert sets[1] == {v.epoch for v in rows if v.view("C") == "detail"}
