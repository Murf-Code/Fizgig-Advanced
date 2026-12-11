"""Studio compact export (#411), opt-in QR/SVD as opposed to exact concatenation."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file, load_file

from fizgig.families import lora as L


def pair(a, b):
    return (SimpleNamespace(weight=a), SimpleNamespace(weight=b))


def net(adapters, scales):
    n = object.__new__(L.FamilyLoRA)
    n.wrapped = {"m": SimpleNamespace(adapters=adapters, scales=scales)}
    n._keys = lambda _: ("A", "B", "alpha")
    n._frozen = {"primary": {"alpha_rank": {"m": 1}}}
    return n


def delta(sd):
    return sd["B"].float() @ sd["A"].float()


def test_default_export_unchanged_compact_only_when_requested():
    torch.manual_seed(1)
    a, b = torch.randn(8, 71), torch.randn(64, 8)
    names = [f"epoch{i}" for i in range(5)]
    n = net({k: pair(a, b) for k in names}, dict.fromkeys(names, .2))
    exact, ranks = n.bake(names, dtype=torch.float32)
    assert ranks == {"m": 40}
    assert torch.equal(exact["A"], torch.cat([a] * 5))
    assert torch.equal(exact["B"], torch.cat([.2 * b] * 5, dim=1))
    report = {}
    compact, ranks = n.bake(names, dtype=torch.float32, compact_groups=[names], compact_report=report)
    assert ranks == {"m": 8} and compact["alpha"].item() == 8
    assert report == {"groups": 1, "from_max": 40, "to_max": 8, "min_energy": pytest.approx(1.)}
    torch.testing.assert_close(delta(compact), b @ a, atol=5e-5, rtol=1e-4)


def test_retention_drives_rank_for_unrelated_mix_and_donor_stays_separate():
    # A constructed spectrum with four meaningful directions but a largest source rank of only 2.
    basis = torch.eye(12)
    ads = {f"src{i}": pair(basis[2*i:2*i+2], basis[:, 2*i:2*i+2] * scale)
           for i, scale in enumerate((1., 1., .01))}
    ads["donor"] = pair(basis[6:7], basis[:, 6:7])
    scales = {"src0": 1., "src1": -.5, "src2": .5, "donor": .25}
    n = net(ads, scales)
    exact, _ = n.bake(ads, dtype=torch.float32)
    report = {}
    compact, ranks = n.bake(ads, dtype=torch.float32, compact_groups=[["src0", "src1", "src2"], ["donor"]],
                            compact_report=report)
    assert report["from_max"] == 6 and report["to_max"] == 4 and ranks["m"] == 5
    assert report["min_energy"] >= .999
    assert torch.equal(compact["A"][-1:], basis[6:7])
    assert torch.equal(compact["B"][:, -1:], basis[:, 6:7] * .25)
    assert (delta(exact) - delta(compact)).square().sum() / delta(exact).square().sum() < .001


def test_pointwise_conv_compacts_nonpointwise_and_lycoris_preserve_existing_export():
    torch.manual_seed(4)
    a, b = torch.randn(3, 4, 3, 3), torch.randn(10, 3, 1, 1)
    adapted = L._compact_mix([a, a], [b / 2, b / 2])
    A, B, k = adapted
    assert A.shape == (3, 4, 3, 3) and B.shape == (10, 3, 1, 1) and k > .999
    torch.testing.assert_close(B.reshape(10, 3) @ A.reshape(3, -1), b.reshape(10, 3) @ a.reshape(3, -1),
                               atol=1e-5, rtol=1e-4)
    assert L._compact_mix([a, a], [b.expand(10, 3, 3, 3)] * 2) is None
    n = net({"x": pair(a, b), "y": pair(a, b.expand(10, 3, 3, 3))}, {"x": 0, "y": 1})
    ref, _ = n.bake(["x", "y"])
    actual, _ = n.bake(["x", "y"], compact_groups=[["x", "y"]], compact_report={})
    assert all(torch.equal(ref[key], actual[key]) for key in ref)
    ads = {"x": pair(a.flatten(1), b.flatten(1)), "y": pair(a.flatten(1), b.flatten(1))}
    n = net({**ads, "lokr": L.LoKR(36, 10, w1=torch.ones(2, 2), w2=torch.ones(5, 18))},
            {"x": .5, "y": .5, "lokr": .5})
    ref, _ = n.bake(["x", "y", "lokr"])
    report = {}
    actual, _ = n.bake(["x", "y", "lokr"], compact_groups=[["x", "y"]], compact_report=report)
    assert report == {} and all(torch.equal(ref[key], actual[key]) for key in ref)


def test_workspace_mixes_export_report_and_restore_state(tmp_path):
    from fizgig.families.workbench import WorkbenchEngine, PRIMARY

    torch.manual_seed(7)
    a, b = torch.randn(2, 12), torch.randn(9, 2)
    primary = tmp_path / "src.safetensors"
    save_file({"unused": torch.ones(1)}, str(primary))
    state = SimpleNamespace(blocks={}, primary_scale=.6, copy=lambda: SimpleNamespace(),
                            to_json=lambda: {"fixture": True})
    calls = []
    n = net({"one": pair(a, b), "two": pair(a, b)}, {"one": .5, "two": .5})
    eng = SimpleNamespace(net=n, primary_path=str(primary), donor_path=None, primary_block_ids=set(),
                          desc=SimpleNamespace(lora=SimpleNamespace(save_fused=False)),
                          driver=SimpleNamespace(block_of=lambda _: "block"),
                          apply_state=calls.append, _sync_epochs=lambda: None, blend_record=lambda _: None,
                          _role_names=lambda role: [("one", .5), ("two", .5)] if role == PRIMARY else [])
    exact, compact = tmp_path / "exact.safetensors", tmp_path / "compact.safetensors"
    s0 = WorkbenchEngine.save_repaired(eng, str(exact), state, include_donor=False)
    s1 = WorkbenchEngine.save_repaired(eng, str(compact), state, include_donor=False, compact_mix=True)
    assert "mix_rank" not in s0 and s1["mix_rank"]["min_energy"] == pytest.approx(1.)
    assert s0["use_at"] == s1["use_at"] == .6 and calls[-1] is state
    assert load_file(exact)["A"].shape[0] == 4 and load_file(compact)["A"].shape[0] == 2
    with safe_open(compact, framework="pt") as f:
        assert "ss_repair_studio_compact_mix" in f.metadata()


def test_server_worker_command_keeps_compaction_opt_in(monkeypatch):
    from fizgig.web import studio
    sent = []
    monkeypatch.setattr(studio, "_send", sent.append)
    monkeypatch.setattr(studio, "_S", dict(studio._S))
    studio.save("out.safetensors", {}, False)
    studio.save("out.safetensors", {}, True, compact_mix=True)
    assert sent[0]["compact_mix"] is False and sent[1]["compact_mix"] is True
    assert sent[0]["n"] < sent[1]["n"]
