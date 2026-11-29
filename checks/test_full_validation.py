from fizgig.web import full_validation as f, geometry_benchmark as g


def test_full_queue():
    arms = g.full_validation_settings("test", "out")
    from fizgig.web import memory_benchmark as m
    assert len(arms) == 32
    assert len({a["__geometry_compare"] for a in arms}) == 32
    assert len(g.highres_settings("test", "out", 26)) == 6
    assert sum(int(a["MAX_TRAIN_EPOCHS"]) for a in arms[2:]) == 120
    by_case = {a["__geometry_compare"]: a for a in arms}
    for case, family in m.ME_HIGHRES_CASES.items():
        a = by_case[case]
        opt, lr, args, _ = m.quality_recipe(case)
        assert (a["OPTIMIZER_TYPE"], a["LEARNING_RATE"], a["OPTIMIZER_ARGS"]) == (opt, lr, args)
        pre = by_case[m.highres_arm(case, "preflight")]
        assert pre["OPTIMIZER_ARGS"] == args and pre["NETWORK_DIM"] == a["NETWORK_DIM"]
        assert pre["MAX_TRAIN_EPOCHS"] == "2"
        if m.HIGHRES_CASES[case][2] == "combined":
            assert by_case[m.quality_control(case)]["OPTIMIZER_ARGS"] == args
    assert m.quality_state_ok("hires-soap-compact-r16-control26", dict(optimizer_state=4, state_by_dtype={"torch.float32":4, "torch.int64":8}))
    assert not m.quality_state_ok("hires-polora-me-r16-control26", dict(optimizer_state=4, state_by_dtype={"torch.float32":4, "torch.int64":8}))
    assert [a["__geometry_compare"] for a in arms[:2]] == list(f.CASES)
    assert all(a["__geometry_full_validation"] is True and a["BLOCKS_SWAP"]=="26"
               and a["__geometry_park_vae"] is True for a in arms)


def test_prerequisites_fail_closed():
    runs = {}
    assert f.prerequisite(runs, "hires-r16-preflight26")
    for case in f.CASES:
        ev = dict(version=1,case=case,device="cuda",gpu="test",checks=dict.fromkeys(f.CHECKS[case],True),
                  memory=dict(resident_bytes=10,parked_bytes=0,resident_decode_peak=20,parked_decode_peak=20))
        runs[case] = dict(status="finished",full_validation=ev)
        assert f.verify(case,ev) is None
    assert f.prerequisite(runs,"hires-r16-preflight26") is None
    runs[f.CASES[1]]["full_validation"]["checks"]["same_latent_float"] = False
    assert f.prerequisite(runs,"hires-r16-preflight26")


def test_diagnostic_report_evidence(tmp_path):
    import json
    from fizgig.web import geometry_report as r
    configs = g.full_validation_settings("g", str(tmp_path))
    root = tmp_path / "g"
    r.create(root, "dataset", configs)
    case = f.CASES[0]
    ev = dict(version=1, case=case, device="cuda", gpu="test", checks=dict.fromkeys(f.CHECKS[case], True))
    log = tmp_path / "diag.log"
    log.write_text("[geometry-full-validation] " + json.dumps(ev), encoding="utf-8")
    r.update(root/case, case, "finished", log_path=log)
    report = json.loads((root/r.REPORT).read_text(encoding="utf-8"))
    assert report["runs"][0]["status"] == "finished"
    assert report["runs"][0]["full_validation"] == ev
    assert report["runs"][2]["settings"]["__geometry_full_validation"] is True


def test_me_preflight_cannot_borrow_muon_evidence():
    from fizgig.web import memory_benchmark as m
    case = "hires-polora-me-r16-combined26"
    runs = {"hires-r16-preflight26": {"status": "finished"}}
    assert "hires-polora-me-r16-preflight26" in m.highres_gate(case, runs)
    assert m.quality_control(case) == "hires-polora-me-r16-control26"


def test_actual_nested_optimizer_state():
    import torch
    from fizgig.training.epoch_safety import optimizer_stamp, optimizer_tensor_state
    from fizgig.training.memory_telemetry import optimizer_inventory
    from fizgig.training.polora import Polora
    a = torch.nn.Parameter(torch.ones(2, 4))
    b = torch.nn.Parameter(torch.ones(5, 2))
    opt = Polora(pairs=[(a, b)], compile=False)
    assert optimizer_inventory(opt)["optimizer_state"] > 0
    before = optimizer_stamp(opt)
    opt.pair_state[0]["M_A"].add_(1)
    assert optimizer_stamp(opt) != before
    opt2 = torch.optim.SGD([a], lr=0.01)
    opt2.state[a]["nested"] = [(torch.ones(2), torch.ones(3))]
    assert len(list(optimizer_tensor_state(opt2))) == 2
