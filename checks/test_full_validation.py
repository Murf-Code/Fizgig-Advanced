from fizgig.web import full_validation as f, geometry_benchmark as g


def test_full_queue():
    arms = g.full_validation_settings("test", "out")
    assert len(arms) == 8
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
