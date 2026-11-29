import json
from pathlib import Path
import zipfile

from fizgig.web import littlebit_benchmark as bench


def test_precision_order_and_failure_report(tmp_path):
    root=tmp_path/"pilot"
    configs=bench.settings(root,precision_retest=True)
    assert [v["__littlebit_case"] for v in configs]==list(bench.PRECISION_CASES)
    bench.create(root,str(tmp_path),configs)
    assert not bench.precision_queue_problem(configs[0])
    assert "stock to finish first" in bench.precision_queue_problem(configs[1])
    # Order gate test: simulate already validated predecessor reports.
    report=root/"littlebit-report.json"
    data=json.loads(report.read_text(encoding="utf-8"))
    for v in configs[:2]:
        data["cases"][v["__littlebit_case"]]["status"]="finished"
    bench.atomic_json(report,data)
    assert not bench.precision_queue_problem(configs[2])
    assert "q4-had to finish first" in bench.precision_queue_problem(configs[3])
    log=tmp_path/"error.log"
    log.write_text("simulated failure before output folder exists",encoding="utf-8")
    bench.update(configs[2],"failed",log)
    assert "current status: failed" in bench.precision_queue_problem(configs[3])
    assert "already started or ended" in bench.precision_queue_problem(configs[2])
    with zipfile.ZipFile(root/"littlebit-partial-results.zip") as z:
        assert z.testzip() is None
        assert "q4-had/run.log" in z.namelist()
        data=json.loads(z.read("littlebit-report.json"))
        assert data["cases"]["q4-had"]["status"]=="failed"
        assert data["cases"]["q4-had-fp32"]["status"]=="queued"
    assert not (root/"littlebit-results.zip").exists()


def test_nominal_completion_without_evidence_is_failure(tmp_path):
    root=tmp_path/"pilot"
    configs=bench.settings(root,precision_retest=True)
    bench.create(root,str(tmp_path),configs)
    assert bench.update(configs[0],"finished")=="failed"
    data=json.loads((root/"littlebit-report.json").read_text(encoding="utf-8"))
    assert "worker" in data["cases"]["stock"]["completion_error"]
    assert "current status: failed" in bench.precision_queue_problem(configs[1])


def test_complete_evidence_and_pair_archive_identity():
    group=[{"lr":.00025,"ns_steps":5}]
    def fit(mode):
        return {"status":"finished","selected_swaps":22,"attempts":[{"status":"finished",
            "worker":{"status":"finished","muon_precision":mode,"optimizer_groups":group}}]}
    trace={"completed_updates":1,"initial_sha256":"init","steps":[{"input_sha256":"input"}]}
    shared={k:{"archive_sha256":k} for k in ("q4-had","lb1-r512","lb2-r512")}
    stock={"preparation":{"status":"stock_verified","raw_sha256":"raw","holdout_sha256":"hold","shared_archives":shared},
           "fit":fit("native"),"trace":trace,"cuda_equivalence":{"status":"passed","arms":{str(i):{} for i in range(6)}}}
    cases={"stock":stock}
    assert not bench.precision_completion_problem("stock",stock,cases)
    for case in bench.PRECISION_CASES[1:]:
        base=case.removesuffix("-fp32")
        candidate={"preparation":{"status":"native_control" if base=="stock" else "ready","raw_sha256":"raw",
                                 "holdout_sha256":"hold","archive_sha256":base},
                   "fit":fit("fp32" if case.endswith("-fp32") else "native"),"trace":trace,
                   "transfer":{"completed_updates":1,"source_sha256":"raw","deployment":"int8","split":"development"}}
        assert not bench.precision_completion_problem(case,candidate,cases)
        if base!="stock":
            candidate["preparation"]["archive_sha256"]="wrong"
            assert "archive" in bench.precision_completion_problem(case,candidate,cases)
