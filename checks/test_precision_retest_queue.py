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
    for v in configs[:2]:
        bench.update(v,"finished")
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
