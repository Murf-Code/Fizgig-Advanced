import json
from pathlib import Path
from types import SimpleNamespace

from fizgig.web import vram_calibration as cal


def test_calibration_matrix_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cal,"root",lambda:tmp_path)
    # Dataset generation is separately tested; no large fixtures needed here.
    monkeypatch.setattr(cal,"generate_dataset",lambda p:p.mkdir())
    cases, info = cal.begin([SimpleNamespace(key="krea2")],hardware={"name":"test"})
    assert len(cases) == len(cal.krea_matrix()) == 41
    assert {float(c["values"]["DATASET_MEGAPIXELS"]) for c in cases[:-1]} == {0.25, 0.5, 0.75, 1.0}
    assert all(float(c["values"]["DATASET_MEGAPIXELS"]) <= 1.0 for c in cases[:-1])
    assert cases[-1]["label"] == "mp-1.5-stress"
    assert float(cases[-1]["values"]["DATASET_MEGAPIXELS"]) == 1.5
    stress = cases[-1]["values"]
    assert cal.is_stress(stress) and not any(cal.is_stress(c["values"]) for c in cases[:-1])
    assert stress["NETWORK_DIM"] == stress["NETWORK_ALPHA"] == "16"
    assert stress["BLOCKS_SWAP"] == "26" and stress["BATCH_SIZE"] == "1"
    assert stress["OPTIMIZER_TYPE"] == "muon_me" and not stress["SAMPLE_ENABLED"]
    assert stress["FAMILY_PRECISION"] == "Refined INT4"
    assert len({c["lora"] for c in cases})==len(cases)
    assert all(c["values"]["MAX_TRAIN_EPOCHS"]=="1" and not c["values"]["SAVE_STATE"] for c in cases)
    assert info["estimate"]["high_minutes"] > info["estimate"]["low_minutes"] > 0
    one=cases[0]
    assert one["family"] == "krea2" and one["values"]["OPTIMIZER_TYPE"] == "muon_me"
    assert one["values"]["SAMPLE_ENABLED"] and one["values"]["SAMPLE_AT_FIRST"]
    assert one["values"]["SAMPLE_EVERY_N_EPOCHS"] == "1" and one["values"]["SAMPLE_SEED"] == "1234"
    assert not any(c["values"]["SAMPLE_AT_FIRST"] for c in cases[1:])
    assert cal.is_case(one["values"])
    assert not cal.is_case({**one["values"],"LORA_NAME":"someone-else"})
    path=tmp_path/"trainer.log"
    path.write_text('INFO [calibration-json] {"event":"plan","total_gb":12.3}\n')
    cal.result(one["values"],"failed",reason="OOM",log_path=path,stats={"device_peak_bytes":123})
    cal.result(cases[1]["values"],"not_started",reason="missing model")
    report=json.loads(Path(info["report"]).read_text())
    assert report["cases"][0]["observations"]==[{"event":"plan","total_gb":12.3}]
    assert cal.summary()["done"]==2
    assert "OOM" in Path(info["log"]).read_text()
    assert "missing model" in Path(info["log"]).read_text()
    cal.result(one["values"],"finished")  # terminal evidence must not be overwritten
    assert cal.summary()["counts"]["failed"]==1


def test_generated_dataset_has_balanced_aspects(tmp_path):
    from PIL import Image
    folder=tmp_path/"dataset"
    cal.generate_dataset(folder)
    shapes={}
    for p in folder.glob("*.png"):
        with Image.open(p) as image:
            shapes[image.size]=shapes.get(image.size,0)+1
        assert p.with_suffix(".txt").is_file()
    assert shapes == {(1280,1280):8, (1600,1120):8, (1120,1600):8}
    assert all(w*h >= 1_500_000 for w,h in shapes)


def test_reconcile_interrupted_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(cal,"root",lambda:tmp_path)
    monkeypatch.setattr(cal,"generate_dataset",lambda p:p.mkdir())
    cases, info = cal.begin([SimpleNamespace(key="krea2")])
    pending = cases[1:]
    cal.reconcile([{"values":c["values"]} for c in pending])
    assert cal.summary()["counts"]["interrupted"]==1
    cal.result(cases[1]["values"],"removed",reason="user removed")
    assert cal.summary()["done"]==2


def test_queue_skips_benchmark_start_failure_but_holds_normal_queue(tmp_path, monkeypatch):
    from fizgig.web import queue
    monkeypatch.setattr(cal,"root",lambda:tmp_path)
    monkeypatch.setattr(cal,"generate_dataset",lambda p:p.mkdir())
    monkeypatch.setattr(queue,"QUEUE_FILE",str(tmp_path/"queue.json"))
    monkeypatch.setattr(queue,"_q",{"items":[],"held":False,"reason":"","waiting":"",
                                  "timer":None,"for_pause":False,"failed":[],"batch":False})
    monkeypatch.setattr(queue,"schedule",lambda delay, starter:None)
    cases,_=cal.begin([SimpleNamespace(key="krea2")])
    queue.add_calibration(cases[:2])
    queue.release(lambda item:(False,"model unavailable"))
    assert len(queue.status()["items"])==1
    assert cal.summary()["counts"]["not_started"]==1
    assert not queue.status()["held"]
    queue.remove(queue.status()["items"][0]["id"])
    assert cal.summary()["counts"]["removed"]==1
    queue.add("krea2",{},str(tmp_path),"normal",str(tmp_path))
    queue.start_next(lambda item:(False,"model unavailable"))
    assert queue.status()["held"] and len(queue.status()["items"])==1


def test_stress_pressure_is_reported_without_admission_guard():
    g=cal.GIB
    assert not hasattr(cal, "stress_plan_issue")
    assert cal.stress_pressure_reason(11*g,12*g) is None
    assert cal.stress_pressure_reason(int(11.6*g),12*g)
    assert cal.stress_pressure_reason(int(11.3*g),12*g,2*g,1*g)
    assert cal.stress_pressure_reason(10*g,12*g,3*g,0) is None
    assert cal.stress_pressure_reason(int(11.3*g),12*g,2*g,None) is None
    assert cal.stress_pressure_reason(0,0) is None


def test_first_case_samples_and_prioritizes_krea2(tmp_path, monkeypatch):
    monkeypatch.setattr(cal,"root",lambda:tmp_path)
    monkeypatch.setattr(cal,"generate_dataset",lambda p:p.mkdir())
    other=SimpleNamespace(key="sdxl",precisions=["bf16"],precision_labels={})
    cases,_=cal.begin([other,SimpleNamespace(key="krea2")])
    assert cases[0]["family"] == "krea2"
    assert cases[0]["values"]["SAMPLE_AT_FIRST"]
    assert [c["family"] for c in cases[-2:]] == ["sdxl","sdxl"]
    assert sum(bool(c["values"]["SAMPLE_AT_FIRST"]) for c in cases) == 1
    cases,_=cal.begin([other])
    assert cases[0]["values"]["SAMPLE_AT_FIRST"] and not cases[1]["values"]["SAMPLE_AT_FIRST"]


def test_stress_calibration_does_not_cap_or_terminate_training():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    trainer = (root / "src/fizgig/families/train.py").read_text(encoding="utf-8")
    server = (root / "src/fizgig/web/server.py").read_text(encoding="utf-8")
    assert "FIZGIG_VRAM_STRESS_GUARD" not in trainer
    assert 'env["FIZGIG_VRAM_STRESS_GUARD"] = "1"' not in server
    block = server.split("# Calibration pressure is diagnostic",1)[1].split("mine = ",1)[0]
    assert "logger.warning" in block
    assert ".terminate(" not in block and ".kill(" not in block
