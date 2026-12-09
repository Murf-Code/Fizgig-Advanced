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
    assert {k:v for k,v in cal.krea_matrix()[-1][1].items() if k != "DATASET_MEGAPIXELS"} == {k:v for k,v in cal.krea_matrix()[0][1].items() if k != "DATASET_MEGAPIXELS"}
    assert len({c["lora"] for c in cases})==len(cases)
    assert all(c["values"]["MAX_TRAIN_EPOCHS"]=="1" and not c["values"]["SAVE_STATE"] for c in cases)
    assert info["estimate"]["high_minutes"] > info["estimate"]["low_minutes"] > 0
    one=cases[0]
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
