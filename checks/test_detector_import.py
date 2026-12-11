"""Offline conversion and registration regression checks."""
from pathlib import Path

import pytest
from fizgig.dataset import detector_import as d


def test_targets():
    assert d.settings_for({"type":"face"}, "a.onnx") == {"yolo_model":"a.onnx"}
    assert d.settings_for({"type":"builtin","key":"watermark"}, "a.onnx") == {
        "detectors":{"watermark":"a.onnx"}, "detector_on":{"watermark":True}}
    assert d.settings_for({"type":"custom","kind":"watermark"}, "a.onnx", "signature") == {
        "detector_add":{"path":"a.onnx","label":"signature","kind":"watermark"}}
    with pytest.raises(ValueError):
        d.settings_for({"type":"builtin","key":"arbitrary"}, "a.onnx")


def test_preserves_original_and_registers_only_valid_output(monkeypatch,tmp_path):
    source=tmp_path/"signature.pt"
    source.write_bytes(b"original")
    adjacent=source.with_suffix(".onnx")
    adjacent.write_bytes(b"previous")
    monkeypatch.setattr(d.detectors,"models_dir",lambda: str(tmp_path/"models"))
    def fake_convert(key,pt,out,tmp):
        assert key=="custom" and pt != source and pt.read_bytes()==b"original"
        out.write_bytes(b"converted")
    monkeypatch.setattr(d.watermark_install,"_convert",fake_convert)
    monkeypatch.setattr(d.detectors,"usable",lambda p: Path(p).read_bytes()==b"converted")
    registered=[]
    target={"type":"builtin","key":"watermark"}
    p=d.convert(source,target,registered.append)
    assert p.read_bytes()==b"converted"
    assert registered==[d.settings_for(target,p)]
    renamed=tmp_path/"renamed.pt"
    renamed.write_bytes(b"original")
    assert d.convert(renamed,target,registered.append)==p
    assert len(list(p.parent.glob("*.onnx")))==1
    assert source.read_bytes()==b"original" and adjacent.read_bytes()==b"previous"
    def reject(*args):
        raise ValueError("registration failure")
    with pytest.raises(ValueError):
        d.convert(source,target,reject)
    assert list(p.parent.glob("*.onnx"))==[p]
    assert not list(p.parent.glob(".detector-convert-*"))


def test_failed_conversion_never_registers(monkeypatch,tmp_path):
    p=tmp_path/"bad.pt"
    p.write_bytes(b"bad")
    monkeypatch.setattr(d.detectors,"models_dir",lambda: str(tmp_path/"models"))
    def fail(*args):
        raise d.watermark_install.InstallError("bad detector")
    monkeypatch.setattr(d.watermark_install,"_convert",fail)
    registered=[]
    with pytest.raises(d.watermark_install.InstallError):
        d.convert(p,{"type":"face"},registered.append)
    assert not registered
    assert p.read_bytes()==b"bad"
    assert not list((tmp_path/"models").rglob("*.onnx"))


def test_invalid_input_rejected_before_conversion(tmp_path):
    p=tmp_path/"model.onnx"
    p.write_bytes(b"x")
    with pytest.raises(ValueError):
        d.start(p,{"type":"face"},lambda x: None)


def test_ui_wiring():
    js=(Path(__file__).resolve().parents[1]/"src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    local=js[js.index("const detectorPt ="):js.index("async function faceSettingsSave(")]
    assert '"/api/prep/detector_import"' in local
    assert 'type:"builtin"' in local and 'type:"custom"' in local
    assert 'confirm(' not in local and 'confirmed:' not in local
    assert 'accept:detectorAccept(),detector:true' in js
    assert 'detectorImport(p,{type:"face"}' in js


def test_pt_upload_is_single_file_only():
    # Evaluate the actual extension policy without starting the web server.
    import ast
    root=Path(__file__).resolve().parents[1]
    tree=ast.parse((root/"src/fizgig/web/server.py").read_text(encoding="utf-8"))
    policy={"MEDIA":{".png",".jpg",".gif",".webm"}}
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in
                ("UPLOAD_EXTS","UPLOAD_FILE_EXTS") for t in node.targets):
            exec(compile(ast.Module(body=[node],type_ignores=[]),"<upload policy>","exec"),policy)
    assert ".pt" in policy["UPLOAD_FILE_EXTS"]
    assert ".onnx" in policy["UPLOAD_FILE_EXTS"]
    assert ".pt" not in policy["UPLOAD_EXTS"]


def test_watermark_readiness_requires_usable_model(monkeypatch):
    w=d.watermark_install
    monkeypatch.setattr(d.detectors,"info",lambda:[{"key":"watermark","kind":"watermark",
        "label":"Watermark","installed":True,"on":True,"custom":False,"page":""}])
    monkeypatch.setattr(d.detectors,"model_path",lambda key:"broken.onnx")
    monkeypatch.setattr(d.detectors,"usable",lambda path:False)
    assert not w.info()["ready"]
    assert not w.info()["models"][0]["usable"]
    monkeypatch.setattr(d.detectors,"usable",lambda path:True)
    assert w.info()["ready"]


def test_validation_cache_tracks_replacement(monkeypatch,tmp_path):
    p=tmp_path/"model.onnx"
    p.write_bytes(b"old")
    calls=[]
    def load(key,path,**kw):
        calls.append(Path(path).read_bytes())
        return object() if calls[-1]==b"old" else None
    monkeypatch.setattr(d.detectors,"load",load)
    assert d.detectors.usable(str(p))
    assert d.detectors.usable(str(p))
    replacement=tmp_path/"new.onnx"
    replacement.write_bytes(b"new")
    replacement.replace(p)
    assert not d.detectors.usable(str(p))
    assert calls==[b"old",b"new"]


def test_detector_jobs_are_mutually_exclusive(monkeypatch, tmp_path):
    w = d.watermark_install
    source = tmp_path / "source.pt"
    source.write_bytes(b"model")
    monkeypatch.setattr(w, "_state", {"state": "running"})
    with pytest.raises(ValueError, match="watermark detector installation"):
        d.start(source, {"type": "face"}, lambda _: None)
    monkeypatch.setattr(w, "_state", {"state": "idle"})
    monkeypatch.setattr(d, "_state", {"state": "running"})
    monkeypatch.setattr(w.detectors, "model_path", lambda _: "")
    with pytest.raises(ValueError, match="detector conversion"):
        w.start("", True, lambda *args: None)
    assert w.status()["state"] == "idle"


def test_custom_detector_destination_and_explicit_success():
    js = (Path(__file__).resolve().parents[1]/"src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    assert 'value: "", text: "Choose detector type…"' in js
    assert 'if(!kind){$("prepFaceMsg").textContent="Choose Body parts or Watermarks first.";return false;}' in js
    assert "customPicker.disabled=disabled" in js
    assert 'say(ok===true?"Detector ready."' in js


def test_conversion_status_keeps_stage_history(monkeypatch):
    from fizgig.dataset import detector_import as d, watermark_install as w
    for module, update in ((d, d._set), (w, w._progress)):
        monkeypatch.setattr(module, "_state", {"state": "running", "message": "Preparing", "history": ["Preparing"]})
        update(message="Exporting")
        update(message="Exporting")
        update(state="done", message="Registered")
        snapshot = module.status()
        assert snapshot["history"] == ["Preparing", "Exporting", "Registered"]
        snapshot["history"].clear()
        assert module.status()["history"] == ["Preparing", "Exporting", "Registered"]


def test_custom_detector_upload_uses_captured_destination():
    js = (Path(__file__).resolve().parents[1]/"src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    custom = js.split("const captureCustom = ", 1)[1].split("async function faceSettingsSave", 1)[0]
    assert "const kind=destination.kind;" in custom
    assert "const label=destination.label" in custom
    assert "captureDestination:captureCustom" in custom
    assert "addModel(p,undefined,destination)" in custom
    upload = js.split("function uploadButton(", 1)[1].split("let wired = false", 1)[0]
    assert upload.index("const destination = r.captureDestination?.()") < upload.index("await uploadResumable(")
    assert "await set(res.data.path,original,destination)" in upload
