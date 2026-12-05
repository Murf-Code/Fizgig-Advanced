"""Offline checks for the automatic watermark installer (no Civitai access or pickle execution)."""
import hashlib
from pathlib import Path
import threading

import pytest
from fizgig.dataset import watermark_install as w


def meta(key="watermark"):
    model, version = w.VERSIONS[key]
    return {"id": version, "modelId": model, "files": [
        {"type": "Model", "name": "model.pt", "primary": True,
         "hashes": {"SHA256": hashlib.sha256(b"trusted fake").hexdigest()},
         "pickleScanResult": "Success", "virusScanResult": "Success",
         "downloadUrl": f"https://civitai.com/api/download/models/{version}"}]}


def test_exact_version_and_file_validation():
    m = meta()
    assert w._file(m, "watermark")[0].endswith("/350000")
    with pytest.raises(ValueError):
        w._file(m, "nsfw_watermark")
    for field, value in (("pickleScanResult", "Pending"), ("virusScanResult", None),
                         ("hashes", {}), ("downloadUrl", "https://example.com/api/download/models/350000"),
                         ("downloadUrl", "http://civitai.com/api/download/models/350000")):
        m = meta()
        m["files"][0][field] = value
        with pytest.raises(ValueError):
            w._file(m, "watermark")


class Response:
    def __init__(self, body=b"", json_data=None, redirect=None):
        self.body, self.data = body, json_data
        self.headers = {"Location": redirect} if redirect else {"Content-Length": str(len(body))}
        self.is_redirect = bool(redirect)
        self.status_code = 302 if redirect else 200

    def close(self): pass
    def __enter__(self): return self
    def __exit__(self, *args): self.close()
    def json(self): return self.data
    def iter_content(self, _): yield self.body


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        return next(self.responses)


def test_token_not_sent_to_cdn_and_download_hash(tmp_path):
    f = tmp_path / "x.pt"
    s = Session([Response(json_data=meta()), Response(redirect="https://b2.civitai.com/file/model"),
                 Response(body=b"trusted fake")])
    w._download(s, "watermark", "secret", f)
    assert f.read_bytes() == b"trusted fake"
    assert s.calls[0][1]["headers"] == {"Authorization": "Bearer secret"}
    assert s.calls[1][1]["headers"] == {"Authorization": "Bearer secret"}
    assert s.calls[2][1]["headers"] == {}
    assert all(not kw["allow_redirects"] for _, kw in s.calls)
    with pytest.raises(ValueError, match="verification"):
        w._download(Session([Response(json_data=meta()), Response(body=b"corrupt")]), "watermark", "", f)
    with pytest.raises(ValueError, match="unsafe"):
        w._request(Session([Response(redirect="http://cdn.example.net/file")]),
                   "https://civitai.com/api/download/models/350000", "secret", redirects=True)


def test_existing_model_not_downloaded(monkeypatch, tmp_path):
    monkeypatch.setattr(w.detectors, "model_path", lambda k: str(tmp_path / "existing.onnx"))
    monkeypatch.setattr(w.detectors, "load", lambda *args: object())
    called = []
    w._install("watermark", "", lambda *args: called.append(args), tmp_path)
    assert called == [("watermark", False)]


def test_consent_and_partial_success(monkeypatch, tmp_path):
    monkeypatch.setattr(w.detectors, "model_path", lambda k: "")
    monkeypatch.setattr(w.detectors, "models_dir", lambda: str(tmp_path))
    with pytest.raises(ValueError, match="Confirm"):
        w.start("", False, lambda *a: None)
    finished = threading.Event()
    called = []

    def install(key, token, activate, tmp):
        if key == "nsfw_watermark":
            raise w.InstallError("test failure")
        activate(key, True)

    monkeypatch.setattr(w, "_install", install)
    original = w._progress

    def progress(**kw):
        original(**kw)
        if kw.get("state") in ("done", "failed"):
            finished.set()

    monkeypatch.setattr(w, "_progress", progress)
    w.start("", True, lambda *a: called.append(a))
    assert finished.wait(5)
    assert called == [("watermark", True)]
    assert w.status()["state"] == "failed"
    assert "test failure" in w.status()["message"]
    assert not list(tmp_path.iterdir())


def test_ui_and_server_wiring():
    root = Path(__file__).resolve().parents[1]
    html = (root / "src/fizgig/web/static/index.html").read_text(encoding="utf-8")
    js = (root / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    server = (root / "src/fizgig/web/server.py").read_text(encoding="utf-8")
    for ident in ("maskWmInstall", "maskWmToken", "maskWmConfirm", "maskWmBack", "maskWmSetup"):
        assert html.count('id="' + ident + '"') == 1
        assert '$("' + ident + '")' in js
    assert 'type="password" id="maskWmToken"' in html
    assert '$("maskWmToken").value=""' in js
    assert 'if (!w.ready) return "Install or enable a watermark detector first."' in js
    assert '"/api/masks/watermark_fetch"' in js and '"/api/masks/watermark_fetch"' in server


def test_redirect_allowlist_blocks_untrusted_hosts():
    for url in ("https://127.0.0.1/file", "https://localhost/file",
                "https://civitai.com.evil.example/file", "https://example.com/file",
                "https://b2.civitai.com:123/file", "https://user@b2.civitai.com/file"):
        session = Session([Response(redirect=url)])
        with pytest.raises(w.InstallError, match="unsafe"):
            w._request(session, "https://civitai.com/api/download/models/350000", "secret", redirects=True)
        assert len(session.calls) == 1
    session = Session([Response(redirect="https://example-account.r2.cloudflarestorage.com/file"), Response(body=b"x")])
    w._request(session, "https://civitai.com/api/download/models/350000", "secret", redirects=True)
    assert session.calls[1][1]["headers"] == {}


def test_existing_corrupt_detector_never_activated(monkeypatch, tmp_path):
    monkeypatch.setattr(w.detectors, "model_path", lambda k: str(tmp_path / "corrupt.onnx"))
    monkeypatch.setattr(w.detectors, "load", lambda *args: None)
    activated = []
    with pytest.raises(w.InstallError, match="unreadable"):
        w._install("watermark", "", lambda *args: activated.append(args), tmp_path)
    assert not activated


def test_unexpected_error_is_redacted(monkeypatch, tmp_path):
    monkeypatch.setattr(w.detectors, "model_path", lambda k: "")
    monkeypatch.setattr(w.detectors, "models_dir", lambda: str(tmp_path))
    finished = threading.Event()
    def install(*args):
        raise ValueError("secret-signed-url")
    monkeypatch.setattr(w, "_install", install)
    original = w._progress
    def progress(**kw):
        original(**kw)
        if kw.get("state") in ("done", "failed"):
            finished.set()
    monkeypatch.setattr(w, "_progress", progress)
    w.start("secret", True, lambda *a: None)
    assert finished.wait(5)
    assert w.status()["state"] == "failed"
    assert "secret" not in w.status()["message"]
    assert "download or installation failed" in w.status()["message"]


def test_explicit_masking_modes_and_watermark_sam_download():
    root = Path(__file__).resolve().parents[1]
    html = (root / "src/fizgig/web/static/index.html").read_text(encoding="utf-8")
    js = (root / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    for ident in ("maskMode", "maskWmMode", "maskWmMethod", "maskSamSubjectMount", "maskSamWatermarkMount"):
        assert html.count('id="' + ident + '"') == 1
    assert 'data-trace="0"' in html and 'data-trace="1"' in html
    assert html.index('id="maskMode"') < html.index('id="maskMethod"')
    assert '$("maskWmMode").addEventListener("click", () => wmPick(true))' in js
    assert '$("maskWmBack").addEventListener("click", () => wmPick(false))' in js
    assert '$("maskWmBack").style.display' not in js
    assert 'subjectSam ? "maskSamSubjectMount" : "maskSamWatermarkMount"' in js
    assert 'Download SAM 3.1 first, or choose YOLO.' in js


def test_image_prep_workspace_keeps_original_controls():
    root = Path(__file__).resolve().parents[1]
    html = (root / "src/fizgig/web/static/index.html").read_text(encoding="utf-8")
    js = (root / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    prep = html.split('<section id="tab-prep"', 1)[1].split('<section id="tab-captions"', 1)[0]
    for ident in ("prepNav", "prepFolder", "prepPrepareCard", "prepSummary", "prepOriginals", "prepRun", "prepTest", "prepLog", "prepOutputDetails", "maskCard", "maskEdit", "lookCard"):
        assert prep.count('id="' + ident + '"') == 1
    for value in ("Auto Prep (Face Crops)", "Resize Only", "Face Crop Only", "Detail Crops (Style)"):
        assert 'name="prepMode" value="' + value + '"' in prep
    for target in ("prepPrepareCard", "maskCard", "maskEdit", "lookCard"):
        assert 'data-prep-jump="' + target + '"' in prep
    assert '$("prepNav").hidden = !!r.audio_only' in js
    assert '$("prepOutputDetails").open = true' in js


def test_image_prep_audit_regressions():
    root = Path(__file__).resolve().parents[1]
    js = (root / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    show = js.split("function maskShow(r) {", 1)[1].split("// Make masks' Stop", 1)[0]
    assert show.index("wmBox.disabled = wm") < show.index("maskSamShow(r)")
    assert 'if (target.id === "maskEdit") void meDialogShow();' in js
    assert "request !== S.prep.summaryRequest || folder !== S.imageFolder" in js
    assert "Subject preview only; extra exclusions are applied when making masks." in js
    assert "finally {\n    S.prep.previewBusy = false;" in js


def test_converter_process_group_termination(monkeypatch):
    from types import SimpleNamespace
    if w.os.name == "nt":
        pytest.skip("POSIX process-group test")
    calls = []
    monkeypatch.setattr(w.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    proc = SimpleNamespace(pid=123, poll=lambda: -9, wait=lambda **kw: calls.append(kw))
    assert w._converter_process_options() == {"start_new_session": True}
    w._terminate_converter(proc)
    assert calls == [(123, w.signal.SIGKILL), {"timeout": 15}]


def test_converter_timeout_uses_tree_cleanup(monkeypatch, tmp_path):
    calls = []
    class Proc:
        args = ["converter"]
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(w.subprocess, "Popen", lambda *a, **kw: Proc())
    times = iter([0, 1201])
    monkeypatch.setattr(w.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(w, "_terminate_converter", lambda proc: calls.append(proc))
    with pytest.raises(w.InstallError, match="conversion failed"):
        w._convert("watermark", tmp_path/"x.pt", tmp_path/"x.onnx", tmp_path)
    assert len(calls) == 1
