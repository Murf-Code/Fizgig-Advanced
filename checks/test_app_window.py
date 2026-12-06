"""The app window's remembered size and place: closing it while minimized on Windows must not save the off-screen
position Windows reports then (-32000, scaled by the display), or the next start opens off screen (#205)."""


def test_app_window_ignores_minimized_coordinates(tmp_path, monkeypatch):
    from fizgig.web import app_window as aw
    monkeypatch.setattr(aw, "PREFS_FILE", str(tmp_path / "prefs.json"))
    aw._remember({"width": 1440, "height": 920, "x": 100, "y": 80})
    assert aw._sane_geom(aw._prefs().get("app_window")) == {"width": 1440, "height": 920, "x": 100, "y": 80}
    aw._remember({"width": 380, "height": 600, "x": -21332, "y": -21332})   # closed while minimized on Windows
    assert aw._prefs().get("app_window") == {"width": 1440, "height": 920, "x": 100, "y": 80}
    assert aw._sane_geom({"width": 380, "height": 600, "x": -21332, "y": -21332}) == {}


def test_a_bad_position_already_saved_is_ignored_at_start():
    from fizgig.web import app_window as aw
    assert aw._sane_geom(None) == {}
    assert aw._sane_geom({"width": 1440, "height": 920, "x": -32000, "y": -32000}) == {}
    assert aw._sane_geom({"width": 1440, "height": 920, "x": -1800, "y": 40}) == {"width": 1440, "height": 920,
                                                                                  "x": -1800, "y": 40}   # a left monitor


def test_webview2_failing_to_start_is_noticed_at_once():
    """#406: pywebview only logs WebView2 failing to start and leaves a blank window; the window listens on its log
    and gives way to the browser at once, saying why (it waited ~50 s, then blamed drawing or security software)."""
    import logging
    from fizgig.web import app_window as aw
    e = aw.EngineFailed()
    log = logging.getLogger("pywebview")
    log.addHandler(e.handler)
    try:
        log.warning("something else")
        log.error("an unrelated error")
        assert not e.event.is_set()
        log.error("WebView2 initialization failed with exception:\n\n Couldn't find a compatible Webview2 Runtime "
                  "installation to host WebViews. ---> System.IO.FileNotFoundException: The system cannot find the "
                  "file specified.\n   at Microsoft.Web.WebView2.Core.CoreWebView2Environment.MoveNext()")
        assert e.event.is_set()
        assert e.why == "Couldn't find a compatible Webview2 Runtime installation to host WebViews."
    finally:
        log.removeHandler(e.handler)


def test_downloads_open_in_the_folder_the_last_one_went_to(tmp_path, monkeypatch):
    from fizgig.web import app_window as aw
    monkeypatch.setattr(aw, "PREFS_FILE", str(tmp_path / "prefs.json"))
    aw._remember({"width": 1440, "height": 920, "x": 100, "y": 80})
    dl = tmp_path / "Downloads"
    dl.mkdir()
    assert aw.download_start_dir(str(dl)) == str(dl)                 # nothing saved yet: Windows' Downloads
    keep = tmp_path / "loras" / "epochs"
    keep.mkdir(parents=True)
    aw._remember_download_dir(str(keep / "run-000004.safetensors"))
    assert aw.download_start_dir(str(dl)) == str(keep)               # the next Save window opens there
    assert aw._prefs()["app_window"]["width"] == 1440                # the rest of prefs.json is kept
    keep.rmdir()
    assert aw.download_start_dir(str(dl)) == str(dl)                 # that folder gone: Downloads again


def test_desktop_splash_embeds_ascii_before_server_without_miniature_fallback(tmp_path, monkeypatch):
    import json
    import re
    from fizgig.web import startup_ready as sr
    html = sr.desktop_splash_html()
    embedded = re.search(r'<script id="startupPigeonData" type="application/json">(.*?)</script>', html, re.S)
    assert embedded
    data = json.loads(embedded.group(1))
    assert (data["cols"], data["rows"], data["duration_ms"], len(data["frames"])) == (51, 39, 250, 8)
    assert 'ctx.fillText(ch,x*12+6,y*18+9)' in html
    assert 'boot-pigeon-fallback' not in html
    assert 'data:image/gif' not in html and '<img' not in html
    assert 'Starting Fizgig' in html
    failure = sr.desktop_splash_html(error=True)
    assert 'Fizgig could not start' in failure and 'id="startupPigeon"' not in failure
    monkeypatch.setattr(sr, "__file__", str(tmp_path / "startup_ready.py"))
    fallback = sr.desktop_splash_html()
    assert 'id="startupPigeon"' in fallback and 'boot-pigeon-fallback' not in fallback
    assert 'Starting Fizgig' in fallback
    assert 'startupPigeonData' not in fallback
