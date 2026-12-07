"""Optional splash handoff; never affects server or training."""
import os
from pathlib import Path


def ready(*_args):
    name = os.environ.get("FIZGIG_SPLASH_READY", "")
    if name:
        try:
            Path(name).touch()
        except OSError:
            return False  # preserve marker path for the next bridge attempt
        os.environ.pop("FIZGIG_SPLASH_READY", None)
    return True


def desktop_splash_html(error=False):
    """Self-contained startup page, before the localhost server can serve anything."""
    import json
    static = Path(__file__).with_name("static")
    try:
        style = (static / "startup-pigeon.css").read_text(encoding="utf-8")
    except OSError:
        style = ""
    animation = ""
    if not error:
        try:
            data = json.loads((static / "pigeon-frames.json").read_text(encoding="utf-8"))
            payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
            renderer = (static / "startup-pigeon.js").read_text(encoding="utf-8")
            animation = ('<script id="startupPigeonData" type="application/json">' + payload
                         + '</script><script>' + renderer + '</script>')
        except (OSError, ValueError):
            pass
    mascot = ("" if error else
              '<div id="startupPigeon" class="boot-pigeon" aria-hidden="true">'
              '</div>')
    message = ("Fizgig could not start. Close this window and run python fizgig.py --web to see why."
               if error else "Starting Fizgig…")
    return """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{height:100%;margin:0;background:#0d0c10;color:#c7bfcf;font:11pt system-ui,sans-serif}
main{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;text-align:center}
p{margin:0;max-width:85vw;font-size:13pt;font-weight:500}
.reserve{height:38px;margin-top:18px}
</style><style>""" + style + '</style></head><body><main>' + mascot + '<p role="status">' + message + '</p><div class="reserve" aria-hidden="true"></div></main>' + animation + '</body></html>'
