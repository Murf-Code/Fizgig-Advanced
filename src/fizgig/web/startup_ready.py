"""Optional splash handoff; never affects server or training."""
import os
from pathlib import Path


def ready(*_args):
    name = os.environ.pop("FIZGIG_SPLASH_READY", "")
    if name:
        try:
            Path(name).touch()
        except OSError:
            pass


def desktop_splash_html(error=False):
    """Self-contained startup page, before the localhost server can serve anything."""
    import base64
    path = Path(__file__).with_name("static") / "startup-pigeon.gif"
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        mascot = '<img alt="" src="data:image/gif;base64,' + encoded + '">'
    except OSError:
        mascot = ""
    message = ("Fizgig could not start. Close this window and run python fizgig.py --web to see why."
               if error else "Starting Fizgig…")
    return """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{height:100%;margin:0;background:#0d0c10;color:#c7bfcf;font:11pt system-ui,sans-serif}
main{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;text-align:center}
img{display:block;width:auto;height:auto;max-width:min(80vw,309px);max-height:min(62vh,623px);object-fit:contain}
p{margin:0;max-width:85vw;font-size:13pt;font-weight:500}
img+p{position:relative;top:calc(-1 * min(13vh,130px))}
.reserve{height:38px;margin-top:18px}
@media(prefers-reduced-motion:reduce){img{visibility:hidden}}
</style></head><body><main>""" + mascot + '<p role="status">' + message + '</p><div class="reserve" aria-hidden="true"></div></main></body></html>'
