"""The web console keeps a text selection while the log updates (followLog in app.js).

Runs followLog under node with a tiny stand-in DOM; skipped when node is missing.
"""
import json
import pathlib
import shutil
import subprocess

import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js"


def _source(name):
    s = APP.read_text(encoding="utf-8")
    a = s.index(f"function {name}(")
    depth, i = 0, s.index("{", a)
    while True:
        depth += {"{": 1, "}": -1}.get(s[i], 0)
        i += 1
        if depth == 0:
            return s[a:i]


HARNESS = r"""
class Text { constructor(v) { this.nodeType = 3; this.nodeValue = v; this.parent = null; }
  get textContent() { return this.nodeValue; } set textContent(v) { this.nodeValue = v; }
  remove() { const k = this.parent.kids; k.splice(k.indexOf(this), 1); this.parent = null; } }
class Pre { constructor() { this.kids = []; this.scrollTop = 0; this.clientHeight = 100; this.scrollHeight = 100; }
  get firstChild() { return this.kids[0] || null; } get lastChild() { return this.kids[this.kids.length - 1] || null; }
  get textContent() { return this.kids.map((n) => n.nodeValue).join(""); }
  set textContent(v) { this.kids.forEach((n) => { n.parent = null; }); this.kids = v ? [this.adopt(new Text(v))] : []; }
  adopt(n) { n.parent = this; return n; }
  append(n) { this.kids.push(this.adopt(n)); }
  insertBefore(n, ref) { if(n.nodeType===11) { for(const child of n.kids) this.insertBefore(child,ref); return; } this.kids.splice(this.kids.indexOf(ref), 0, this.adopt(n)); } }
const out = new Pre(); let picked = null; const listeners = {};
const document = { createTextNode: (v) => new Text(v), createElement: () => { const n=new Text("");n.nodeType=1;return n; }, createDocumentFragment: () => ({nodeType:11,kids:[],append(n){this.kids.push(n);}}), addEventListener: (t, f) => { listeners[t] = f; } };
const window = { getSelection: () => picked && { isCollapsed: false, rangeCount: 1,
  containsNode: (n) => n === out ? picked.parent === out : n === picked } };
const $ = () => out; const S = { logSince: 0 }; const TOKEN = ""; const polFactorHidden = () => false;
const trainingLogVisible = () => true; const trainingLogStatus = () => {};
let src; class EventSource { constructor() { src = this; } close() {} }
const send = (l) => src.onmessage({ data: JSON.stringify(l), lastEventId: "" });
let timers = []; const setTimeout = (f) => { timers.push(f); }; const tick = () => { while (timers.length) timers.shift()(); };
%s
%s
%s
followLog();
const r = {};
send("\u0000clear\n"); send("a\n"); send("b\n"); send("\rsteps 1"); send("\rsteps 2"); tick();
r.basic = out.textContent;
const firstA = out.kids[0]; picked = firstA;               // select an old line: updates carry on
send("\rsteps 3"); send("c\n"); tick();
r.oldSel = [out.textContent, out.kids[0] === firstA];
picked = out.lastChild;                                     // select the live line: updates wait
send("\rsteps 4"); send("\rsteps 5"); send("d\n"); tick();
r.held = out.textContent;
picked = null; listeners.selectionchange(); tick();                // selection gone: catch up in one go
r.caught = out.textContent;
send("\u0000clear\n"); for (let i = 0; i < 30; i++) send("x".repeat(9999) + "\n"); tick();
r.trimmed = out.textContent.length;
send("\u0000clear\n"); for (let i = 0; i < 5000; i++) send(i %% 2 ? "line " + i + "\n" : "\rbar " + i);
r.queued = timers.length; tick();                          // a new tab's backlog: one draw, not one per line
r.backlog = [out.kids.length, out.textContent.endsWith("line 4999\n")];
send("\u0000clear\n"); send("steps: 36%%|###| 2999/8370 [3:22<17:17, 11.59s/it, lr=0.00313]INFO:fizgig.lora_tsd:step 3000\n"); tick();
r.joined = out.textContent;
send("\rsteps: 37%%|###| 3000/8370 [3:23<17:17]"); tick();
send("WARNING:__main__:message\n"); tick();
r.separate = out.textContent;
send("INFO:example: literal ]INFO:example: not a progress bar\n"); tick();
r.literal = out.textContent;
picked = out.lastChild;
const beforeHeld = out.textContent;
for(let i=0;i<20000;i++){send("held "+i+" "+"x".repeat(90)+"\n");if(i %% 100===0)tick();}
r.boundedPending = [S.logHeld.length,S.logHeldChars];
r.selectionPreserved = picked===out.lastChild && out.textContent===beforeHeld;
send("\u0000clear\n");send("new run\n");tick();
r.clearHeld = out.textContent === beforeHeld;
picked=null;listeners.selectionchange();tick();
r.clearResumed = out.textContent;
console.log(JSON.stringify(r));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_console_keeps_selection():
    js = HARNESS % (_source("selTouches"), _source("trainingLogTone"), _source("followLog"))
    r = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert r["basic"] == "a\nb\nsteps 2"
    assert r["oldSel"] == ["a\nb\nsteps 3c\n", True]
    assert r["held"] == "a\nb\nsteps 3c\n"
    assert r["caught"] == "a\nb\nsteps 3c\nsteps 5d\n"
    assert 199000 <= r["trimmed"] <= 200000
    assert r["queued"] == 1
    assert r["backlog"] == [2, True]
    assert r["joined"] == ("steps: 36%|###| 2999/8370 [3:22<17:17, 11.59s/it, lr=0.00313]\n"
                           "INFO:fizgig.lora_tsd:step 3000\n")
    assert r["separate"] == r["joined"] + "steps: 37%|###| 3000/8370 [3:23<17:17]\nWARNING:__main__:message\n"
    assert r["literal"] == r["separate"] + "INFO:example: literal ]INFO:example: not a progress bar\n"
    assert r["boundedPending"][0] <= 5000
    assert r["boundedPending"][1] <= 200000
    assert r["selectionPreserved"] and r["clearHeld"]
    assert r["clearResumed"] == "new run\n"


def test_app_window_ignores_minimized_coordinates(tmp_path, monkeypatch):
    from fizgig.web import app_window as aw
    prefs = tmp_path / "prefs.json"
    monkeypatch.setattr(aw, "PREFS_FILE", str(prefs))
    aw._remember({"width": 1440, "height": 920, "x": 100, "y": 80})
    assert aw._sane_geom(aw._prefs().get("app_window")) == {"width": 1440, "height": 920, "x": 100, "y": 80}
    aw._remember({"width": 380, "height": 600, "x": -21332, "y": -21332})   # closed while minimized on Windows
    assert aw._prefs().get("app_window") == {"width": 1440, "height": 920, "x": 100, "y": 80}
    assert aw._sane_geom({"width": 380, "height": 600, "x": -21332, "y": -21332}) == {}


CLIP_HARNESS = r"""
const frames=Array.from({length:100},(_,i)=>({epoch:i+1,path:"f"+i}));
const ping=process.argv[1]==="ping", failRecorder=process.argv[1]==="error";
const bad=ping?[2,50,100]:[];
const S={rv:{frames},gal:{run:"test"}}, nodes={rvClip:{},rvStatus:{},rvPing:{checked:ping},rvSpeed:{value:1}};
const $=id=>nodes[id];const rvStop=()=>{};let decoded=0,maxDecoded=0,tracks=0,downloaded=0,drawn=[];
const rvLoad=async fr=>{if(bad.includes(fr.epoch))return null;decoded++;maxDecoded=Math.max(maxDecoded,decoded);
    let live=true;return {fr,im:{naturalWidth:1024,naturalHeight:1024,removeAttribute(){if(live){live=false;decoded--}}}}};
const rvDraw=(g,im,fr)=>drawn.push(fr.epoch);
const el=()=>({width:1024,height:1024,getContext:()=>({}),captureStream:()=>({getTracks:()=>[{stop(){tracks++}}]})});
class MediaRecorder {constructor(){if(failRecorder)throw Error("injected");this.state="inactive"}
    static isTypeSupported(){return true} start(){this.state="recording"}
    stop(){this.state="inactive";this.onstop?.()}}
const Blob=class {};const rvDownload=()=>{downloaded++};const setTimeout=(f)=>{f()};
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("mode", ["forward", "ping", "error"])
def test_clip_decode_memory_and_frame_order(mode):
    js = CLIP_HARNESS + "\nasync " + _source("rvClip") + """
rvClip().then(()=>console.log(JSON.stringify({decoded,maxDecoded,tracks,downloaded,drawn,enabled:!nodes.rvClip.disabled})));
"""
    r = json.loads(subprocess.run(["node", "-e", js, mode], capture_output=True, text=True, check=True).stdout)
    assert r["maxDecoded"] <= 2
    assert r["decoded"] == 0 and r["tracks"] == 1 and r["enabled"]
    good = [i for i in range(1, 101) if mode != "ping" or i not in (2, 50, 100)]
    if mode == "error":
        assert r["downloaded"] == 0 and not r["drawn"]
    else:
        expected = good + good[1:-1][::-1] if mode == "ping" else good
        assert r["downloaded"] == 1 and r["drawn"] == expected


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_queued_run_recovers_stalled_stream_and_ignores_old_events():
    script = HARNESS.split("const r = {};")[0] % (
        _source("selTouches"), _source("trainingLogTone"), _source("followLog"))
    script += _source("recoverTrainingLog") + r"""
const assert = require("node:assert/strict");
let now=0;
Date.now=()=>now;
const old=src;
old.onmessage({data:JSON.stringify("StageB complete\n"), lastEventId:"21"});
recoverTrainingLog(24);
now=4900;
recoverTrainingLog(24);
assert.equal(src,old);
now=5100;
recoverTrainingLog(24);
assert.notEqual(src,old);
send("\u0000clear\n");
src.onmessage({data:JSON.stringify("StageD training\n"),lastEventId:"24"});
old.onmessage({data:JSON.stringify("stale\n"),lastEventId:"22"});
tick();
assert.equal(S.logSince,24);
assert.equal(out.textContent,"StageD training\n");
"""
    subprocess.run(["node", "-e", script], check=True)
