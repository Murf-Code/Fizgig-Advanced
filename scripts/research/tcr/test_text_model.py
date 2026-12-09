"""Run the exact pinned OCR model on generated text; not artwork recall qualification."""
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from text_detector import TextDetector, ensure_model, digest
from augment import reviewed_flip

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    detector=TextDetector(ensure_model(root/"ppocr.onnx"))
    fontpath="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    cases=[]
    for name,size,angle,ink in (
        ("large",48,0,0),("rotated",42,12,20),("small-signature",15,-6,10),
        ("lower-contrast",32,0,145)):
        im=Image.new("RGB",(768,512),(238,238,238))
        overlay=Image.new("RGBA",(400,120))
        ImageDraw.Draw(overlay).text((12,24),"Sample text",font=ImageFont.truetype(fontpath,size),
                                     fill=(ink,ink,ink,255))
        overlay=overlay.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)
        im.paste(overlay,(180,180),overlay)
        p=root/(name+".png");im.save(p)
        record=detector.scan(p)
        assert record["status"]!="unavailable",record
        assert record==detector.scan(p),"unstable cached inference"
        cases.append({"case":name,"status":record["status"],"peak":record["peak"],"coverage":record["coverage"]})
        # Clear on an obvious large/rotated example is a hard failure.
        if name in ("large","rotated","small-signature","lower-contrast"):
            assert record["status"]!="clear",record
            approval={"imageSha256":digest(p),"textFreeReviewed":True,"mirrorSafeReviewed":True}
            try:
                reviewed_flip(p,root/"must-not-flip.png",approval,detector)
            except ValueError:
                pass
            else:
                raise AssertionError("Actual detector allowed a text-positive flip")
            assert not (root/"must-not-flip.png").exists()
    im=Image.new("RGB",(768,512),(235,235,235));draw=ImageDraw.Draw(im)
    draw.ellipse((90,120,360,430),fill=(65,110,160))
    p=root/"clean.png";im.save(p);r=detector.scan(p)
    assert r["status"]!="unavailable",r
    cases.append({"case":"clean-shape","status":r["status"],"peak":r["peak"],"coverage":r["coverage"],"falseBlock":r["status"]!="clear"})
    # End-to-end gate before allocation. Intentionally optimistic manual
    # review cannot override positive text inference. The copied test files
    # represent an adversarial fixture, not distinct training evidence.
    import json, os, shutil, subprocess
    src=root/"source";src.mkdir()
    rows=[]
    for i in range(30):
        f=src/f"i{i:02}.png";shutil.copyfile(root/"large.png",f)
        tags=["trigger","wolf","feral" if i<5 else "anthro","forest"]
        f.with_suffix(".txt").write_text(", ".join(tags)+"\n",encoding="utf-8")
        rows.append({"id":f.name,"tags":tags,"optionalTags":tags[1:],"eligible":True,
                     "flipApproved":{"imageSha256":digest(f),"textFreeReviewed":True,"mirrorSafeReviewed":True},
                     "geometryApproved":{"imageSha256":digest(f),"regions":[[.2,.2,.7,.7]],"operations":["crop"]}})
    manifest=root/"review.json";manifest.write_text(json.dumps({"images":rows}),encoding="utf-8")
    cli=Path(__file__).with_name("prepare_cli.mjs")
    env={**os.environ,"TCR_TEXT_MODEL":str(root/"ppocr.onnx"),"TCR_PYTHON":sys.executable}
    for mode in ("flip","geometric"):
        dest=root/("blocked-"+mode)
        subprocess.run(["node",str(cli),"prepare",str(src),str(manifest),str(dest),"100","2",mode],
                       env={**env,"TCR_AUTO_PROTECT":"1"},check=True,capture_output=True,text=True)
        m=json.loads((dest/"tcr"/"manifest.json").read_text())
        assert m["baseline"]==30 and m["added"]==0 and m["augmentationReview"]["blocked"]==30,m
    print("PP-OCR actual inference:",json.dumps(cases))
    print("Actual detector export gate: all 30 text-positive flip sources and 30 unresolved geometry sources blocked")
