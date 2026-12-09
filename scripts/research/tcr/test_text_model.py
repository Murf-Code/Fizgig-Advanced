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
    import json
    print("PP-OCR actual inference:",json.dumps(cases))
