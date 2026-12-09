"""Local PP-OCRv5 Mobile detection, reused from Dataset Preflight research.

No recognition or image upload. Fail closed for flip eligibility. A negative
scan is NOT proof of absence; the initial pilot also requires human review.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_SHA = "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"
MODEL_BYTES = 4826518
MODEL_URL = "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/main/inference.onnx"
RECIPE = "ppocr5-mobile-native-v1-bgr-white-960-1536"
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def probability_regions(p):
    """Native DB-like rectangles plus a sensitive uncertainty gate.

    This is not numerically identical to Preflight's browser postprocessing.
    Any >=.15 response is deliberately uncertain unless an accepted region
    makes it text-positive. No area cutoff grants flip permission.
    """
    import cv2
    p = np.asarray(p)
    if p.ndim != 2 or not p.size or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid text probability map")
    h,w = p.shape
    contours,_ = cv2.findContours((p > .3).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    union=np.zeros((h,w),np.uint8)
    regions=[]
    for c in contours:
        if len(c)<3:
            continue
        center,(rw,rh),angle=cv2.minAreaRect(c)
        if min(rw,rh)<3:
            continue
        points=cv2.boxPoints((center,(rw,rh),angle))
        mask=np.zeros_like(union)
        cv2.fillConvexPoly(mask,np.rint(points).astype(np.int32),1)
        vals=p[mask!=0]
        if not vals.size or float(vals.mean())<.6:
            continue
        d=1.5*rw*rh/(2*(rw+rh))
        points=cv2.boxPoints((center,(rw+2*d,rh+2*d),angle))
        cv2.fillConvexPoly(union,np.rint(points).astype(np.int32),1)
        regions.append({"score":float(vals.mean()),"polygon":[[float(np.clip(x/w,0,1)),float(np.clip(y/h,0,1))] for x,y in points]})
    return {"status":"text" if regions else "uncertain" if float(p.max())>=.15 else "clear",
            "coverage":float(union.mean()),"regions":regions,"peak":float(p.max())}


class TextDetector:
    def __init__(self, model):
        import onnxruntime as ort
        model=Path(model)
        # Verify exact bytes once; ORT loads those bytes, not a mutable path.
        raw=model.read_bytes()
        if len(raw)!=MODEL_BYTES or hashlib.sha256(raw).hexdigest()!=MODEL_SHA:
            raise ValueError("PP-OCRv5 model integrity failure")
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        self.session=ort.InferenceSession(raw,sess_options=opts,providers=["CPUExecutionProvider"])
        if len(self.session.get_inputs())!=1 or len(self.session.get_outputs())!=1:
            raise ValueError("Unexpected detector IO")
        self.cache={}

    def scan(self,path):
        sha=digest(path)
        if sha in self.cache:
            return self.cache[sha]
        try:
            from io import BytesIO
            raw=Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=sha:
                raise ValueError("Image changed during scan")
            with Image.open(BytesIO(raw)) as im:
                if getattr(im,"n_frames",1)!=1 or im.getexif().get(274,1)!=1:
                    raise ValueError("Unsupported frame or orientation")
                if "A" in im.mode or "transparency" in im.info:
                    bg=Image.new("RGBA",im.size,"white")
                    bg.alpha_composite(im.convert("RGBA"))
                    im=bg.convert("RGB")
                else:
                    im=im.convert("RGB")
                results=[]
                for long_edge in (960,1536):
                    scale=long_edge/max(im.size)
                    w,h=[max(32,round(v*scale/32)*32) for v in im.size]
                    bgr=np.asarray(im.resize((w,h),Image.Resampling.BILINEAR),np.float32)[:,:,::-1]/255
                    x=(bgr-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
                    y=self.session.run(None,{self.session.get_inputs()[0].name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0]
                    if y.ndim!=4 or y.shape[:2]!=(1,1):
                        raise ValueError("Unexpected detector shape")
                    results.append(probability_regions(y[0,0]))
            status="text" if any(r["status"]=="text" for r in results) else "uncertain" if any(r["status"]!="clear" for r in results) else "clear"
            record={"status":status,"regions":[r for result in results for r in result["regions"]],
                    "coverage":max(r["coverage"] for r in results),"peak":max(r["peak"] for r in results)}
        except Exception as e:
            record={"status":"unavailable","regions":[],"error":str(e)}
        record.update({"imageSha256":sha,"modelSha256":MODEL_SHA,"recipe":RECIPE})
        self.cache[sha]=record
        return record


def protected_regions(source,mask,record,semantic_regions=None):
    """Conservative automatic geometry proposals from masks and text polygons.

    A training mask need not cover all semantic attributes. The result must
    be reviewed. Without a foreground mask or reliable text scan, abstain
    from geometry by protecting the entire frame.
    """
    if (record.get("imageSha256")!=digest(source) or record.get("modelSha256")!=MODEL_SHA
        or record.get("recipe")!=RECIPE or record.get("status") not in ("clear","text")):
        return [[0,0,1,1]]
    regions=list(semantic_regions or [])
    if mask is not None:
        with Image.open(source) as im, Image.open(mask) as m:
            if im.size!=m.size or m.mode not in ("1","L") or getattr(m,"n_frames",1)!=1:
                return [[0,0,1,1]]
            box=m.convert("L").getbbox()
            if box is None:
                return [[0,0,1,1]]
            w,h=im.size
        regions.append([max(0,box[0]/w-.02),max(0,box[1]/h-.02),min(1,box[2]/w+.02),min(1,box[3]/h+.02)])
    if not regions:
        return [[0,0,1,1]]
    for r in record["regions"]:
        xs,ys=zip(*r["polygon"])
        regions.append([max(0,min(xs)-.01),max(0,min(ys)-.01),min(1,max(xs)+.01),min(1,max(ys)+.01)])
    return regions



def ensure_model(destination):
    """Explicit download of the pinned asset only. Never replaces a local file."""
    import os
    import tempfile
    import urllib.request
    dest=Path(destination)
    if dest.is_file():
        if dest.stat().st_size!=MODEL_BYTES or digest(dest)!=MODEL_SHA:
            raise ValueError("Existing detector differs from pinned model; choose another path")
        return str(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".tcr-ocr-",dir=dest.parent)
    try:
        with os.fdopen(fd,"wb") as out, urllib.request.urlopen(MODEL_URL,timeout=90) as response:
            total=0
            while chunk:=response.read(65536):
                total+=len(chunk)
                if total>MODEL_BYTES:
                    raise ValueError("Detector download exceeds pinned size")
                out.write(chunk)
        if total!=MODEL_BYTES or digest(tmp)!=MODEL_SHA:
            raise ValueError("Detector download integrity failure")
        # Atomic exclusive hard link on the same filesystem.
        os.link(tmp,dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return str(dest)


def semantic_proposals(source, prompts, segmenter):
    """Use Fizgig's existing SAM 3.1 prompt-mask interface, no extra model.

    All requested prompts must have a nonempty detection, or protect the
    full image instead. These are proposals for review, not guarantees.
    """
    if not prompts or any(not isinstance(t,str) or not t.strip() for t in prompts):
        return {"status":"unavailable","regions":[[0,0,1,1]],"missing":list(prompts or [])}
    prompts=list(dict.fromkeys(prompts))
    try:
        with Image.open(source) as im:
            arr=np.asarray(im.convert("RGB"));w,h=im.size
        found=segmenter.masks(arr,prompts,threshold=.5,refine=0)
        regions=[];seen=set()
        for f in found:
            prompt=f.get("prompt")
            if prompt not in prompts or float(f.get("score",0))<.5:
                continue
            mask=np.asarray(f["mask"])
            if mask.shape!=(h,w) or not np.isfinite(mask).all():
                raise ValueError("Invalid target mask")
            ys,xs=np.nonzero(mask>.5)
            if not xs.size:
                continue
            regions.append([max(0,float(xs.min())/w-.03),max(0,float(ys.min())/h-.03),
                            min(1,float(xs.max()+1)/w+.03),min(1,float(ys.max()+1)/h+.03)])
            seen.add(prompt)
        missing=[t for t in prompts if t not in seen]
        return {"status":"incomplete" if missing else "proposed","regions":[[0,0,1,1]] if missing else regions,"missing":missing}
    except Exception as e:
        return {"status":"unavailable","regions":[[0,0,1,1]],"missing":prompts,"error":str(e)}


if __name__=="__main__":
    # Explicit local model path, read-only input; exclusive output.
    if len(sys.argv)==3 and sys.argv[1]=="download":
        print(ensure_model(sys.argv[2]));sys.exit(0)
    model,jobs_file,output,*extra=sys.argv[1:]
    seg=None
    if extra:
        if len(extra)!=1:raise ValueError("Specify at most one existing SAM model path")
        from fizgig.dataset.sammask import segmenter
        seg=segmenter(extra[0],log=lambda *_:None)
    jobs=json.load(sys.stdin) if jobs_file=="-" else json.loads(Path(jobs_file).read_text(encoding="utf-8"))
    detector=TextDetector(model)
    rows=[]
    for j in jobs:
        r=detector.scan(j["source"])
        semantic=semantic_proposals(j["source"],j.get("targetPrompts",[]),seg) if seg is not None else None
        rows.append({"id":j["id"],"text":r,"semantic":semantic,"suggestedRegions":protected_regions(j["source"],j.get("mask"),r,semantic["regions"] if semantic else None),
                     "maskSha256":digest(j["mask"]) if j.get("mask") else None,"requiresReview":True})
    result={"schema":"tcr-text-region-review-v1","records":rows}
    if output=="-":
        print(json.dumps(result))
    else:
        with open(output,"x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)
