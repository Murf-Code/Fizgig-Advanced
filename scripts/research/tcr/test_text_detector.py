import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from text_detector import probability_regions, protected_regions, MODEL_SHA, RECIPE, digest, TextDetector, semantic_proposals
from augment import reviewed_flip

def reject(fn):
    try: fn()
    except ValueError: return
    raise AssertionError("expected rejection")

class Stub:
    def __init__(self,r): self.r=r
    def scan(self,p): return self.r

with tempfile.TemporaryDirectory() as d:
    root=Path(d); p=root/"source.png"; m=root/"mask.png"
    im=Image.new("RGB",(192,160),(35,45,65)); ImageDraw.Draw(im).rectangle((40,48,85,112),fill=(240,20,20)); im.save(p)
    mask=Image.new("L",im.size,0);ImageDraw.Draw(mask).rectangle((40,48,85,112),fill=255);mask.save(m)
    z=np.zeros((64,64),np.float32); assert probability_regions(z)["status"]=="clear"
    z[5,5]=.2; assert probability_regions(z)["status"]=="uncertain"
    z[10:17,10:40]=.9; assert probability_regions(z)["status"]=="text"
    reject(lambda:probability_regions(np.array([[np.nan]])))
    clear={"status":"clear","regions":[],"imageSha256":digest(p),"modelSha256":MODEL_SHA,"recipe":RECIPE}
    assert protected_regions(p,None,clear)==[[0,0,1,1]]
    class Seg:
        def masks(self,arr,prompts,**kw):
            return [{"prompt":"eye","score":.8,"mask":np.asarray(mask)>0}]
    region=semantic_proposals(p,["eye"],Seg())
    assert region["status"]=="proposed" and len(region["regions"])==1
    assert protected_regions(p,None,clear,region["regions"])==region["regions"]
    incomplete=semantic_proposals(p,["eye","tail"],Seg())
    assert incomplete["status"]=="incomplete" and incomplete["regions"]==[[0,0,1,1]]
    regions=protected_regions(p,m,clear);assert len(regions)==1 and regions[0][0]<40/192 and regions[0][2]>85/192
    assert protected_regions(p,m,{**clear,"status":"uncertain"})==[[0,0,1,1]]
    a={"imageSha256":digest(p),"maskSha256":digest(m),"textFreeReviewed":True,"mirrorSafeReviewed":True}
    out=root/"out.png";om=root/"out-mask.png"
    for status in ("text","uncertain","unavailable"):
        reject(lambda:reviewed_flip(p,out,a,Stub({**clear,"status":status}),m,om))
    reject(lambda:reviewed_flip(p,out,{**a,"mirrorSafeReviewed":False},Stub(clear),m,om))
    reject(lambda:reviewed_flip(p,out,a,Stub({**clear,"imageSha256":"bad"}),m,om))
    assert not out.exists()
    meta=reviewed_flip(p,out,a,Stub(clear),m,om)
    assert meta["flip"] and Image.open(out).tobytes()==ImageOps.mirror(im).tobytes()
    assert Image.open(om).tobytes()==ImageOps.mirror(mask).tobytes()
    reject(lambda:TextDetector(p))
print("Text map, mask regions, fail-closed flip review, mirror and model integrity passed")
