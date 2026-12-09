"""Synthetic CPU checks for geometry, masks and fail-closed review."""
from pathlib import Path
import tempfile
from PIL import Image, ImageDraw, ImageChops
from augment import geometric, file_hash


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected rejection")


def run():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        source=p/"source.png"
        mask=p/"mask.png"
        im=Image.new("RGB",(192,160),(35,45,65))
        m=Image.new("L",im.size,0)
        ImageDraw.Draw(im).rectangle((64,48,125,112),fill=(240,20,20))
        ImageDraw.Draw(m).rectangle((64,48,125,112),fill=255)
        im.save(source);m.save(mask)
        approval={"imageSha256":file_hash(source),"maskSha256":file_hash(mask),
                  "regions":[[64/192,48/160,126/192,113/160]],
                  "operations":["crop","rotation","jitter"]}
        outputs=[]
        for i in range(20):
            out=p/f"image-{i}.png";outm=p/f"mask-{i}.png"
            meta=geometric(source,out,i,42,approval,mask,outm)
            assert meta["flip"] is False and meta["maskTransformed"]
            assert 0.7<=abs(meta["rotationDegrees"])<=5 and 1.045<=meta["scale"]<=1.12
            assert abs(meta["jitterPixels"][0])<=192*.025 and abs(meta["jitterPixels"][1])<=160*.025
            o=Image.open(out);om=Image.open(outm)
            assert o.size==om.size==im.size
            assert o.getpixel((0,0))!=(0,0,0)
            red=o.getchannel("R").point(lambda v: 255 if v>135 else 0)
            intersection=ImageChops.multiply(red,om).histogram()[255]
            union=ImageChops.lighter(red,om).histogram()[255]
            assert intersection/union>.95,(i,intersection/union)
            outputs.append((file_hash(out),file_hash(outm),meta))
        again=p/"again.png";againm=p/"again-mask.png"
        same=geometric(source,again,0,42,approval,mask,againm)
        assert outputs[0]==(file_hash(again),file_hash(againm),same)
        assert len({x[0] for x in outputs})==20
        for i,ops in enumerate((["crop"],["crop","rotation"],["crop","jitter"])):
            out=p/f"ablation-{i}.png";outm=p/f"ablation-mask-{i}.png"
            meta=geometric(source,out,i,42,{**approval,"operations":ops},mask,outm)
            assert bool(meta["rotationDegrees"])==("rotation" in ops)
            assert any(meta["jitterPixels"])==("jitter" in ops)
        reject(lambda: geometric(source,p/"bad.png",0,42,{**approval,"imageSha256":"bad"},mask,p/"badmask.png"))
        reject(lambda: geometric(source,p/"bad.png",0,42,{**approval,"maskSha256":"bad"},mask,p/"badmask.png"))
        reject(lambda: geometric(source,p/"bad.png",0,42,{**approval,"operations":["crop","flip"]},mask,p/"badmask.png"))
        reject(lambda: geometric(source,p/"bad.png",0,42,{**approval,"regions":[[0,0,1,1]]},mask,p/"badmask.png"))
        reject(lambda: geometric(source,p/"bad.png",0,42,{**approval,"regions":[]},mask,p/"badmask.png"))
        assert not (p/"bad.png").exists()
        assert approval["imageSha256"]==file_hash(source) and approval["maskSha256"]==file_hash(mask)
        print("20 geometric variants: deterministic, valid content, aligned mask, reviewer bounds, ablations and stale-review/no-flip rejection passed")


if __name__=="__main__":
    run()
