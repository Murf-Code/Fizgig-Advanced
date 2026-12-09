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
        assert outputs[0][2]["maskProtectedRegion"] == [64/192,48/160,126/192,113/160]
        # A second foreground component near an edge must not be cropped
        # away even when the reviewed rectangle only covers the center.
        edge_mask=p/"edge-mask.png"
        edge=m.copy()
        ImageDraw.Draw(edge).rectangle((0,60,7,76),fill=255)
        edge.save(edge_mask)
        reject(lambda: geometric(source,p/"edge-out.png",0,42,
                                 {**approval,"maskSha256":file_hash(edge_mask)},edge_mask,p/"edge-out-mask.png"))
        assert not (p/"edge-out.png").exists()
        # Extreme portrait: rotation remains inside the source, even when
        # the aspect ratio restricts feasible angles and jitter.
        portrait=p/"portrait.png"
        Image.new("RGB",(96,384),(80,100,120)).save(portrait)
        # Add a distinct interior feature so the transform is nonidentity.
        with Image.open(portrait) as f:
            image=f.copy()
        ImageDraw.Draw(image).rectangle((42,170,55,213),fill=(180,90,40))
        image.save(portrait)
        pa={"imageSha256":file_hash(portrait),"maskSha256":None,
            "regions":[[.43,.44,.58,.56]],"operations":["crop","rotation","jitter"]}
        for i in range(8):
            out=p/f"portrait-{i}.png"
            meta=geometric(portrait,out,i,42,pa)
            with Image.open(out) as o:
                assert o.size==(96,384)
                assert all(o.getpixel(pt)==(80,100,120) for pt in [(0,0),(95,0),(0,383),(95,383)])
            assert abs(meta["rotationDegrees"]) <= 5 and meta["scale"] <= 1.12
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
