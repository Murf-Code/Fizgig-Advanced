"""Research-only reviewed photometric and geometric variants.

No flips (text detection not qualified), no semantic safety claims. Reject
unsuitable images instead of silently producing identical copies.
"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageOps


def augment(source, target, index, seed, *, exposure=True, contrast_enabled=True):
    if type(exposure) is not bool or type(contrast_enabled) is not bool or not (exposure or contrast_enabled):
        raise ValueError("Select at least one photometric operation")
    with Image.open(source) as im:
        if im.mode != "RGB" or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Only reviewed, single-frame RGB sources: {source}")
        if im.getexif().get(274, 1) != 1:
            raise ValueError(f"Nontrivial EXIF orientation: {source}")
        im.load()
        original = im.copy()
        icc = im.info.get("icc_profile")
    rng = random.Random((int(seed) << 32) ^ int(index))
    base_clip = sum(original.histogram()[i] for i in (0, 255, 256, 511, 512, 767))
    limit = math.floor(original.width * original.height * 3 * 0.005)
    # Smaller than the initial research proposal; choose deterministic signs.
    for _ in range(8):
        ev = rng.choice((-1, 1)) * rng.uniform(0.035, 0.10) if exposure else 0.0
        contrast = 1 + rng.choice((-1, 1)) * rng.uniform(0.015, 0.04) if contrast_enabled else 1.0
        out = ImageEnhance.Contrast(ImageEnhance.Brightness(original).enhance(2 ** ev)).enhance(contrast)
        clip = sum(out.histogram()[i] for i in (0, 255, 256, 511, 512, 767))
        if clip - base_clip > limit or ImageChops.difference(original, out).getbbox() is None:
            continue
        # Exclusive create, preserve dimensions and ICC, no mirrored text.
        with open(target, "xb") as f:
            out.save(f, format="PNG", **({"icc_profile": icc} if icc else {}))
        return {"mode": "photometric", "flip": False, "ev": ev, "contrast": contrast}
    raise ValueError(f"No nonidentity transform within clipping bound: {source}")



def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometric(source, target, index, seed, approval, mask_source=None, mask_target=None):
    """One inverse-affine resampling of image and optional corresponding mask.

    Reviewer-supplied normalized rectangles must cover every target-bearing
    feature and other caption-critical content. Bounds are a retention check,
    not automated semantic verification. Rotation requires a valid-content crop.
    """
    if not isinstance(approval, dict) or approval.get("imageSha256") != file_hash(source):
        raise ValueError("Missing or stale geometry review")
    operations = approval.get("operations")
    if (not isinstance(operations, list) or not operations or len(set(operations)) != len(operations)
            or not set(operations) <= {"crop", "rotation", "jitter"} or "crop" not in operations):
        raise ValueError("Geometry requires approved crop; no flip allowed")
    regions = approval.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("Reviewed target/content regions required")
    for box in regions:
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in box)
                or not 0 <= box[0] < box[2] <= 1 or not 0 <= box[1] < box[3] <= 1):
            raise ValueError("Invalid reviewed region")
    with Image.open(source) as im:
        if im.mode != "RGB" or getattr(im, "n_frames", 1) != 1 or im.getexif().get(274, 1) != 1:
            raise ValueError("Only reviewed single-frame RGB with normal orientation")
        im.load()
        original = im.copy()
        icc = im.info.get("icc_profile")
    w, h = original.size
    if min(w, h) < 64:
        raise ValueError("Geometry requires at least 64 pixels on both axes")
    mask = None
    if (mask_source is None) != (mask_target is None):
        raise ValueError("Mask source and destination must be paired")
    if mask_source is not None:
        if approval.get("maskSha256") != file_hash(mask_source):
            raise ValueError("Missing or stale mask review")
        with Image.open(mask_source) as m:
            if m.size != original.size or m.mode not in ("1", "L") or getattr(m, "n_frames", 1) != 1:
                raise ValueError("Only aligned grayscale masks are supported")
            mask = m.convert("L")
    elif approval.get("maskSha256") is not None:
        raise ValueError("Reviewed mask is missing")
    # A meaningful loss mask supplies an additional protected region, not
    # a substitute for the caption/target review. A uniform mask is not
    # a localization signal. Preserve the entire high-weight foreground.
    protected = list(regions)
    mask_region = None
    if mask is not None and mask.getextrema()[0] < 128 <= mask.getextrema()[1]:
        bbox = mask.point(lambda v: 255 if v >= 128 else 0).getbbox()
        if bbox:
            x0, y0, x1, y1 = bbox
            mask_region = [x0/w, y0/h, x1/w, y1/h]
            protected.append(mask_region)
    rng = random.Random((int(seed) << 32) ^ int(index) ^ 0x13C5)
    cx, cy = w / 2, h / 2
    # output -> source coordinates. Pixel-edge rectangle check keeps the
    # bicubic footprint away from any padding (2px conservative margin).
    for _ in range(64):
        angle = rng.choice((-1, 1)) * rng.uniform(0.7, 5) if "rotation" in operations else 0.
        theta = math.radians(angle)
        ct, st = math.cos(theta), math.sin(theta)
        # Compute the least zoom that fits the rotated sampling rectangle
        # inside the source, with a two-pixel interpolation margin. Never
        # increase the user-facing research crop limit to accommodate rotation.
        rw = abs(ct)*w + abs(st)*h
        rh = abs(st)*w + abs(ct)*h
        minimum = max(1.045, rw/(w-4), rh/(h-4))
        if minimum > 1.12:
            continue
        scale = rng.uniform(minimum, 1.12)
        # OneTrainer-style crop jitter: draw from the actually available
        # in-bounds offset range instead of drawing a translation that may pad.
        slack_x = max(0., (w-4-rw/scale)/2)
        slack_y = max(0., (h-4-rh/scale)/2)
        dx = rng.uniform(-min(slack_x,.025*w), min(slack_x,.025*w)) if "jitter" in operations else 0.
        dy = rng.uniform(-min(slack_y,.025*h), min(slack_y,.025*h)) if "jitter" in operations else 0.
        a, b = ct / scale, -st / scale
        d, e = -b, a
        c, f = cx + dx - a * cx - b * cy, cy + dy - d * cx - e * cy
        matrix = (a, b, c, d, e, f)
        def inv(x, y):
            return a*x+b*y+c, d*x+e*y+f
        corners = [inv(x, y) for x in (0, w) for y in (0, h)]
        if any(not (2 <= x <= w-2 and 2 <= y <= h-2) for x, y in corners):
            continue
        determinant = a*e-b*d
        def forward(x, y):
            return (e*(x-c)-b*(y-f))/determinant, (-d*(x-c)+a*(y-f))/determinant
        if any(not (1 <= ox <= w-1 and 1 <= oy <= h-1)
               for x0,y0,x1,y1 in protected
               for x in (x0*w,x1*w) for y in (y0*h,y1*h)
               for ox,oy in [forward(x,y)]):
            continue
        out = original.transform((w,h), Image.Transform.AFFINE, matrix,
                                 resample=Image.Resampling.BICUBIC)
        if ImageChops.difference(original, out).getbbox() is None:
            continue
        if mask is not None:
            binary = set(mask.getextrema()) <= {0,255} and sum(mask.histogram()[1:255]) == 0
            outmask = mask.transform((w,h), Image.Transform.AFFINE, matrix,
                                     resample=Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR)
            if mask.getbbox() and not outmask.getbbox():
                continue
        with open(target, "xb") as fobj:
            out.save(fobj, format="PNG", **({"icc_profile": icc} if icc else {}))
        if mask is not None:
            with open(mask_target, "xb") as fobj:
                outmask.save(fobj, format="PNG")
        return {"mode":"geometric", "flip":False, "scale":scale, "rotationDegrees":angle,
                "jitterPixels":[dx,dy], "inverseAffine":list(matrix),
                "reviewedRegions":regions, "maskProtectedRegion":mask_region, "maskTransformed":mask is not None}
    raise ValueError("No valid-content geometry preserving every reviewed region")



def reviewed_flip(source,target,approval,detector,mask_source=None,mask_target=None,*,evidence_identity=None):
    """No automatic flip based on a negative detector alone."""
    if not isinstance(approval,dict) or approval.get("imageSha256")!=file_hash(source):
        raise ValueError("Missing or stale flip review")
    if approval.get("textFreeReviewed") is not True or approval.get("mirrorSafeReviewed") is not True:
        raise ValueError("Flip requires explicit text-free and mirror-safe review")
    record=detector.scan(source)
    if evidence_identity is None:
        from text_detector import MODEL_SHA, RECIPE
    else:
        MODEL_SHA, RECIPE = evidence_identity
    if (record.get("status")!="clear" or record.get("regions")!=[]
        or record.get("modelSha256")!=MODEL_SHA or record.get("recipe")!=RECIPE
        or record.get("imageSha256")!=file_hash(source)):
        raise ValueError("Text detected, uncertain or unavailable; flip blocked")
    with Image.open(source) as im:
        if im.mode!="RGB" or getattr(im,"n_frames",1)!=1 or im.getexif().get(274,1)!=1:
            raise ValueError("Unsupported flip source")
        out=ImageOps.mirror(im)
        if ImageChops.difference(im,out).getbbox() is None:
            raise ValueError("Symmetric image; no distinct flip")
        icc=im.info.get("icc_profile")
        size=im.size
    mask=None
    if (mask_source is None)!=(mask_target is None):
        raise ValueError("Mask paths must be paired")
    if mask_source:
        if approval.get("maskSha256")!=file_hash(mask_source):
            raise ValueError("Stale flip mask review")
        with Image.open(mask_source) as m:
            if m.size!=size or m.mode not in ("1","L"):
                raise ValueError("Unsupported flip mask")
            mask=ImageOps.mirror(m)
    elif approval.get("maskSha256") is not None:
        raise ValueError("Reviewed mask missing")
    with open(target,"xb") as f:
        out.save(f,format="PNG",**({"icc_profile":icc} if icc else {}))
    if mask is not None:
        with open(mask_target,"xb") as f:
            mask.save(f,format="PNG")
    return {"mode":"flip","flip":True,"textEvidence":record,"maskTransformed":mask is not None}


if __name__ == "__main__":
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    results = []
    detector = None
    if any(j.get("mode")=="flip" for j in jobs):
        from text_detector import TextDetector
        models={j["textModel"] for j in jobs if j.get("mode")=="flip"}
        if len(models)!=1:
            raise ValueError("One verified detector per export required")
        detector=TextDetector(models.pop())
    for job in jobs:
        if job.get("mode") == "geometric":
            result = geometric(job["source"], job["target"], job["index"], job["seed"],
                               job["approval"], job.get("maskSource"), job.get("maskTarget"))
        elif job.get("mode")=="flip":
            result=reviewed_flip(job["source"],job["target"],job["approval"],detector,job.get("maskSource"),job.get("maskTarget"))
        else:
            ops = job.get("photometric", {"exposure": True, "contrast": True})
            result = augment(job["source"], job["target"], job["index"], job["seed"],
                             exposure=ops["exposure"], contrast_enabled=ops["contrast"])
        results.append({"index": job["index"], **result})
    print(json.dumps(results))
