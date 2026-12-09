"""Research-only, explicitly approved photometric variants.

No flips, geometric operations or semantic claims. Reject unsuitable images
instead of silently producing identical copies. Run by prepare.mjs.
"""
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance


def augment(source, target, index, seed):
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
        ev = rng.choice((-1, 1)) * rng.uniform(0.035, 0.10)
        contrast = 1 + rng.choice((-1, 1)) * rng.uniform(0.015, 0.04)
        out = ImageEnhance.Contrast(ImageEnhance.Brightness(original).enhance(2 ** ev)).enhance(contrast)
        clip = sum(out.histogram()[i] for i in (0, 255, 256, 511, 512, 767))
        if clip - base_clip > limit or ImageChops.difference(original, out).getbbox() is None:
            continue
        # Exclusive create, preserve dimensions and ICC, no mirrored text.
        with open(target, "xb") as f:
            out.save(f, format="PNG", **({"icc_profile": icc} if icc else {}))
        return
    raise ValueError(f"No nonidentity transform within clipping bound: {source}")


if __name__ == "__main__":
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for job in jobs:
        augment(job["source"], job["target"], job["index"], job["seed"])
