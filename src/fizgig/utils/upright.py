"""Pictures as they are meant to be seen. A camera often stores the pixels sideways and writes a rotation flag (EXIF
orientation) that viewers apply; PIL reads the stored pixels as they are. OpenCV already applies the flag, so the
face finders see the picture upright: every PIL read of a training picture goes through here to match. The read
also gives 16-bit greyscale as 8-bit (eight_bit) and a picture with a colour profile in sRGB (srgb)."""

import struct

ORIENTATION = 0x0112
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
# Orientation may appear in an eXIf chunk or in text metadata (XMP and
# ImageMagick's 'Raw profile type exif'). Inspect the whole file, not only
# pre-IDAT chunks. On uncertainty retain the existing Pillow path.
_ORIENT_CHUNKS = (b"eXIf", b"tEXt", b"zTXt", b"iTXt")
_MAX_CHUNKS = 100_000


def orientation(im):
    try:
        return int(im.getexif().get(ORIENTATION, 1) or 1)
    except Exception:
        return 1


def upright(im):
    """The open picture with its rotation flag applied (the flag dropped), or the same picture when it has none."""
    if orientation(im) in (2, 3, 4, 5, 6, 7, 8):
        from PIL import ImageOps
        return ImageOps.exif_transpose(im)
    return im


def open_upright(path):
    from PIL import Image
    return srgb(eight_bit(upright(Image.open(path))))


_TRANSFORMS = {}        # (profile hash, mode) -> transform, or None for an sRGB profile


def srgb(im):
    """A picture with an embedded colour profile other than sRGB (an iPhone's Display P3, an Adobe RGB or ProPhoto
    export, a CMYK file) converted to sRGB, the colours a viewer shows. PIL reads the numbers as stored, so such a
    picture trained, was captioned and went through Image Prep duller than it looks (ProPhoto much duller). The
    result carries no profile, so a re-save (Image Prep) isn't labelled with the old one. A picture without a
    profile, with an sRGB one, or that can't be converted is returned untouched (the same object)."""
    icc = im.info.get("icc_profile")
    if not icc or im.mode not in ("RGB", "RGBA", "CMYK"):
        return im
    try:
        import hashlib
        import io
        from PIL import ImageCms
        key = (hashlib.sha1(icc).digest(), im.mode)
        if key not in _TRANSFORMS:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            if "srgb" in (ImageCms.getProfileDescription(src) or "").lower().replace(" ", ""):
                _TRANSFORMS[key] = None
            else:
                _TRANSFORMS[key] = ImageCms.buildTransform(src, ImageCms.createProfile("sRGB"), im.mode,
                                                           "RGBA" if im.mode == "RGBA" else "RGB")
        if _TRANSFORMS[key] is None:
            return im
        out = ImageCms.applyTransform(im, _TRANSFORMS[key])
    except Exception:
        return im
    out.info = {k: v for k, v in im.info.items() if k != "icc_profile"}
    return out


def eight_bit(im):
    """A 16-bit (or 32-bit integer) greyscale picture as 8-bit greyscale over its full range; any other picture as it is.
    convert("RGB") clips every value above 255, so a 16-bit grey PNG (a black-and-white photo saved from Photoshop or
    GIMP) trained, captioned and went through Image Prep as pure white. 16-bit colour needs nothing: PIL reads it as
    8-bit RGB."""
    if im.mode not in ("I;16", "I;16L", "I;16B", "I;16N", "I"):
        return im
    import numpy as np
    from PIL import Image
    a = np.asarray(im)
    if im.mode == "I" and a.size and 0 <= a.min() and a.max() <= 255:     # 8-bit values held as 32-bit
        return Image.fromarray(a.astype(np.uint8), "L")
    return Image.fromarray((a.astype(np.float32) / 257.0 + 0.5).clip(0, 255).astype(np.uint8), "L")


def thumbnail_display(im):
    """Prepare a preview without losing 16-bit greyscale PNG color-key transparency."""
    is_png = im.format == "PNG"
    im = upright(im)
    preview = eight_bit(im)
    key = im.info.get("transparency")
    if preview is not im and is_png and isinstance(key, int):
        import numpy as np
        from PIL import Image

        # Compare the original sample values; different 16-bit samples can round
        # to the same 8-bit grey. Give Pillow alpha before it downsizes the image.
        alpha = np.not_equal(np.asarray(im), key).astype(np.uint8) * 255
        preview.putalpha(Image.fromarray(alpha))
    return srgb(preview)


def png_carries_orientation(path) -> bool:
    """Return whether a PNG may contain EXIF orientation (or is uncertain).

    PNG files without eXIf or text chunks can return their header dimensions
    without causing Pillow's getexif() to decode the entire image. A suspect,
    corrupt or unexpectedly structured file retains the original safe path.
    Adapted from upstream Fizgig PR #399 by @spaghettified26:
    https://github.com/shootthesound/Fizgig/pull/399
    """
    try:
        with open(path, "rb") as stream:
            if stream.read(8) != _PNG_SIG:
                return True
            for _ in range(_MAX_CHUNKS):
                header = stream.read(8)
                if len(header) < 8:
                    return True
                length, chunk = struct.unpack(">I4s", header)
                if chunk in _ORIENT_CHUNKS:
                    return True
                if chunk == b"IEND":
                    return False
                stream.seek(length + 4, 1)  # Payload and CRC.
            return True
    except Exception:
        return True


def upright_size(im, path=None):
    """Image dimensions after orientation, without inflating ordinary PNGs.

    When a pathname is provided, a PNG with no possible EXIF skips
    getexif(); all other cases preserve the previous Pillow behavior.
    """
    w, h = im.size
    if path is not None and im.format == "PNG" and "exif" not in im.info and not png_carries_orientation(path):
        return (w, h)
    return (h, w) if orientation(im) in (5, 6, 7, 8) else (w, h)
