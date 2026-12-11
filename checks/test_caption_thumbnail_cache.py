"""Regression checks for CPU-saving Caption Workbench thumb/preview caching."""
import io
import os

from PIL import Image

from fizgig.web import server


def _size(encoded):
    with Image.open(io.BytesIO(encoded)) as image:
        return image.size


def test_thumbnails_are_size_specific_and_persist_across_memory_eviction(tmp_path, monkeypatch):
    image_path = tmp_path / "source.jpg"
    Image.new("RGB", (900, 700), color=(30, 60, 120)).save(image_path, "JPEG")
    monkeypatch.setattr(server, "user_file", lambda name: str(tmp_path / name))
    server._thumbs.clear()

    tiny = server._thumb(str(image_path), 160)
    large = server._thumb(str(image_path), 384)
    assert tiny and large and tiny != large
    assert max(_size(tiny)) <= 160
    assert max(_size(large)) <= 384
    disk = tmp_path / "thumb_cache"
    assert len(list(disk.glob("*.bin"))) == 2

    # Both sizes can be served from disk without reopening the original photo.
    server._thumbs.clear()
    original_open = Image.open

    def forbid_source(path, *args, **kwargs):
        if str(path) == str(image_path):
            raise AssertionError("source image was decoded again")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Image, "open", forbid_source)
        assert server._thumb(str(image_path), 160) == tiny
        assert server._thumb(str(image_path), 384) == large


def test_edit_invalidates_cached_previews(tmp_path, monkeypatch):
    image_path = tmp_path / "edited.jpg"
    Image.new("RGB", (640, 640), color="red").save(image_path, "JPEG")
    monkeypatch.setattr(server, "user_file", lambda name: str(tmp_path / name))
    server._thumbs.clear()
    first = server._thumb(str(image_path), 160)
    assert first
    old = image_path.stat()
    Image.new("RGB", (640, 640), color="blue").save(image_path, "JPEG")
    os.utime(image_path, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000))
    second = server._thumb(str(image_path), 160)
    assert second and second != first
    assert len(list((tmp_path / "thumb_cache").glob("*.bin"))) == 2


def test_thumbnail_ram_cache_evicts_old_previews(tmp_path, monkeypatch):
    image_path = tmp_path / "large.png"
    Image.new("RGB", (800, 800), color="green").save(image_path, "PNG")
    monkeypatch.setattr(server, "user_file", lambda name: str(tmp_path / name))
    server._thumbs.clear()
    monkeypatch.setattr(server, "_THUMB_RAM_LIMIT", 1000)
    assert server._thumb(str(image_path), 320)
    assert not server._thumbs or sum(map(len, server._thumbs.values())) <= 1000


def test_thumbnail_normalizes_16bit_grayscale_like_training(tmp_path, monkeypatch):
    import numpy as np

    path = tmp_path / "gray.png"
    # The two halves should remain distinct after conversion, instead of
    # clipping both 16-bit values to white.
    array = np.full((64, 128), 8192, dtype=np.uint16)
    array[:, 64:] = 49152
    Image.fromarray(array).save(path)
    monkeypatch.setattr(server, "user_file", lambda name: str(tmp_path / name))
    server._thumbs.clear()
    encoded = server._thumb(str(path), 64)
    assert encoded
    with Image.open(io.BytesIO(encoded)) as thumb:
        thumb = thumb.convert("L")
        assert thumb.size == (64, 32)
        assert abs(thumb.getpixel((8, 16)) - 32) <= 4
        assert abs(thumb.getpixel((56, 16)) - 191) <= 4


def test_thumbnail_keeps_transparency_and_upright_avif(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "user_file", lambda name: str(tmp_path / name))
    server._thumbs.clear()
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (80, 40), (10, 20, 30, 100)).save(path)
    with Image.open(io.BytesIO(server._thumb(str(path), 64))) as thumb:
        assert thumb.mode == "RGBA"
        assert thumb.getpixel((10, 10))[3] == 100
    path = tmp_path / "oriented.avif"
    image = Image.new("RGB", (80, 40), (20, 60, 120))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    from fizgig.utils.upright import open_upright
    expected = open_upright(path)
    expected.thumbnail((64, 64))
    assert _size(server._thumb(str(path), 64)) == expected.size


def test_thumbnail_16bit_png_keeps_exact_transparent_sample_and_bypasses_old_cache(tmp_path, monkeypatch):
    import hashlib
    import numpy as np

    path = tmp_path / "gray_alpha.png"
    # 256 and 257 both normalize to 8-bit grey 1, but tRNS matches only 256.
    array = np.repeat(np.array([[256, 257, 32768]], dtype=np.uint16), 16, axis=1)
    array = np.repeat(array, 16, axis=0)
    Image.fromarray(array).save(path, transparency=256)
    monkeypatch.setattr(server, "user_file", lambda name: str(tmp_path / name))
    server._thumbs.clear()

    disk = tmp_path / "thumb_cache"
    disk.mkdir()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, 32)
    old_key = hashlib.sha256(("thumb-v4|" + repr(key)).encode("utf-8")).hexdigest()
    Image.new("RGB", (32, 11), color="white").save(disk / (old_key + ".bin"), "JPEG")

    encoded = server._thumb(str(path), 32)
    with Image.open(io.BytesIO(encoded)) as thumb:
        assert thumb.format == "PNG" and thumb.mode == "RGBA"
        assert thumb.size == (32, 11)
        assert thumb.getpixel((4, 5))[3] == 0
        assert thumb.getpixel((16, 5)) == (1, 1, 1, 255)
        assert thumb.getpixel((27, 5)) == (128, 128, 128, 255)
    assert len(list(disk.glob("*.bin"))) == 2

    server._thumbs.clear()
    original_open = Image.open

    def forbid_source(source, *args, **kwargs):
        assert str(source) != str(path), "upgraded thumbnail should already be cached"
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", forbid_source)
    assert server._thumb(str(path), 32) == encoded
