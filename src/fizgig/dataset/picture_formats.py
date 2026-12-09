"""Still-picture training formats, without importing the trainer."""
from functools import cache
from importlib.util import find_spec

CORE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
AVIF_EXTENSION = ".avif"


@cache
def training_extensions() -> tuple[str, ...]:
    """Return lowercase extensions and register any installed JPEG XL readers."""
    jxl = False
    if find_spec("jxlpy") is not None:
        from jxlpy import JXLImagePlugin  # noqa: F401
        jxl = True
    if find_spec("pillow_jxl") is not None:
        import pillow_jxl  # noqa: F401
        jxl = True
    return (*CORE_EXTENSIONS, AVIF_EXTENSION, *((".jxl",) if jxl else ()))
