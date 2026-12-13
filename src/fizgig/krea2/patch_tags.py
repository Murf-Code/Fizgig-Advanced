"""Caption policy specific to the FaPS research queue."""
from fizgig.dataset.caption_file import read_caption


def without_style_trigger(text):
    """Drop the retired tag, including case variants, preserving all other tags."""
    parts = text.strip().split(",")
    if any(part.strip().casefold() == "ferwildir" for part in parts):
        return ", ".join(part.strip() for part in parts if part.strip().casefold() not in ("", "ferwildir"))
    return text.strip()


def image_tags(path):
    return without_style_trigger(read_caption(str(path))) if path.is_file() else ""
