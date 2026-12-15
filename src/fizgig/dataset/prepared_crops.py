"""Explicitly prepared, editable crops. Automatic training never writes here."""
import json
import math
from pathlib import Path
import re
import tempfile
import uuid

DIR = "fizgig_training_crops"
MANIFEST = "prepared.json"
REVISION_KEY = "__prepared_crop_revision"


def atomic_json(path, value):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".prepared-", suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, ensure_ascii=False, indent=2)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read(folder):
    if not folder:
        return None
    root = Path(folder) / DIR
    try:
        data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        rev = data["revision"]
        if not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{32}", rev):
            return None
        directory = root / rev / "images"
        if not directory.is_dir() or not directory.resolve().is_relative_to(root.resolve()):
            return None
        if not isinstance(data["records"], list) or not isinstance(data["settings"], dict):
            return None
        return dict(data, folder=str(directory), root=str(Path(folder).resolve()))
    except (OSError, ValueError, TypeError, KeyError):
        return None


def status(folder):
    data = read(folder)
    if not data:
        return {"prepared": False}
    return {"prepared": True, "folder": data["folder"], "revision": data["revision"],
            "settings": data["settings"], "count": len(list(Path(data["folder"]).glob("fgrare_*.png")))}


def setup_defaults(folder, values):
    """Apply once per prepared revision; never force the user to keep toggles on."""
    data = read(folder)
    if not data:
        return {REVISION_KEY: ""} if values.get(REVISION_KEY) else {}
    token = data["root"] + "|" + data["revision"]
    if values.get(REVISION_KEY) == token:
        return {}
    settings = data["settings"]
    return {REVISION_KEY: token, "DETAIL_CROPPING": bool(settings["detail"]),
            "RARE_TARGETING": bool(settings["rare"]), "RARE_CROP_LEVEL": str(settings["level"]),
            "VERIFY_CROPS": bool(settings["verify"])}


def new_plan(folder, options, model):
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError("Choose the training folder first.")
    detail, rare = options.get("detail") is True, options.get("rare") is True
    if not (detail or rare):
        raise ValueError("Enable detail or rare crops.")
    try:
        mp, base = float(options.get("mp", 1)), float(options.get("base_mp", 1))
        level = int(options.get("level", 1))
    except (TypeError, ValueError):
        raise ValueError("Invalid crop resolution or rare crop count.")
    if not (math.isfinite(mp) and math.isfinite(base) and 0 < mp <= 16 and 0 < base <= 16 and 1 <= level <= 4):
        raise ValueError("Invalid crop resolution or rare crop count.")
    ext = str(options.get("ext") or ".txt")
    if not re.fullmatch(r"\.[a-zA-Z0-9_]{1,20}", ext):
        raise ValueError("Invalid caption extension.")
    revision = uuid.uuid4().hex
    root = folder / DIR / revision
    root.mkdir(parents=True)
    settings = dict(detail=detail, rare=rare, verify=options.get("verify") is not False,
                    level=level, mp=mp, base_mp=base, ext=ext)
    cfg = dict(stages=[{"mp": base}], detail=detail, rare=rare, verify=settings["verify"],
               rare_crop_level=level, rare_crop_policy="additive-v2", crop_recaption={"model": model},
               sources=[dict(folder=str(folder), target=str(root / "images"), mp=mp,
                             ext=ext, trigger=str(options.get("trigger") or ""))])
    plan = root / "prepare.json"
    atomic_json(plan, cfg)
    return plan, revision, settings


def publish(folder, plan, revision, settings):
    records = json.loads(Path(plan).with_suffix(".audit.json").read_text(encoding="utf-8"))
    atomic_json(Path(folder) / DIR / MANIFEST, dict(revision=revision, settings=settings, records=records))
    return status(folder)


def covered(data, detail, rare):
    settings = (data or {}).get("settings", {})
    return bool(detail and settings.get("detail")), bool(rare and settings.get("rare"))


def picks(data, source, detail, rare, level, ext):
    """Read reviewed pixels and captions as they exist now, not the generated text.
    Deleted crops remain deleted. The original source must be eligible in the run.
    """
    if not data:
        return []
    folder = Path(data["folder"])
    source = Path(source)
    result = []
    rare_count = 0
    for row in data["records"]:
        if Path(row["source"]).name != source.name:
            continue
        for item in row.get("exposures", ()):
            kind = item.get("kind")
            if kind == "detail" and not detail or kind == "rare" and (not rare or rare_count >= level):
                continue
            if kind not in ("detail", "rare"):
                continue
            stem = item.get("key", "")
            if not re.fullmatch(r"fgrare_[0-9a-f]{24}", stem):
                continue
            image = folder / (stem + ".png")
            if not image.is_file():
                continue
            if not image.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Prepared crop points outside its folder.")
            caption = image.with_suffix(data["settings"]["ext"])
            if not caption.is_file() or not caption.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"Prepared crop {image.name} needs a caption in Caption Workbench.")
            text = caption.read_text(encoding="utf-8-sig").strip()
            if not text:
                raise ValueError(f"Prepared crop {image.name} has an empty caption.")
            result.append(dict({k: v for k, v in item.items() if k != "key"},
                               caption=text, prepared_image=str(image), prepared=True))
            rare_count += kind == "rare"
    return result
