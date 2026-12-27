"""What the web page is built from: every registered family's description and its form (fizgig.families.form).

Nothing here names a family or a setting. A family that registers, or an option, preset or model file added to a
description, reaches the page with no change here or in the page.
"""
import dataclasses
from fizgig import startup_profile
from typing import Any, Dict

from fizgig.families import form
from fizgig.families.registry import training_families
from fizgig.utils.gpu_backend import mps_requested
from fizgig.web import macos


def _jsonable(obj: Any) -> Any:
    """Anything a FamilyDescription holds (nested dataclasses, tuples, dicts) as plain JSON data. Walks
    dataclasses.fields() instead of naming fields, so a field added to a description reaches the page by itself."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def describe_family(f) -> Dict[str, Any]:
    """One family for the page: its description, its form and the Preferences files a run reads."""
    f = macos.browser_family(f)
    data = _jsonable(f)
    data["presets"] = [{"name": name, "values": _jsonable(vals)} for name, vals in macos.builtin_presets(f)]
    data["form"] = form.form(f)
    data["model_keys"] = form.model_keys(f)
    return data


def describe_refmod(h3, ref_dit_set=False) -> Dict[str, Any]:
    """MiniMax H3 RefMod for the page (fizgig/families/refmod.py): not a family description - it runs on H3's files
    and makes a mod, not a LoRA - so it is described here: its form, presets and H3's model files."""
    from fizgig.families import refmod
    f = form.refmod_form(h3, ref_dit_set)
    return {"key": refmod.KEY, "display_name": refmod.LABEL, "gui_label": refmod.LABEL, "media": ["photo", "clip", "voice"],
            "model_files": _jsonable(h3.model_files), "model_keys": form.model_keys(h3), "model_note": "",
            "lora_name_suffix": refmod.LORA_NAME_SUFFIX, "is_refmod": True, "prefs_skip": True, "no_pause": True,
            "form": f, "presets": f["presets"]}


def get_schema(ref_dit_set=False) -> Dict[str, Any]:
    """Every training family, in the registry's order, read fresh on each call; RefMod right after MiniMax H3, the
    family whose files it runs on (as the desktop lists it)."""
    fams, raw = [], list(training_families())
    for f in raw:
        fams.append(describe_family(f))
        if f.key == "minimax":
            fams.append(describe_refmod(f, ref_dit_set))
    from fizgig.web.news import NEWS
    schema = {"families": fams, "order": [f["key"] for f in fams], "news": NEWS}
    if mps_requested():
        macos.configure_schema(schema)
    return schema


# Share only the startup warm result, keyed by the actual reference-DiT
# preference. A later ordinary schema request still builds a fresh schema.
import copy
import threading
import time

_startup_lock = threading.Lock()
_startup_result = None
_startup_until = 0.0
_startup_armed_until = 0.0


def arm_startup_schema():
    global _startup_result, _startup_until, _startup_armed_until
    with _startup_lock:
        _startup_result = None
        _startup_until = 0.0
        _startup_armed_until = time.monotonic() + 60


def _build_startup_schema(key):
    began = time.monotonic()
    result = get_schema(ref_dit_set=key)
    startup_profile.mark("server.schema-build", duration_ms=(time.monotonic()-began)*1000)
    return result


def warm_startup_schema(ref_dit_set=False):
    global _startup_result, _startup_until
    key = bool(ref_dit_set)
    with _startup_lock:
        if _startup_result is not None and _startup_result[0] == key and time.monotonic() < _startup_until:
            return
        # Failure never publishes a partial result.
        if time.monotonic() >= _startup_armed_until:
            return
        result = _build_startup_schema(key)
        _startup_result = (key, result)
        _startup_until = _startup_armed_until


def initial_schema(ref_dit_set=False):
    global _startup_result, _startup_until
    key = bool(ref_dit_set)
    result = None
    with _startup_lock:
        if _startup_result is not None and _startup_result[0] == key and time.monotonic() < _startup_until:
            result = _startup_result[1]
            _startup_until = min(_startup_until, time.monotonic() + 2)
            startup_profile.mark("server.schema-reused")
        else:
            _startup_result = None
            if time.monotonic() < _startup_armed_until:
                result = _build_startup_schema(key)
                _startup_result = (key, result)
                _startup_until = min(_startup_armed_until, time.monotonic() + 2)
    # Published schema objects are immutable; ordinary requests need no startup lock.
    if result is not None:
        return copy.deepcopy(result)
    return get_schema(ref_dit_set=key)
