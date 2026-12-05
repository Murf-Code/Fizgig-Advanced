"""Optional splash handoff; never affects server or training."""
import os
from pathlib import Path


def ready(*_args):
    name = os.environ.pop("FIZGIG_SPLASH_READY", "")
    if name:
        try:
            Path(name).touch()
        except OSError:
            pass
