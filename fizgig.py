"""Fizgig: the web UI in its own app window (--app), or served for a web browser
(--web; --open opens it). macOS defaults to the browser. See python fizgig.py --web --help."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

# Set before anything imports torch, and inherited by every caching and training run started from here:
# - CUDA's allocator grows and shrinks segments instead of fragmenting under the workbench's load / preview / swap
#   churn (not on Windows, whose allocator rejects the option). An existing value wins; FIZGIG_NO_EXPANDABLE=1 opts
#   out.
# - Intel OpenMP's thread pool sleeps instead of spinning 200 ms after every parallel region: training's small
#   per-step CPU work kept every core at 100% doing nothing (#18).
#   ROCm reads its own name, PYTORCH_HIP_ALLOC_CONF, and ignores the CUDA one (#341).
if sys.platform == "darwin":
    os.environ.setdefault("FIZGIG_GPU_BACKEND", "mps")
elif sys.platform != "win32" and os.environ.get("FIZGIG_NO_EXPANDABLE") != "1":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if os.environ.get("FIZGIG_GPU_BACKEND") == "rocm":
        os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from fizgig import user_data  # noqa: E402
from fizgig import startup_profile  # noqa: E402
startup_profile.mark("python.package-imported")
user_data.migrate()                       # Fizgig 7's loose files into user_data (once; nothing to do after)


def main():
    if sys.platform == "darwin" and not {"--app", "--web"}.intersection(sys.argv[1:]):
        sys.argv[1:1] = ["--web", "--open"]
    if "--web" in sys.argv[1:]:
        startup_profile.mark("server.import-start")
        from fizgig.web.server import main as web
        startup_profile.mark("server.import-complete")
        return web()
    startup_profile.mark("desktop.import-start")
    from fizgig.web.app_window import main as app
    startup_profile.mark("desktop.import-complete")
    return app()


if __name__ == "__main__":
    sys.exit(main())
