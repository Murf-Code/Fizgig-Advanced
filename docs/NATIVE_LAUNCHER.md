# Native Fizgig Advanced launcher

Windows x64: double-click `Fizgig.exe` in the repository root. Linux x64: run `./fizgig` (requires glibc 2.34 or newer). The wrapper uses the installed virtual environment rather than bundling Python, CUDA or the trainer. A normal git pull includes both binaries and the animation. Install/update registers a per-user shortcut; existing batch and shell launchers remain fallbacks.

Modes: `--desktop`, `--browser`, `--headless`. Without a flag, the Launch mode preference is used (desktop by default). Browser and headless accept the existing server options such as `--port 8081`. Headless starts no splash or browser; on Windows it opens a console. `--no-splash` skips the early splash. Browser mode retains the existing server lifetime; closing a tab does not stop training. The desktop window retains its existing close/queue handling. AMD installs use the existing ROCm environment scripts.

The early startup window plays colored text frames reconstructed from the uploaded GIF at 250 ms/frame, including estimated punctuation and digit shapes. The source GIF is preserved byte-for-byte and used on the web UI boot cover. Raster-to-character reconstruction is approximate. The splash closes on process exit, desktop window visibility, browser opening, or after a safety timeout; missing Tk/display skips it without preventing launch. Startup logs are in `user_data/native-launch.log`.

Build from source: Linux `./native/build.sh`; Windows x64 Developer PowerShell `./native/build-windows.ps1`. Non-x64 Linux users should use the shell launcher or compile locally. The bundled Windows binary is unsigned. Desktop and browser launch behavior must be smoke-tested on real Windows and Linux installations before WIP merge.
