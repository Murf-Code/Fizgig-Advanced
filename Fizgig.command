#!/bin/bash
# Run from Terminal with "bash Fizgig.command" or open in Finder.
set -e
cd "$(dirname "$0")"

if [[ "$(uname -s)" != Darwin ]]; then
    echo "This launcher is for macOS. See docs/INSTALL.md for Windows and Linux."
    exit 1
fi

if [[ ! -x venv/bin/python || ! -f venv/.mps-ready ]]; then
    # Finder may start Terminal without Homebrew or python.org on PATH.
    export PATH="$PATH:/opt/homebrew/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin"
    if ! command -v python3.12 >/dev/null; then
        echo "Install Python 3.12 for Apple Silicon, then reopen Fizgig.command."
        echo "With Homebrew, run  brew install python@3.12"
        exit 1
    fi
    python3.12 install_fizgig.py
fi

if [[ "${1:-}" == --check ]]; then
    exec venv/bin/python checks/macos_sdxl_smoke.py
fi
if [[ "${1:-}" == --validate ]]; then
    shift
    exec venv/bin/python checks/macos_e2e.py "$@"
fi
if [[ "${1:-}" == --anima-root ]]; then
    if [[ ! -d "${2:-}" ]]; then
        echo "Pass the models directory after --anima-root."
        exit 2
    fi
    FIZGIG_ANIMA_MODELS="$(cd "$2" && pwd)"
    export FIZGIG_ANIMA_MODELS
    shift 2
fi
exec venv/bin/python fizgig.py --web --open "$@"
