"""Native launcher bootstrap. No torch imports; delegates server ownership to Fizgig."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / 'src/fizgig/web/static'
MODES = ('desktop', 'browser', 'headless')
_profile = None


def _profile_mark(phase):
    if _profile is not None:
        _profile.mark(phase)


def launcher_prefs():
    try:
        data = Path(os.environ.get('FIZGIG_USER_DATA') or ROOT / 'user_data')
        prefs = json.loads((data / 'prefs.json').read_text(encoding='utf-8'))
        return prefs if isinstance(prefs, dict) else {}
    except (OSError, ValueError):
        return {}


def default_mode(prefs=None):
    mode = (launcher_prefs() if prefs is None else prefs).get('launch_mode')
    return mode if mode in MODES else 'desktop'


def command(mode, extra):
    exe = Path(sys.executable)
    if os.name == 'nt':
        exe = exe.with_name('pythonw.exe' if mode == 'desktop' else 'python.exe')
    return [str(exe), str(ROOT / 'fizgig.py')] + ([] if mode == 'desktop' else ['--web'] + (['--open'] if mode == 'browser' else [])) + extra


def is_rocm():
    # Check the installed package, not a potentially stale config from an old venv.
    from importlib.util import find_spec
    spec = find_spec('torch')
    if spec and spec.origin:
        try:
            import re
            version = Path(spec.origin).with_name('version.py').read_text(encoding='utf-8')
            return bool(re.search(r"^hip\s*(?::[^=\n]+)?\s*=\s*['\"]", version, re.M))
        except OSError:
            pass
    return False


def prepared():
    mode, extra = json.loads(os.environ.pop('FIZGIG_NATIVE_ARGS'))
    cmd = command(mode, extra)
    if os.name != 'nt':
        os.execv(cmd[0], cmd)
    return subprocess.call(cmd, cwd=ROOT)


def desktop_splash_enabled(mode, no_splash, platform=None):
    """The Windows EXE experiment is optional; browser/headless behavior stays unchanged."""
    return (platform or os.name) == 'nt' and mode == 'desktop' and not no_splash


def round_desktop_splash(window, radius=8):
    """Clip the actual Win32 splash frame, not just the canvas background."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        from ctypes import wintypes
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        gdi32.CreateRoundRectRgn.argtypes = [ctypes.c_int] * 6
        gdi32.CreateRoundRectRgn.restype = wintypes.HRGN
        user32.SetWindowRgn.argtypes = [wintypes.HWND, wintypes.HRGN, wintypes.BOOL]
        user32.SetWindowRgn.restype = ctypes.c_int
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL
        hwnd = user32.GetAncestor(window.winfo_id(), 2)  # GA_ROOT: Tk's outer frame
        rect = wintypes.RECT()
        if not hwnd or not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return
        w, h = rect.right-rect.left, rect.bottom-rect.top
        if min(w, h) <= radius*2:
            return
        region = gdi32.CreateRoundRectRgn(0, 0, w, h, radius*2, radius*2)
        if region and not user32.SetWindowRgn(hwnd, region, True):
            gdi32.DeleteObject(region)  # Windows owns the region only on success
    except Exception:
        pass  # cosmetic only: a square splash is better than delaying startup


def splash(proc, ready, desktop=False, prefs=None):
    """Best effort. The child keeps running if Tk/display is unavailable or the splash is dismissed."""
    try:
        import tkinter as tk
        import tkinter.font as tkfont
        data = json.loads((STATIC / 'pigeon-frames.json').read_text(encoding='utf-8'))
        window = tk.Tk()
        _profile_mark("launcher.tk-ready")
    except Exception:
        return
    try:
        window.withdraw()
        window.title('Starting Fizgig Advanced')
        bg = '#0d0c10' if desktop else '#0e0d11'
        window.configure(bg=bg)
        window.resizable(False, False)
        sw, sh = window.winfo_screenwidth(), window.winfo_screenheight()
        if desktop:
            # Independent centered splash; never change the saved main window.
            scale = min(1.0, sw/630, sh/715)
            w, h = max(1, round(630*scale)), max(1, round(715*scale))
            x, y = max(0, (sw-w)//2), max(0, (sh-h)//2)
            window.overrideredirect(True)
            window.attributes('-topmost', True)
            window.bind('<Escape>', lambda _e: window.destroy())
            window.bind('<Button-1>', lambda _e: window.destroy())
            window.geometry('%dx%d+%d+%d' % (w,h,x,y))
            cw = min(459*scale, w*.8, h*.70)/data['cols']
            rh = cw*1.5
            canvas = tk.Canvas(window, width=w, height=h, bg=bg, highlightthickness=0)
            canvas.pack(fill='both', expand=True)
            x0 = (w-cw*data['cols'])/2
            y0 = (h-rh*data['rows']-90*scale)/2
            font = tkfont.Font(family='Consolas', size=-max(1,round(rh)))
            canvas.create_text(w/2, y0+rh*data['rows']+40*scale, text='Starting Fizgig…',
                               fill='#c7bfcf', font=('TkDefaultFont',-max(1,round(22*scale))))
        else:
            window.geometry('430x475+%d+%d' % (max(0,(sw-430)//2),max(0,(sh-475)//2)))
            font = tkfont.Font(family='Consolas' if os.name == 'nt' else 'DejaVu Sans Mono', size=-10)
            canvas = tk.Canvas(window, width=410, height=400, bg=bg, highlightthickness=0)
            canvas.pack(pady=(15,0))
            tk.Label(window, text='Starting Fizgig Advanced...', bg=bg, fg='#c7bfcf', font=('TkDefaultFont',11)).pack(pady=8)
            cw, rh = font.measure('0'), min(font.metrics('linespace'),10)
            x0, y0 = (410-cw*data['cols'])/2, (400-rh*data['rows'])/2
        frames, palette = data['frames'], data['palette']
        cells = [[canvas.create_text(x0+c*cw, y0+r*rh, anchor='nw', font=font, text='') for c in range(data['cols'])] for r in range(data['rows'])]
        start = time.monotonic()
        previous = None
        def draw(i):
            nonlocal previous
            if i != previous:
                frame = frames[i]
                old = frames[previous] if previous is not None else None
                for r, row in enumerate(frame['text']):
                    for c, ch in enumerate(row):
                        color = frame['colors'][r][c]
                        if old is None or ch != old['text'][r][c] or color != old['colors'][r][c]:
                            canvas.itemconfigure(cells[r][c], text=ch if ch != ' ' else '', fill=palette[color])
                previous = i
        def tick():
            if ready.exists() or proc.poll() is not None or time.monotonic()-start > (60 if desktop else 150):
                window.destroy(); return
            draw(int((time.monotonic()-start)*1000/data['duration_ms']) % len(frames))
            # Poll handoff independently of the animation, so the splash never
            # holds the real app for another 250 ms frame.
            window.after(20 if desktop else data['duration_ms'], tick)
        # Prepare the full-size first frame before mapping the splash window.
        if ready.exists() or proc.poll() is not None:
            window.destroy(); return
        draw(0)
        if ready.exists() or proc.poll() is not None:
            window.destroy(); return
        start = time.monotonic()
        if desktop:
            def mapped(event):
                if event.widget is window:
                    if os.environ.get("FIZGIG_PARALLEL_WEBVIEW") == "1":
                        try:
                            Path(str(ready) + ".mapped").touch()
                        except OSError:
                            pass  # desktop falls back to direct navigation
                    round_desktop_splash(window, max(1, round(8*scale)))
            window.bind("<Map>", mapped)
        window.deiconify()
        _profile_mark("launcher.splash-mapped")
        tick(); window.mainloop()
        _profile_mark("launcher.splash-dismissed")
    except Exception:
        try: window.destroy()
        except Exception: pass


def main():
    if sys.argv[1:] == ['--prepared'] and 'FIZGIG_NATIVE_ARGS' in os.environ:
        return prepared()
    global _profile
    if os.environ.get("FIZGIG_STARTUP_PROFILE") == "1":
        # Load the standalone stdlib profiler without importing Fizgig's ROCm
        # initialization before the native launcher selects its GPU backend.
        import importlib.util
        spec = importlib.util.spec_from_file_location("_native_startup_profile", ROOT / "src/fizgig/startup_profile.py")
        _profile = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_profile)
        _profile.mark("launcher.entry")
    parser = argparse.ArgumentParser(description='Fizgig Advanced native launcher')
    group = parser.add_mutually_exclusive_group()
    for mode in MODES:
        group.add_argument('--'+mode, dest='mode', action='store_const', const=mode)
    parser.add_argument('--no-splash', action='store_true')
    args, extra = parser.parse_known_args()
    prefs = launcher_prefs()
    mode = args.mode or default_mode(prefs)
    _profile_mark("launcher.preferences-read")
    if mode == 'desktop' and extra:
        parser.error('Server options require --browser or --headless')
    env = dict(os.environ)
    env.pop('FIZGIG_SPLASH_READY', None)
    cmd = command(mode, extra)
    rocm = is_rocm()
    _profile_mark("launcher.backend-detected")
    if rocm:
        env['FIZGIG_NATIVE_ARGS'] = json.dumps([mode, extra])
        if os.name == 'nt':
            cmd = [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', 'Launch Fizgig AMD.bat']
        else:
            cmd = ['bash', str(ROOT / 'launch_fizgig_amd.sh')]
    if mode == 'headless':
        if _profile is not None:
            _profile.mark("launcher.headless-exec")
            _profile.flush()
        if os.name != 'nt':
            os.execvpe(cmd[0], cmd, env)
        return subprocess.call(cmd, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
    data_dir = ROOT / 'user_data'; data_dir.mkdir(exist_ok=True)
    log = data_dir / 'native-launch.log'
    with tempfile.TemporaryDirectory(prefix='fizgig-start-') as tmp:
        ready = Path(tmp) / 'ready'
        desktop_splash = desktop_splash_enabled(mode, args.no_splash)
        external_splash = desktop_splash or (mode == 'browser' and not args.no_splash)
        if external_splash:
            env['FIZGIG_SPLASH_READY'] = str(ready)
        flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
        with log.open('ab') as output:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output, stderr=output, **flags)
        _profile_mark("launcher.child-launched")
        if external_splash:
            splash(proc, ready, desktop=desktop_splash, prefs=prefs)
        if _profile is not None:
            _profile.flush()
        if proc.poll() not in (None, 0):
            raise RuntimeError('Fizgig could not start. See '+str(log))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc), 'Fizgig Advanced', 0x10)
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(1)
