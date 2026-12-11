"""Windows taskbar integration for the Python-hosted desktop window.

The launcher EXE exits after starting Python; Explorer otherwise sees pythonw
as the owner of the live window. Set both its HWND icons and shell identity.
Only called on Windows; does not import pywebview or change server ownership.
"""
import ctypes as C
from ctypes import wintypes as W
from pathlib import Path
import os
import uuid

APP_ID = "fizgig.lora.studio"
ROOT = Path(__file__).resolve().parents[3]
_ICONS = {}  # HWND -> handles, retained for the lifetime of the window


class GUID(C.Structure):
    _fields_ = [("bytes", C.c_ubyte * 16)]

    @classmethod
    def parse(cls, text):
        return cls.from_buffer_copy(uuid.UUID(text).bytes_le)


class PROPERTYKEY(C.Structure):
    _fields_ = [("fmtid", GUID), ("pid", W.DWORD)]


class _Value(C.Union):
    _fields_ = [("text", C.c_wchar_p), ("storage", C.c_void_p * 2)]


class PROPVARIANT(C.Structure):
    _fields_ = [("vt", C.c_ushort), ("reserved", C.c_ushort * 3), ("value", _Value)]


FMT = "9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"
STORE = "886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"
HRESULT = C.c_long


def _check(hr):
    if hr < 0:
        raise OSError("Shell HRESULT 0x%08X" % (hr & 0xFFFFFFFF))


def _method(ptr, slot, result, *args):
    table = C.cast(ptr, C.POINTER(C.POINTER(C.c_void_p))).contents
    return C.WINFUNCTYPE(result, C.c_void_p, *args)(table[slot])


def _release(ptr):
    if ptr:
        _method(ptr, 2, W.ULONG)(ptr)


def _set(ptr, pid, text):
    key = PROPERTYKEY(GUID.parse(FMT), pid)
    buf = C.create_unicode_buffer(text)
    value = PROPVARIANT()
    value.vt = 31  # VT_LPWSTR; SetValue copies the string
    value.value.text = C.cast(buf, C.c_wchar_p)
    _check(_method(ptr, 6, HRESULT, C.POINTER(PROPERTYKEY),
                   C.POINTER(PROPVARIANT))(ptr, C.byref(key), C.byref(value)))


def _init():
    ole = C.windll.ole32
    ole.CoInitializeEx.argtypes = [C.c_void_p, W.DWORD]
    ole.CoInitializeEx.restype = HRESULT
    hr = ole.CoInitializeEx(None, 2)
    if hr < 0 and (hr & 0xFFFFFFFF) != 0x80010106:  # RPC_E_CHANGED_MODE: already initialized
        _check(hr)
    return ole, hr >= 0


def set_process_identity():
    fn = C.windll.shell32.SetCurrentProcessExplicitAppUserModelID
    fn.argtypes = [C.c_wchar_p]
    fn.restype = HRESULT
    _check(fn(APP_ID))


def _find_window():
    user = C.windll.user32
    callback = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    user.EnumWindows.argtypes = [callback, W.LPARAM]
    user.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
    user.GetWindowTextW.argtypes = [W.HWND, W.LPWSTR, C.c_int]
    user.IsWindowVisible.argtypes = [W.HWND]
    found = []

    @callback
    def each(hwnd, _):
        pid = W.DWORD()
        user.GetWindowThreadProcessId(hwnd, C.byref(pid))
        if pid.value == os.getpid() and user.IsWindowVisible(hwnd):
            title = C.create_unicode_buffer(512)
            user.GetWindowTextW(hwnd, title, len(title))
            if title.value == "Fizgig" or title.value.startswith("Fizgig — "):
                found.append(hwnd)
                return False
        return True

    user.EnumWindows(each, 0)
    return found[0] if found else None


def apply_window():
    hwnd = _find_window()
    if not hwnd:
        raise RuntimeError("Fizgig HWND is not visible yet")
    ico = ROOT / "native" / "fizgig.ico"
    exe = ROOT / "Fizgig.exe"
    user = C.windll.user32
    user.LoadImageW.argtypes = [W.HINSTANCE, W.LPCWSTR, W.UINT, C.c_int, C.c_int, W.UINT]
    user.LoadImageW.restype = W.HANDLE
    user.SendMessageTimeoutW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM, W.UINT, W.UINT, C.POINTER(C.c_size_t)]
    user.SendMessageTimeoutW.restype = W.LPARAM
    user.GetSystemMetrics.argtypes = [C.c_int]
    # WM_SETICON (small and large); do not depend on pywebview's icon option on Windows.
    if hwnd not in _ICONS:
        handles = []
        for cx, cy in ((49, 50), (11, 12)):
            handle = user.LoadImageW(None, str(ico), 1, user.GetSystemMetrics(cx),
                                     user.GetSystemMetrics(cy), 0x10)  # LR_LOADFROMFILE
            if handle:
                handles.append(handle)
            else:
                handles.append(None)
        _ICONS[hwnd] = handles
    for kind, handle in enumerate(_ICONS[hwnd]):
        if handle:
            result = C.c_size_t()
            user.SendMessageTimeoutW(hwnd, 0x80, kind, handle, 2, 2000, C.byref(result))
    # Set relaunch metadata before the window-specific ID. Pinning the live
    # window now targets Fizgig.exe, rather than the Python interpreter.
    if not exe.is_file():
        return
    ole, uninit = _init()
    store = C.c_void_p()
    try:
        fn = C.windll.shell32.SHGetPropertyStoreForWindow
        fn.argtypes = [W.HWND, C.POINTER(GUID), C.POINTER(C.c_void_p)]
        fn.restype = HRESULT
        _check(fn(hwnd, C.byref(GUID.parse(STORE)), C.byref(store)))
        for pid, text in ((2, '"' + str(exe) + '" --desktop'),
                          (3, str(exe) + ",-1"), (4, "Fizgig Advanced"), (5, APP_ID)):
            _set(store, pid, text)
        _check(_method(store, 7, HRESULT)(store))
    finally:
        _release(store)
        if uninit:
            ole.CoUninitialize()


def set_shortcut_identity(path):
    """Stamp a normal .lnk with the same AppUserModelID as the live window."""
    ole, uninit = _init()
    persist = C.c_void_p()
    store = C.c_void_p()
    try:
        fn = ole.CoCreateInstance
        fn.argtypes = [C.POINTER(GUID), C.c_void_p, W.DWORD, C.POINTER(GUID), C.POINTER(C.c_void_p)]
        fn.restype = HRESULT
        _check(fn(C.byref(GUID.parse("00021401-0000-0000-C000-000000000046")), None, 1,
                  C.byref(GUID.parse("0000010b-0000-0000-C000-000000000046")), C.byref(persist)))
        # IPersistFile::Load, then IUnknown::QueryInterface for IPropertyStore.
        _check(_method(persist, 5, HRESULT, C.c_wchar_p, W.DWORD)(persist, str(path), 2))
        _check(_method(persist, 0, HRESULT, C.POINTER(GUID), C.POINTER(C.c_void_p))(
            persist, C.byref(GUID.parse(STORE)), C.byref(store)))
        _set(store, 5, APP_ID)
        _check(_method(store, 7, HRESULT)(store))
        _check(_method(persist, 6, HRESULT, C.c_wchar_p, W.BOOL)(persist, str(path), True))
    finally:
        _release(store)
        _release(persist)
        if uninit:
            ole.CoUninitialize()
