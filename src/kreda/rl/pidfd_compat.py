
from __future__ import annotations

import ctypes
import os
import platform
import signal
import sys


def _syscall(number, *args):
    
    
    if (sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8
            or platform.machine().lower() not in {"x86_64", "aarch64"}):
        raise RuntimeError("pidfd syscall fallback requires Linux x86_64/aarch64")
    library = ctypes.CDLL(None, use_errno=True)
    call = library.syscall
    call.restype = ctypes.c_long
    call.argtypes = [ctypes.c_long]
    values = [ctypes.c_void_p() if arg is None else ctypes.c_long(int(arg)) for arg in args]
    result = call(ctypes.c_long(number), *values)
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def open_pidfd(pid):
    native = getattr(os, "pidfd_open", None)
    return native(pid) if callable(native) else _syscall(434, pid, 0)


def send_pidfd(descriptor, sig):
    native = getattr(signal, "pidfd_send_signal", None)
    if callable(native):
        native(descriptor, sig)
    else:
        _syscall(424, descriptor, sig, None, 0)


def check_support():
    
    details = {"python_pidfd_open": callable(getattr(os, "pidfd_open", None)),
               "python_pidfd_send_signal": callable(getattr(signal, "pidfd_send_signal", None)),
               "machine": platform.machine(), "kernel": platform.release()}
    try:
        descriptor = open_pidfd(os.getpid())
        try:
            send_pidfd(descriptor, 0)
        finally:
            os.close(descriptor)
    except (OSError, RuntimeError, AttributeError) as error:
        raise RuntimeError(f"pidfd self-check failed before handoff: {details}; {error}") from error
    print(f"PIDFD_SELF_CHECK_OK {details}", flush=True)
    return details
