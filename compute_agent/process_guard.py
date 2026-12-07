# -*- coding: utf-8 -*-
"""
OS-level child process lifetime guard for myrvc Compute Agent.

On Windows, attaches every spawned child process (webui.py, train.py, song_pipeline_cli.py,
and all of their grandchildren) to a Win32 Job Object configured with
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE. Even if the parent Compute Agent is killed via
CMD window close (X), Ctrl+C -> Y, Task Manager, taskkill /F, or crash, the Windows kernel
immediately terminates the entire child process tree and frees ports (7897) and GPU VRAM.
"""
from __future__ import annotations

import ctypes
import os
import socket
import subprocess
import sys
import threading
from typing import Callable, Optional

_JOB_LOCK = threading.Lock()
_JOB_HANDLE: Optional[int] = None
_JOB_INIT_ATTEMPTED = False
_CTRL_HANDLER_REF = None  # Keep C callback alive for process lifetime

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9

if os.name == "nt":
    from ctypes import wintypes

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _PHANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    _kernel32.SetConsoleCtrlHandler.argtypes = [_PHANDLER_ROUTINE, wintypes.BOOL]
    _kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL


def _get_windows_job_handle() -> Optional[int]:
    global _JOB_HANDLE, _JOB_INIT_ATTEMPTED
    if os.name != "nt":
        return None
    with _JOB_LOCK:
        if _JOB_HANDLE:
            return _JOB_HANDLE
        if _JOB_INIT_ATTEMPTED:
            return None
        _JOB_INIT_ATTEMPTED = True
        try:
            h_job = _kernel32.CreateJobObjectW(None, None)
            if not h_job:
                err = ctypes.get_last_error()
                print(f"[WARN] CreateJobObjectW failed (winerr={err})", file=sys.stderr)
                return None
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = _kernel32.SetInformationJobObject(
                h_job,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                err = ctypes.get_last_error()
                _kernel32.CloseHandle(h_job)
                print(f"[WARN] SetInformationJobObject failed (winerr={err})", file=sys.stderr)
                return None
            _JOB_HANDLE = int(h_job)
            return _JOB_HANDLE
        except Exception as exc:
            print(f"[WARN] Failed to initialize Windows Job Object: {exc}", file=sys.stderr)
            return None


def assign_child_to_kill_on_close(proc: subprocess.Popen) -> bool:
    """Bind a newly spawned child subprocess to the parent's Kill-on-Close Windows Job Object."""
    if os.name != "nt" or proc is None:
        return False
    h_job = _get_windows_job_handle()
    if not h_job:
        return False
    h_proc = getattr(proc, "_handle", None)
    if not h_proc:
        return False
    try:
        ok = _kernel32.AssignProcessToJobObject(h_job, int(h_proc))
        if not ok:
            err = ctypes.get_last_error()
            # ERROR_ACCESS_DENIED (5) can happen only if child already exited or runs on legacy non-nested OS
            if proc.poll() is None:
                print(f"[WARN] AssignProcessToJobObject(pid={proc.pid}) failed (winerr={err})", file=sys.stderr)
            return False
        return True
    except Exception as exc:
        print(f"[WARN] AssignProcessToJobObject(pid={proc.pid}) error: {exc}", file=sys.stderr)
        return False


def install_console_ctrl_cleanup(cleanup_fn: Callable[[], None]) -> bool:
    """
    Install a Windows Console Control Handler to gracefully clean children on
    CTRL_CLOSE_EVENT (window X button), CTRL_BREAK_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT.
    Returns False from the handler so the default termination continues immediately afterward.
    """
    global _CTRL_HANDLER_REF
    if os.name != "nt":
        return False
    # CTRL_CLOSE_EVENT=2, CTRL_LOGOFF_EVENT=5, CTRL_SHUTDOWN_EVENT=6
    try:
        def _handler(ctrl_type: int) -> bool:
            if ctrl_type in (2, 5, 6):
                try:
                    cleanup_fn()
                except Exception:
                    pass
            return False

        cb = _PHANDLER_ROUTINE(_handler)
        if _kernel32.SetConsoleCtrlHandler(cb, True):
            _CTRL_HANDLER_REF = cb
            return True
        return False
    except Exception:
        return False


def kill_stale_managed_webui_pid(pid: Optional[int], webui_port: int) -> bool:
    """
    Best-effort cleanup of a stale `webui.py` process recorded in agent_state.json from an older run.
    Verifies the PID's command line actually contains `webui.py` and `--port <webui_port>` before killing,
    so an unrelated recycled PID is never touched.
    """
    if not pid or int(pid) <= 0:
        return False
    pid_i = int(pid)
    try:
        import psutil  # type: ignore

        if not psutil.pid_exists(pid_i):
            return False
        p = psutil.Process(pid_i)
        cmdline = " ".join(p.cmdline() or []).lower()
        if "webui.py" not in cmdline or str(int(webui_port)) not in cmdline:
            return False
    except ImportError:
        if os.name == "nt":
            try:
                ps_cmd = (
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid_i}').CommandLine"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                cmdline = (res.stdout or "").lower()
                if "webui.py" not in cmdline or str(int(webui_port)) not in cmdline:
                    return False
            except Exception:
                return False
        else:
            return False
    except Exception:
        return False

    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid_i), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            os.kill(pid_i, 15)
        return True
    except Exception:
        return False


def is_pid_running(pid: Optional[int]) -> bool:
    """Return True if the given OS PID is currently alive."""
    if not pid or int(pid) <= 0:
        return False
    pid_i = int(pid)
    if os.name == "nt":
        h = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid_i)
        if not h:
            return False
        try:
            code = wintypes.DWORD(0)
            if not _kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                return False
            return code.value == _STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(h)
    try:
        os.kill(pid_i, 0)
        return True
    except OSError:
        return False


def is_tcp_port_in_use(host: str, port: int) -> bool:
    """
    Probe whether (host, port) is already bound by another listening socket.
    Uses SO_EXCLUSIVEADDRUSE on Windows so an already-bound port is reliably detected
    even when the existing listener used SO_REUSEADDR.
    """
    family = socket.AF_INET6 if ":" in (host or "") else socket.AF_INET
    bind_host = host or ("0.0.0.0" if family == socket.AF_INET else "::")
    port_i = int(port)

    # First check via exclusive bind on the requested address
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((bind_host, port_i))
    except OSError:
        return True
    finally:
        try:
            sock.close()
        except OSError:
            pass

    # On Windows, if another process listens on wildcard 0.0.0.0 with SO_REUSEADDR,
    # a specific bind on 127.0.0.1 can still succeed even though traffic conflicts.
    # Also probe via a short connect_ex to loopback when bind_host is not wildcard.
    if os.name == "nt" and bind_host not in ("0.0.0.0", "::"):
        probe = socket.socket(family, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.15)
            if probe.connect_ex((bind_host, port_i)) == 0:
                return True
        except OSError:
            pass
        finally:
            try:
                probe.close()
            except OSError:
                pass
    return False
