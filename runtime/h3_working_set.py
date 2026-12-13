"""Windows memory-priority and optional working-set helpers."""
from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from ctypes import wintypes
from typing import Iterator


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _PROCESS_MEMORY_PRIORITY_INFORMATION(ctypes.Structure):
    _fields_ = [("MemoryPriority", wintypes.ULONG)]


_PROCESS_MEMORY_PRIORITY_CLASS = 0
_MEMORY_PRIORITY_LOW = 2


@contextmanager
def prefer_low_process_memory_priority() -> Iterator[bool]:
    """Let Windows reclaim this process's pages earlier when system RAM is pressured.

    Unlike EmptyWorkingSet(), this does not forcibly evict pages. The original
    process memory priority is restored when the protected operation finishes.
    """
    if os.name != "nt":
        yield False
        return

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_info = getattr(kernel32, "GetProcessInformation", None)
    set_info = getattr(kernel32, "SetProcessInformation", None)
    if get_info is None or set_info is None:
        yield False
        return

    get_info.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.POINTER(_PROCESS_MEMORY_PRIORITY_INFORMATION),
        wintypes.DWORD,
    ]
    get_info.restype = wintypes.BOOL
    set_info.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.POINTER(_PROCESS_MEMORY_PRIORITY_INFORMATION),
        wintypes.DWORD,
    ]
    set_info.restype = wintypes.BOOL

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    process = kernel32.GetCurrentProcess()
    previous = _PROCESS_MEMORY_PRIORITY_INFORMATION()
    size = ctypes.sizeof(previous)
    if not get_info(process, _PROCESS_MEMORY_PRIORITY_CLASS, ctypes.byref(previous), size):
        yield False
        return

    lowered = _PROCESS_MEMORY_PRIORITY_INFORMATION(_MEMORY_PRIORITY_LOW)
    if not set_info(process, _PROCESS_MEMORY_PRIORITY_CLASS, ctypes.byref(lowered), size):
        yield False
        return

    try:
        yield True
    finally:
        set_info(process, _PROCESS_MEMORY_PRIORITY_CLASS, ctypes.byref(previous), size)


def _working_set_bytes(psapi, process) -> int | None:
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    ):
        return None
    return int(counters.WorkingSetSize)


def trim_process_working_set() -> dict[str, int | bool | None]:
    """Force-trim resident process pages; optional and disabled in normal runs."""
    if os.name != "nt":
        return {"trimmed": False, "before_bytes": None, "after_bytes": None}

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL

    process = kernel32.GetCurrentProcess()
    before = _working_set_bytes(psapi, process)
    if not psapi.EmptyWorkingSet(process):
        raise ctypes.WinError(ctypes.get_last_error())
    after = _working_set_bytes(psapi, process)
    return {"trimmed": True, "before_bytes": before, "after_bytes": after}
