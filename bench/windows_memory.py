"""Read the retained peak working set of a completed Windows child."""
import ctypes
from ctypes import wintypes


class MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t), ("peak_pagefile_usage", ctypes.c_size_t),
    ]


_get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
_get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
_get_memory.restype = wintypes.BOOL


def peak_working_set(process):
    counters = MemoryCounters()
    counters.size = ctypes.sizeof(counters)
    # Popen still owns this Windows handle after communicate() has waited.
    if not _get_memory(int(process._handle), ctypes.byref(counters), counters.size):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak_working_set
