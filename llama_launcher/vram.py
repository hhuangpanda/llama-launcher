"""Per-process dedicated GPU memory (VRAM) reader using Windows PDH counters."""

from __future__ import annotations

import ctypes
import functools
from collections.abc import Iterable
from ctypes import wintypes

# Windows SDK PDH constants (pdh.h / pdhmsg.h)
_PDH_FMT_LARGE = 0x00000400  # PDH_FMT_LARGE: return 64-bit LONGLONG (VRAM exceeds 32-bit LONG)
_PDH_MORE_DATA = 0x800007D2  # PDH_MORE_DATA: sizing call succeeded; buffer size returned
_PDH_CSTATUS_NO_INSTANCE = 0x800007D1  # PDH_CSTATUS_NO_INSTANCE: no matching process instances
_PDH_NO_DATA = 0x800007D5  # PDH_NO_DATA: query returned no samples
_PDH_VALID = (0, 1)  # PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA

MIN_DISPLAY_BYTES = 1024**2  # 1 MiB: hide sub-MB driver init noise while running (would round to "0 MB")


class _PdhFmtValue(ctypes.Union):
    _fields_ = [
        ("longValue", ctypes.c_long),
        ("doubleValue", ctypes.c_double),
        ("largeValue", ctypes.c_longlong),
    ]


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = [
        ("CStatus", wintypes.DWORD),
        ("value", _PdhFmtValue),
    ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = [
        ("szName", wintypes.LPWSTR),
        ("FmtValue", _PdhFmtCounterValue),
    ]


@functools.cache
def _get_pdh():
    pdh = ctypes.WinDLL("pdh")
    pdh.PdhOpenQueryW.restype = ctypes.c_uint32
    pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE))
    pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
    pdh.PdhAddEnglishCounterW.argtypes = (
        wintypes.HANDLE,
        wintypes.LPCWSTR,
        ctypes.c_size_t,
        ctypes.POINTER(wintypes.HANDLE),
    )
    pdh.PdhCollectQueryData.restype = ctypes.c_uint32
    pdh.PdhCollectQueryData.argtypes = (wintypes.HANDLE,)
    pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
    pdh.PdhGetFormattedCounterArrayW.argtypes = (
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    )
    pdh.PdhCloseQuery.restype = ctypes.c_uint32
    pdh.PdhCloseQuery.argtypes = (wintypes.HANDLE,)
    return pdh


def process_vram(pids: int | Iterable[int]) -> int | None:
    """Return dedicated VRAM bytes summed across pids and all GPU adapters, or None if unavailable."""
    pid_set = {pids} if isinstance(pids, int) else set(pids)
    pid_set = {p for p in pid_set if p > 0}
    if not pid_set:
        return None
    prefixes = tuple(f"pid_{p}_" for p in pid_set)
    try:
        pdh = _get_pdh()
    except OSError:
        return None

    query = wintypes.HANDLE()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return None
    try:
        counter = wintypes.HANDLE()
        if pdh.PdhAddEnglishCounterW(query, r"\GPU Process Memory(*)\Dedicated Usage", 0, ctypes.byref(counter)) != 0:
            return None
        status = pdh.PdhCollectQueryData(query)
        if status in (_PDH_CSTATUS_NO_INSTANCE, _PDH_NO_DATA):
            return 0
        if status != 0:
            return None

        buf_size = wintypes.DWORD(0)
        item_count = wintypes.DWORD(0)
        status = pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        if status in (_PDH_CSTATUS_NO_INSTANCE, _PDH_NO_DATA) or buf_size.value == 0:
            return 0
        if status != _PDH_MORE_DATA:
            return None

        buf = ctypes.create_string_buffer(buf_size.value)
        status = pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), ctypes.byref(buf)
        )
        if status != 0:
            return 0 if status in (_PDH_CSTATUS_NO_INSTANCE, _PDH_NO_DATA) else None

        items = (_PdhFmtCounterValueItemW * item_count.value).from_buffer(buf)
        total = 0
        for item in items:
            name = (item.szName or "").lower()
            if name.startswith(prefixes) and item.FmtValue.CStatus in _PDH_VALID and item.FmtValue.value.largeValue > 0:
                total += int(item.FmtValue.value.largeValue)
        return total
    finally:
        pdh.PdhCloseQuery(query)


def format_vram(n_bytes: int) -> str:
    """Format a byte count as e.g. '21.4 GB' or '180 MB'."""
    if n_bytes < 1024**3:
        return f"{round(n_bytes / (1024**2))} MB"
    return f"{n_bytes / (1024**3):.1f} GB"


def display_vram(n_bytes: int | None, *, sleeping: bool = False) -> str | None:
    """Formatted VRAM string to show in UI/CLI, or None when it should be omitted."""
    if n_bytes is None:
        return None
    if n_bytes < MIN_DISPLAY_BYTES and not sleeping:
        return None
    return format_vram(n_bytes)
