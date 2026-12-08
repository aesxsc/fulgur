"""Serialize resource-heavy Fulgur commands across Windows worktrees."""

import argparse
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


MUTEX = r"Global\Fulgur.Benchmark"
LEASE = "FULGUR_BENCHMARK_LEASE"
TIMED = "FULGUR_BENCHMARK_TIMED"
_job = None


def kernel():
    api = ct.WinDLL("kernel32", use_last_error=True)
    handles = (("CreateMutexW", (ct.c_void_p, wt.BOOL, wt.LPCWSTR), wt.HANDLE),
               ("CreateEventW", (ct.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR), wt.HANDLE),
               ("OpenEventW", (wt.DWORD, wt.BOOL, wt.LPCWSTR), wt.HANDLE),
               ("WaitForSingleObject", (wt.HANDLE, wt.DWORD), wt.DWORD),
               ("ReleaseMutex", (wt.HANDLE,), wt.BOOL),
               ("CloseHandle", (wt.HANDLE,), wt.BOOL),
               ("CreateJobObjectW", (ct.c_void_p, wt.LPCWSTR), wt.HANDLE),
               ("SetInformationJobObject", (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD), wt.BOOL),
               ("GetCurrentProcess", (), wt.HANDLE),
               ("AssignProcessToJobObject", (wt.HANDLE, wt.HANDLE), wt.BOOL),
               ("QueryInformationJobObject",
                (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p), wt.BOOL))
    for name, args, result in handles:
        function = getattr(api, name)
        function.argtypes = args
        function.restype = result
    return api


class BasicLimits(ct.Structure):
    _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
                ("minimum_working_set", ct.c_size_t), ("maximum_working_set", ct.c_size_t),
                ("active_processes", wt.DWORD), ("affinity", ct.c_size_t),
                ("priority", wt.DWORD), ("scheduling_class", wt.DWORD)]


class ExtendedLimits(ct.Structure):
    _fields_ = [("basic", BasicLimits), ("io", ct.c_uint64 * 6),
                ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
                ("peak_process_memory", ct.c_size_t), ("peak_job_memory", ct.c_size_t)]


class Accounting(ct.Structure):
    _fields_ = [("user_time", ct.c_int64), ("kernel_time", ct.c_int64),
                ("period_user_time", ct.c_int64), ("period_kernel_time", ct.c_int64),
                ("page_faults", wt.DWORD), ("processes", wt.DWORD),
                ("active_processes", wt.DWORD), ("terminated_processes", wt.DWORD),
                ("read_operations", ct.c_uint64), ("write_operations", ct.c_uint64),
                ("other_operations", ct.c_uint64), ("read_bytes", ct.c_uint64),
                ("write_bytes", ct.c_uint64), ("other_bytes", ct.c_uint64)]


def job_accounting(api):
    info = Accounting()
    if not api.QueryInformationJobObject(_job, 8, ct.byref(info), ct.sizeof(info), None):
        raise ct.WinError(ct.get_last_error())
    return (info.user_time + info.kernel_time) / 10_000_000, info.read_bytes + info.write_bytes


def own_process_tree(api):
    """Have Windows reap benchmark children if the gate is terminated."""
    global _job
    if _job:
        return
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not api.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits))
            or not api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        error = ct.get_last_error()
        api.CloseHandle(job)
        raise ct.WinError(error)
    # The process owns the handle for its lifetime. Closing it here would kill us.
    _job = job


@contextmanager
def exclusive():
    if os.name != "nt":
        # Windows is the supported benchmark host. Keep reports usable elsewhere.
        yield True
        return
    api = kernel()
    inherited = os.environ.get(LEASE, "")
    if inherited.startswith(MUTEX + "."):
        handle = api.OpenEventW(0x100000, False, inherited)  # SYNCHRONIZE
        if handle:
            api.CloseHandle(handle)
            yield False
            return

    mutex = api.CreateMutexW(None, False, MUTEX)
    if not mutex:
        raise ct.WinError(ct.get_last_error())
    acquired = event = False
    try:
        while True:
            result = api.WaitForSingleObject(mutex, 1000)
            if result in (0, 0x80):  # signalled or abandoned by a terminated owner
                acquired = True
                break
            if result != 0x102:
                raise ct.WinError(ct.get_last_error())
        own_process_tree(api)
        token = MUTEX + "." + uuid.uuid4().hex
        event = api.CreateEventW(None, True, False, token)
        if not event:
            raise ct.WinError(ct.get_last_error())
        os.environ[LEASE] = token
        yield True
    finally:
        if event:
            if inherited:
                os.environ[LEASE] = inherited
            else:
                os.environ.pop(LEASE, None)
            api.CloseHandle(event)
        if acquired:
            api.ReleaseMutex(mutex)
        api.CloseHandle(mutex)


def guarded(action, *, timed=True, conditions=None, label=None):
    if not timed or os.name != "nt":
        with exclusive():
            return action()

    from benchmark_conditions import Conditions

    api = kernel()
    waiting = False
    while True:
        with exclusive() as first:
            if not first:
                if os.environ.get(TIMED) != os.environ[LEASE]:
                    raise RuntimeError("Run timed benchmarks under a timed lease instead of --resource")
                return action()
            monitor = Conditions(conditions, label, lambda: job_accounting(api))
            monitor.waited_for_quiet = waiting
            if monitor.admit():
                os.environ[TIMED] = os.environ[LEASE]
                try:
                    with monitor:
                        result = action()
                finally:
                    os.environ.pop(TIMED, None)
                return 75 if monitor.contaminated and not result else result
        if not waiting:
            print("Waiting for quiet benchmark conditions.", file=sys.stderr)
            waiting = True
        time.sleep(5)


def entrypoint(action, *, timed=True):
    # Read-only argument help should remain available while the GPU is busy.
    if sys.argv[1:] in (["-h"], ["--help"]):
        action()
        return
    raise SystemExit(guarded(action, timed=timed, label=Path(sys.argv[0]).stem))


def discard_child_stdout(command):
    # Windows CRT classifies NUL as a character device. Use a pipe so native
    # codecs still see redirected binary stdout.
    with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
        buffer = bytearray(1 << 20)
        while child.stdout.readinto(buffer):
            pass
        return child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource", action="store_true",
                        help="serialize compilation, intensive tests or data acquisition")
    parser.add_argument("--conditions", type=Path, help="write the timed run's conditions JSON here")
    parser.add_argument("--discard-stdout", action="store_true",
                        help="sink child stdout directly, for profiling verified codecs")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or (args.resource and args.conditions):
        parser.error("provide a command after -- and use --conditions only for timed runs")
    run = discard_child_stdout if args.discard_stdout else subprocess.call
    return guarded(lambda: run(command), timed=not args.resource,
                   conditions=args.conditions, label=Path(command[0]).stem)


if __name__ == "__main__":
    raise SystemExit(main())
