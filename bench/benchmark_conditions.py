"""Sample Windows benchmark conditions outside the timed codec code."""

import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import psutil


class CounterValue(ct.Structure):
    _fields_ = [("status", wt.DWORD), ("value", ct.c_double)]


class CounterItem(ct.Structure):
    _fields_ = [("name", wt.LPWSTR), ("counter", CounterValue)]


class GpuEngines:
    def __init__(self):
        self.api = ct.WinDLL("pdh")
        self.query, self.counter = wt.HANDLE(), wt.HANDLE()
        pointer = ct.POINTER(wt.HANDLE)
        functions = (("PdhOpenQueryW", (wt.LPCWSTR, ct.c_size_t, pointer)),
                     ("PdhAddEnglishCounterW", (wt.HANDLE, wt.LPCWSTR, ct.c_size_t, pointer)),
                     ("PdhCollectQueryData", (wt.HANDLE,)),
                     ("PdhGetFormattedCounterArrayW", (wt.HANDLE, wt.DWORD, ct.POINTER(wt.DWORD),
                                                       ct.POINTER(wt.DWORD), ct.c_void_p)),
                     ("PdhCloseQuery", (wt.HANDLE,)))
        for name, args in functions:
            function = getattr(self.api, name)
            function.argtypes = args
            function.restype = wt.DWORD
        if not self.api.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            path = r"\GPU Engine(*)\Utilization Percentage"
            if self.api.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(self.counter)):
                self.close()

    def busy(self, owned):
        if not self.query or self.api.PdhCollectQueryData(self.query):
            return None
        read = self.api.PdhGetFormattedCounterArrayW
        size, count = wt.DWORD(), wt.DWORD()
        # The first read queries the buffer size. Instance names follow the array.
        if read(self.counter, 0x200, ct.byref(size), ct.byref(count), None) != 0x800007D2:
            return None
        buffer = ct.create_string_buffer(size.value)
        if read(self.counter, 0x200, ct.byref(size), ct.byref(count), buffer):
            return None
        if not count.value:
            return None
        items = (CounterItem * count.value).from_buffer(buffer)
        total = 0.0
        for item in items:
            parts = item.name.split("_", 2)
            if len(parts) < 2 or parts[0] != "pid" or not parts[1].isdigit():
                continue
            if item.counter.status in (0, 1) and int(parts[1]) not in owned:
                total += max(0.0, item.counter.value)
        return round(total, 2)

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = wt.HANDLE()


def gpu_sensors():
    if not shutil.which("nvidia-smi"):
        return None
    fields = ("temperature.gpu", "clocks.current.graphics", "utilization.gpu",
              "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                check=True, timeout=1, creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    readings = []
    for line in result.stdout.splitlines():
        parts = [value.strip() for value in line.split(",")]
        if len(parts) == len(fields):
            readings.append(dict(zip(fields, parts)))
    return readings or None


class Conditions:
    def __init__(self, output, label, job_accounting):
        now = datetime.now(timezone.utc)
        # Every worktree writes its diagnostic to the ignored out directory.
        filename = f"{now:%Y%m%dT%H%M%S.%fZ}-{os.getpid()}.json"
        self.output = output or Path("out", "benchmark-conditions", filename)
        self.label = label
        self.start = now.isoformat()
        self.owner = psutil.Process()
        self.job_accounting = job_accounting
        self.gpu = GpuEngines()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.rows = []
        self.flags = set()
        self.consecutive = {}
        self.previous = None
        self.monitor_error = None
        self.contaminated = False
        self.waited_for_quiet = False

    def sample(self):
        now = time.monotonic()
        cpu = psutil.cpu_times()
        io = psutil.disk_io_counters()
        processes = [self.owner, *self.owner.children(recursive=True)]
        gpu_busy = self.gpu.busy({p.pid for p in processes})
        sensors = gpu_sensors()
        total_cpu = cpu.user + cpu.system
        disk = io.read_bytes + io.write_bytes if io else None
        disk_writes = io.write_bytes if io else None
        owned_cpu, owned_disk = self.job_accounting()
        snapshot = (now, total_cpu, disk, owned_cpu, owned_disk, disk_writes)
        if self.previous:
            before, original_cpu, original_disk, original_owned_cpu, original_owned_disk, prior_writes = self.previous
            elapsed = now - before
            cpu_percent = max(0, total_cpu - original_cpu - (owned_cpu - original_owned_cpu)) / elapsed
            cpu_percent *= 100 / (psutil.cpu_count() or 1)
            disk_mib = ((disk - original_disk) / elapsed / (1 << 20)
                        if disk is not None and original_disk is not None else None)
            outside_disk = (max(0, disk_mib - (owned_disk - original_owned_disk) / elapsed / (1 << 20))
                            if disk_mib is not None else None)
            thermal = any(sensor[field].lower() == "active" for sensor in (sensors or [])
                          for field in sensor if field.endswith("thermal_slowdown"))
            written = (disk_writes - prior_writes
                       if disk_writes is not None and prior_writes is not None and disk_writes >= prior_writes
                       else None)
            self.rows.append(dict(utc=datetime.now(timezone.utc).isoformat(),
                                  background_cpu_percent=round(cpu_percent, 2),
                                  disk_mib_s=round(disk_mib, 2) if disk_mib is not None else None,
                                  host_disk_write_bytes=written,
                                  available_ram_bytes=psutil.virtual_memory().available,
                                  pagefile_used_bytes=psutil.swap_memory().used,
                                  estimated_background_disk_mib_s=round(outside_disk, 2)
                                  if outside_disk is not None else None,
                                  background_gpu_engine_percent=gpu_busy, nvidia=sensors))
            checks = {"background CPU": cpu_percent >= 10,
                      "background disk": outside_disk is not None and outside_disk >= 64,
                      "background GPU": gpu_busy is not None and gpu_busy >= 15}
            for reason, exceeds in checks.items():
                self.consecutive[reason] = self.consecutive.get(reason, 0) + 1 if exceeds else 0
                if self.consecutive[reason] >= 2:
                    self.flags.add(reason)
            if thermal:
                self.flags.add("GPU thermal throttling")
            quiet = not any(checks.values()) and not thermal
        else:
            quiet = False
        self.previous = snapshot
        return quiet

    def monitor(self):
        try:
            while not self.stop.wait(1):
                self.sample()
        except (OSError, psutil.Error) as error:
            self.monitor_error = str(error)

    def admit(self):
        """Test two consecutive quiet intervals without holding the lease indefinitely."""
        self.sample()
        for _ in range(2):
            time.sleep(1)
            if not self.sample():
                self.gpu.close()
                return False
        self.rows.clear()
        self.flags.clear()
        self.consecutive.clear()
        return True

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self.sample()
        except (OSError, psutil.Error) as error:
            self.monitor_error = str(error)
        self.gpu.close()
        if self.monitor_error:
            self.flags.add("host monitoring failed")
        self.contaminated = bool(self.flags)
        self.output.parent.mkdir(exist_ok=True, parents=True)
        info = dict(start_utc=self.start, command=self.label, contaminated=self.contaminated,
                    flags=sorted(self.flags), waited_for_quiet=self.waited_for_quiet,
                    monitor_error=self.monitor_error, samples=self.rows)
        self.output.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        detail = f"retest required ({', '.join(info['flags'])})" if self.contaminated else "recorded"
        print(f"Benchmark conditions {detail}. {self.output}", file=sys.stderr)
