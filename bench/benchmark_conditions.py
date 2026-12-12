"""Sample benchmark host conditions outside the timed codec code."""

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


def linux_process_accounting():
    """Sum benchmark CPU time and storage bytes, including waited-for children."""
    owner = psutil.Process()
    cpu_seconds = storage_bytes = 0
    for process in (owner, *owner.children(recursive=True)):
        try:
            cpu = process.cpu_times()
            io = process.io_counters()
        except psutil.NoSuchProcess:
            # A child reaped during this snapshot is accounted for by its parent.
            continue
        cpu_seconds += cpu.user + cpu.system + cpu.children_user + cpu.children_system
        storage_bytes += io.read_bytes + io.write_bytes
    return cpu_seconds, storage_bytes


def linux_cpu_policy():
    cpufreq = Path("/sys/devices/system/cpu/cpufreq")
    policy = {}
    for setting in ("scaling_driver", "scaling_governor", "energy_performance_preference"):
        values = set()
        for path in cpufreq.glob(f"policy*/{setting}"):
            try:
                values.add(path.read_text().strip())
            except OSError:
                continue
        if values:
            policy[setting] = sorted(values)
    return policy


def gpu_sensors():
    if not shutil.which("nvidia-smi"):
        return None
    fields = ("temperature.gpu", "clocks.current.graphics", "utilization.gpu",
              "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown")
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    if sys.platform == "linux":
        fields += ("index", "name", "driver_version")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                check=True, timeout=1, **options)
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
        self.linux = sys.platform == "linux"
        self.gpu = None if self.linux else GpuEngines()
        if self.linux:
            self.disks = sorted(path.name for path in Path("/sys/block").glob("*")
                                if (path / "device").exists())
            self.cpu_policy = linux_cpu_policy()
            self.admission_rows = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.rows = []
        self.flags = set()
        self.consecutive = {}
        self.previous = None
        self.monitor_error = None
        self.contaminated = False
        self.waited_for_quiet = False

    def sample(self, *, admitting=False):
        cpu = psutil.cpu_times()
        now = time.monotonic()
        # Keep the host and job counters adjacent. GPU sensors can take a
        # substantial fraction of a sample interval on Windows.
        owned_cpu, owned_disk = self.job_accounting()
        total_cpu = cpu.user + cpu.system
        gpu_busy = gpu_total = None
        if self.linux:
            total_cpu += cpu.nice + cpu.irq + cpu.softirq
            devices = psutil.disk_io_counters(perdisk=True) or {}
            io = [devices[name] for name in self.disks if name in devices]
            disk_writes = sum(device.write_bytes for device in io) if io else None
            disk = sum(device.read_bytes + device.write_bytes for device in io) if io else None
        else:
            io = psutil.disk_io_counters()
            disk = io.read_bytes + io.write_bytes if io else None
            disk_writes = io.write_bytes if io else None
            processes = [self.owner, *self.owner.children(recursive=True)]
            gpu_busy = self.gpu.busy({p.pid for p in processes})
        sensors = gpu_sensors()
        if self.linux:
            utilization = [float(sensor["utilization.gpu"]) for sensor in sensors or []
                           if sensor["utilization.gpu"].isdigit()]
            gpu_total = max(utilization, default=None)
        snapshot = (now, total_cpu, disk, owned_cpu, owned_disk, disk_writes)
        if self.previous:
            before, original_cpu, original_disk, original_owned_cpu, original_owned_disk, prior_writes = self.previous
            elapsed = now - before
            owned_cpu_delta = owned_cpu - original_owned_cpu
            owned_disk_delta = owned_disk - original_owned_disk
            if self.linux:
                # A process can exit between reading its parent's counters and its own.
                owned_cpu_delta = max(0, owned_cpu_delta)
                owned_disk_delta = max(0, owned_disk_delta)
            cpu_percent = max(0, total_cpu - original_cpu - owned_cpu_delta) / elapsed
            cpu_percent *= 100 / (psutil.cpu_count() or 1)
            disk_mib = ((disk - original_disk) / elapsed / (1 << 20)
                        if disk is not None and original_disk is not None else None)
            outside_disk = (max(0, disk_mib - owned_disk_delta / elapsed / (1 << 20))
                            if disk_mib is not None else None)
            thermal_status = [sensor[field].lower() for sensor in (sensors or [])
                              for field in sensor if field.endswith("thermal_slowdown")]
            thermal = "active" in thermal_status
            written = (disk_writes - prior_writes
                       if disk_writes is not None and prior_writes is not None and disk_writes >= prior_writes
                       else None)
            row = dict(utc=datetime.now(timezone.utc).isoformat(),
                       interval_seconds=round(elapsed, 4),
                       benchmark_cpu_seconds=round(owned_cpu_delta, 4),
                       background_cpu_percent=round(cpu_percent, 2),
                       disk_mib_s=round(disk_mib, 2) if disk_mib is not None else None,
                       host_disk_write_bytes=written,
                       available_ram_bytes=psutil.virtual_memory().available,
                       pagefile_used_bytes=psutil.swap_memory().used,
                       estimated_background_disk_mib_s=round(outside_disk, 2)
                       if outside_disk is not None else None,
                       background_gpu_engine_percent=gpu_busy, nvidia=sensors)
            if self.linux:
                temperatures = {name: [sensor._asdict() for sensor in group]
                                for name, group in psutil.sensors_temperatures().items()}
                thermal_known = thermal_status and all(status == "not active" for status in thermal_status)
                row.update(nvidia_max_gpu_percent=gpu_total,
                           nvidia_thermal_throttling=thermal if thermal or thermal_known else None,
                           benchmark_storage_bytes=owned_disk_delta,
                           temperatures_c=temperatures)
            self.rows.append(row)
            # Linux device utilization cannot distinguish the benchmark from other users.
            quiet_gpu = gpu_total if self.linux and admitting else gpu_busy
            checks = {"background CPU": cpu_percent >= 10,
                      "background disk": outside_disk is not None and outside_disk >= 64,
                      "background GPU": quiet_gpu is not None and quiet_gpu >= 15}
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
        self.sample(admitting=True)
        for _ in range(2):
            time.sleep(1)
            if not self.sample(admitting=True):
                if self.gpu:
                    self.gpu.close()
                return False
        if self.linux:
            self.admission_rows = self.rows.copy()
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
        if self.gpu:
            self.gpu.close()
        if self.monitor_error:
            self.flags.add("host monitoring failed")
        self.contaminated = bool(self.flags)
        self.output.parent.mkdir(exist_ok=True, parents=True)
        info = dict(start_utc=self.start, command=self.label, contaminated=self.contaminated,
                    flags=sorted(self.flags), waited_for_quiet=self.waited_for_quiet,
                    monitor_error=self.monitor_error, samples=self.rows)
        if self.linux:
            info.update(platform="linux", kernel_release=os.uname().release,
                        logical_cpu_count=psutil.cpu_count(), cpu_frequency_policy=self.cpu_policy,
                        physical_block_devices=self.disks,
                        cpu_attribution="Linux process tree including waited-for descendants",
                        disk_attribution="physical block counters minus process storage bytes; "
                                         "writeback and storage layers can differ",
                        gpu_attribution="unavailable; NVIDIA device utilization checks admission only",
                        admission_samples=self.admission_rows)
        self.output.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        detail = f"retest required ({', '.join(info['flags'])})" if self.contaminated else "recorded"
        print(f"Benchmark conditions {detail}. {self.output}", file=sys.stderr)
