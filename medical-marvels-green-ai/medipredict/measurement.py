"""7. Energy, latency, token and memory measurement.

Energy sources, in priority order, each labeled in every record:
  * "measured"   – Intel/AMD RAPL via /sys/class/powercap (CPU package+DRAM
                   domains, whole-system: includes other processes), and/or
                   NVIDIA NVML total-energy counter (GPU).
  * "estimated"  – process CPU-time x assumed watts per busy core (from config).
                   This is a MODEL, not a measurement: it is proportional to
                   CPU time and cannot reveal power-draw differences between
                   kernels (e.g. int8 vs fp32 at equal CPU time).
  * "unsupported"– no counter available and estimation disabled. Energy is
                   left empty, never zero.
"""

from __future__ import annotations

import glob
import os
import sys
import time
import tracemalloc
from dataclasses import dataclass, field


@dataclass
class Measurement:
    latency_s: float = 0.0
    cpu_time_s: float = 0.0
    energy_j: float | None = None
    energy_label: str = "unsupported"  # measured | estimated | unsupported
    energy_method: str = "none"
    energy_components: dict = field(default_factory=dict)
    peak_traced_mem_bytes: int = 0  # Python/numpy allocations during the call (tracemalloc)
    rss_bytes: int = 0  # process resident set size after the call
    peak_rss_bytes: int = 0  # process high-water mark (monotonic over the run)


class _Rapl:
    def __init__(self):
        self.domains = []
        for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            if d.count(":") != 1:  # top-level package domains only (avoid double counting)
                continue
            f, m = os.path.join(d, "energy_uj"), os.path.join(d, "max_energy_range_uj")
            try:
                open(f).read()
                max_range = int(open(m).read())
            except OSError:
                continue
            self.domains.append((f, max_range))

    @property
    def available(self) -> bool:
        return bool(self.domains)

    def read(self) -> list[int]:
        return [int(open(f).read()) for f, _ in self.domains]

    def delta_j(self, start: list[int], end: list[int]) -> float:
        tot = 0
        for (s, e, (_, rng)) in zip(start, end, self.domains):
            tot += e - s if e >= s else e + rng - s  # counter wraparound
        return tot / 1e6


class _Nvml:
    def __init__(self):
        self.handles = []
        try:
            import pynvml

            pynvml.nvmlInit()
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # raises if unsupported
                self.handles.append(h)
            self._nv = pynvml
        except Exception:
            self.handles = []

    @property
    def available(self) -> bool:
        return bool(self.handles)

    def read(self) -> list[int]:
        return [self._nv.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles]  # mJ

    @staticmethod
    def delta_j(start, end) -> float:
        return sum(e - s for s, e in zip(start, end)) / 1e3


def _rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        try:
            import psutil

            return int(psutil.Process().memory_info().rss)
        except Exception:
            return 0


def _peak_rss_bytes() -> int:
    try:
        import resource  # POSIX only
    except ImportError:  # Windows: fall back to psutil if installed
        try:
            import psutil

            return int(getattr(psutil.Process().memory_info(), "peak_wset", 0))
        except Exception:
            return 0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux reports KiB, macOS bytes


class Meter:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        want = cfg.get("energy_backends", ["rapl", "nvml"])
        self.rapl = _Rapl() if "rapl" in want else None
        self.nvml = _Nvml() if "nvml" in want else None
        self.estimate = cfg.get("estimate_when_unmeasured", True)
        self.watts_per_core = float(cfg.get("estimated_watts_per_busy_core", 10.0))
        self.track_memory = cfg.get("track_python_memory", True)

    def capabilities(self) -> dict:
        return {
            "rapl": bool(self.rapl and self.rapl.available),
            "nvml": bool(self.nvml and self.nvml.available),
            "estimate_when_unmeasured": self.estimate,
            "estimated_watts_per_busy_core": self.watts_per_core,
        }

    def measure(self, fn, *args, **kwargs):
        """Run fn(*args, **kwargs) and return (result, Measurement)."""
        rapl_on = self.rapl is not None and self.rapl.available
        nvml_on = self.nvml is not None and self.nvml.available
        if self.track_memory:
            tracemalloc.start()
        r0 = self.rapl.read() if rapl_on else None
        n0 = self.nvml.read() if nvml_on else None
        c0, t0 = time.process_time(), time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        finally:
            t1, c1 = time.perf_counter(), time.process_time()
            r1 = self.rapl.read() if rapl_on else None
            n1 = self.nvml.read() if nvml_on else None
            peak = 0
            if self.track_memory:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

        m = Measurement(latency_s=t1 - t0, cpu_time_s=c1 - c0, peak_traced_mem_bytes=peak)
        m.rss_bytes, m.peak_rss_bytes = _rss_bytes(), _peak_rss_bytes()
        comps = {}
        if rapl_on:
            comps["rapl_cpu_package_j"] = self.rapl.delta_j(r0, r1)
        if nvml_on:
            comps["nvml_gpu_j"] = self.nvml.delta_j(n0, n1)
        if comps:
            m.energy_j, m.energy_label = sum(comps.values()), "measured"
            m.energy_method = "+".join(k.split("_")[0] for k in comps)
        elif self.estimate:
            m.energy_j = m.cpu_time_s * self.watts_per_core
            m.energy_label = "estimated"
            m.energy_method = f"cpu_time_x_{self.watts_per_core:g}W_per_core"
            comps["estimated_cpu_j"] = m.energy_j
        m.energy_components = comps
        return result, m
