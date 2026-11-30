"""GPU energy per answer, with an honest label for how it was obtained.

Priority:
  1. "measured: NVML energy counter" – nvmlDeviceGetTotalEnergyConsumption (mJ),
     a hardware counter on Volta and newer (RTX 3080 = Ampere). Whole GPU.
  2. "estimated: NVML power samples" – trapezoid integration of power.draw
     sampled every `interval_s`, when the counter call is not supported.
  3. "estimated: nvidia-smi power samples" – same, via `nvidia-smi -lms`,
     when the pynvml package is missing.
  4. "unavailable" – energy left empty, never zero.

All readings are for the whole GPU, so they include idle draw and anything
else using the GPU (close other GPU apps). `idle_w` is measured separately so
energy above idle can also be reported; the primary figure is the total.
Very short answers (< ~1 s) are coarse with sampling; the counter is preferred.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field


@dataclass
class EnergyReading:
    wh: float | None = None
    label: str = "unavailable"
    avg_w: float | None = None
    peak_vram_mib: float | None = None
    seconds: float = 0.0
    samples: int = 0
    notes: list = field(default_factory=list)


class _NvmlBackend:
    def __init__(self, index: int):
        import pynvml  # nvidia-ml-py

        pynvml.nvmlInit()
        self.nv = pynvml
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.name = pynvml.nvmlDeviceGetName(self.h)
        if isinstance(self.name, bytes):
            self.name = self.name.decode()
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.has_counter = True
        except Exception:
            self.has_counter = False

    def energy_mj(self) -> int:
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)

    def sample(self) -> tuple[float | None, float | None]:
        try:
            w = self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0
        except Exception:
            w = None
        try:
            mib = self.nv.nvmlDeviceGetMemoryInfo(self.h).used / 2**20
        except Exception:
            mib = None
        return w, mib

    def info(self) -> dict:
        d = {"gpu": self.name, "energy_counter": self.has_counter}
        try:
            d["driver"] = self.nv.nvmlSystemGetDriverVersion()
            if isinstance(d["driver"], bytes):
                d["driver"] = d["driver"].decode()
            mem = self.nv.nvmlDeviceGetMemoryInfo(self.h)
            d["vram_total_mib"] = round(mem.total / 2**20)
            d["vram_used_mib_now"] = round(mem.used / 2**20)
        except Exception:
            pass
        return d


class _SmiBackend:
    """Streams `nvidia-smi --query-gpu=power.draw,memory.used -lms N` from one process."""

    def __init__(self, index: int, interval_ms: int, exe: str = "nvidia-smi"):
        self.cmd = [exe, f"--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits",
                    "-i", str(index), f"-lms={interval_ms}"]
        self.info_cmd = [exe, "--query-gpu=name,driver_version,memory.total,memory.used",
                         "--format=csv,noheader,nounits", "-i", str(index)]

    def info(self) -> dict:
        try:
            out = subprocess.run(self.info_cmd, capture_output=True, text=True, timeout=5).stdout.strip()
            name, drv, tot, used = [x.strip() for x in out.split(",")[:4]]
            return {"gpu": name, "driver": drv, "vram_total_mib": float(tot), "vram_used_mib_now": float(used),
                    "energy_counter": False}
        except Exception as e:
            return {"gpu": "unknown", "error": str(e)}


class GpuEnergyMeter:
    def __init__(self, index: int = 0, prefer=("nvml", "nvidia-smi"), interval_s: float = 0.1,
                 smi_exe: str = "nvidia-smi"):
        self.interval_s = interval_s
        self.nvml = self.smi = None
        self.notes: list[str] = []
        for p in prefer:
            if p == "nvml" and self.nvml is None:
                try:
                    self.nvml = _NvmlBackend(index)
                    break
                except Exception as e:
                    self.notes.append(f"NVML unavailable: {type(e).__name__}: {e}")
            if p == "nvidia-smi" and self.smi is None and shutil.which(smi_exe):
                self.smi = _SmiBackend(index, max(int(interval_s * 1000), 20), smi_exe)
                break
        self._samples: list[tuple[float, float | None, float | None]] = []
        self._stop = threading.Event()
        self._thread = None
        self._proc = None
        self._e0 = None
        self._t0 = 0.0

    @property
    def method(self) -> str:
        if self.nvml and self.nvml.has_counter:
            return "measured: NVML energy counter"
        if self.nvml:
            return "estimated: NVML power samples"
        if self.smi:
            return "estimated: nvidia-smi power samples"
        return "unavailable"

    def info(self) -> dict:
        d = self.nvml.info() if self.nvml else self.smi.info() if self.smi else {"gpu": "none detected"}
        d["energy_method"] = self.method
        d["notes"] = self.notes
        return d

    # -- sampling --------------------------------------------------------------
    def _nvml_loop(self):
        while not self._stop.is_set():
            w, mib = self.nvml.sample()
            self._samples.append((time.monotonic(), w, mib))
            self._stop.wait(self.interval_s)

    def _smi_loop(self):
        try:
            self._proc = subprocess.Popen(self.smi.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                parts = [x.strip() for x in line.split(",")]
                try:
                    w = float(parts[0])
                except (ValueError, IndexError):
                    w = None
                try:
                    mib = float(parts[1])
                except (ValueError, IndexError):
                    mib = None
                self._samples.append((time.monotonic(), w, mib))
        except Exception as e:
            self.notes.append(f"nvidia-smi sampling failed: {e}")

    def start(self) -> None:
        self._samples, self._stop = [], threading.Event()
        self._t0 = time.monotonic()
        if self.nvml:
            self._e0 = self.nvml.energy_mj() if self.nvml.has_counter else None
            self._thread = threading.Thread(target=self._nvml_loop, daemon=True)
        elif self.smi:
            self._thread = threading.Thread(target=self._smi_loop, daemon=True)
        if self._thread:
            self._thread.start()

    def stop(self) -> EnergyReading:
        t1 = time.monotonic()
        e1 = self.nvml.energy_mj() if (self.nvml and self.nvml.has_counter) else None
        self._stop.set()
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        r = EnergyReading(label=self.method, seconds=t1 - self._t0, samples=len(self._samples))
        pts = [(t, w) for t, w, _ in self._samples if w is not None]
        mems = [m for _, _, m in self._samples if m is not None]
        r.peak_vram_mib = max(mems) if mems else None
        if pts:
            r.avg_w = sum(w for _, w in pts) / len(pts)
        if e1 is not None and self._e0 is not None:
            r.wh = (e1 - self._e0) / 3.6e6  # mJ -> Wh
            if r.avg_w is None and r.seconds > 0:
                r.avg_w = r.wh * 3600 / r.seconds
        elif len(pts) >= 2:
            wh = sum((w0 + w1) / 2 * (t1_ - t0_) for (t0_, w0), (t1_, w1) in zip(pts, pts[1:])) / 3600
            # extend to the window edges with the nearest sample (short answers)
            wh += pts[0][1] * max(pts[0][0] - self._t0, 0) / 3600 + pts[-1][1] * max(t1 - pts[-1][0], 0) / 3600
            r.wh = wh
        elif len(pts) == 1:
            r.wh = pts[0][1] * r.seconds / 3600
            r.notes.append("single power sample; very coarse")
        if r.wh is None and self.method != "unavailable":
            r.notes.append("no usable samples")
            r.label = "unavailable"
        return r

    def measure_idle(self, seconds: float) -> EnergyReading:
        self.start()
        time.sleep(seconds)
        return self.stop()
