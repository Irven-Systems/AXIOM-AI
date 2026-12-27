from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class HardwareInfo:
    os_name: str
    architecture: str
    cpu_cores: int
    ram_gb: float
    gpu_name: str | None
    vram_gb: float | None
    cuda_available: bool


def _detect_ram_gb() -> float:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_bytes = pages * page_size
        if (
            not isinstance(total_bytes, bool)
            and isinstance(total_bytes, int)
            and total_bytes > 0
        ):
            return round(total_bytes / (1024**3), 2)
    except (AttributeError, OverflowError, TypeError, ValueError, OSError):
        pass

    # os.sysconf is not available on every supported platform. Keep platform
    # fallbacks local and bounded so a missing probe never blocks CLI startup.
    if platform.system() == "Darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=True,
                timeout=2,
            )
            total_bytes = int(result.stdout.strip())
            if total_bytes > 0:
                return round(total_bytes / (1024**3), 2)
        except (subprocess.SubprocessError, TypeError, ValueError, OSError):
            pass

    if platform.system() == "Windows":
        try:
            windll = getattr(ctypes, "windll", None)
            kernel32 = getattr(windll, "kernel32", None)
            get_memory_status = getattr(kernel32, "GlobalMemoryStatusEx", None)
            if get_memory_status is not None:
                class _MemoryStatusEx(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = _MemoryStatusEx()
                status.dwLength = ctypes.sizeof(status)
                if get_memory_status(ctypes.byref(status)) and status.ullTotalPhys > 0:
                    return round(status.ullTotalPhys / (1024**3), 2)
        except (AttributeError, OSError, TypeError, ValueError):
            pass

    return 0.0


def _detect_nvidia() -> tuple[str | None, float | None, bool]:
    if shutil.which("nvidia-smi") is None:
        return None, None, False

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

        devices: list[tuple[str, float]] = []
        for line in result.stdout.strip().splitlines():
            name, memory = [part.strip() for part in line.split(",", 1)]
            memory_mib = float(memory)
            if not name or not math.isfinite(memory_mib) or memory_mib <= 0:
                raise ValueError("nvidia-smi returned invalid GPU memory metadata")
            devices.append((name, memory_mib))

        if not devices:
            raise ValueError("nvidia-smi returned no GPU devices")

        # Training plans must fit in each participating device. Using the first
        # GPU's capacity can overstate fit on mixed or partially heterogeneous
        # hosts, so report the smallest detected per-device capacity.
        limiting_name, limiting_memory_mib = min(devices, key=lambda device: device[1])
        if len(devices) > 1:
            limiting_name = (
                f"{limiting_name} (per-device minimum across "
                f"{len(devices)} NVIDIA GPUs)"
            )

        return limiting_name, round(limiting_memory_mib / 1024, 2), True

    except (
        subprocess.SubprocessError,
        ValueError,
        IndexError,
        OSError,
    ):
        return None, None, False


def detect_hardware() -> HardwareInfo:
    gpu_name, vram_gb, cuda = _detect_nvidia()

    return HardwareInfo(
        os_name=platform.system(),
        architecture=platform.machine(),
        cpu_cores=os.cpu_count() or 1,
        ram_gb=_detect_ram_gb(),
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        cuda_available=cuda,
    )


def estimate_model_fit(
    parameter_billions: float,
    hardware: HardwareInfo,
) -> str:
    if (
        isinstance(parameter_billions, bool)
        or not isinstance(parameter_billions, (int, float))
        or not math.isfinite(parameter_billions)
        or parameter_billions <= 0
    ):
        raise ValueError(
            "Model parameter count must be a finite number greater than zero."
        )

    if hardware.vram_gb is None:
        return "⚠ GPU unavailable / unknown"

    if (
        isinstance(hardware.vram_gb, bool)
        or not isinstance(hardware.vram_gb, (int, float))
        or not math.isfinite(hardware.vram_gb)
        or hardware.vram_gb < 0
    ):
        raise ValueError("Hardware VRAM must be a finite number of GB.")

    fp16_gb = parameter_billions * 2 * 1.2
    q4_gb = parameter_billions * 0.5 * 1.2

    if hardware.vram_gb >= fp16_gb:
        return "✓ FP16 / Q4"

    if hardware.vram_gb >= q4_gb:
        return "✓ Q4 quantized"

    return "✗ Insufficient VRAM"
