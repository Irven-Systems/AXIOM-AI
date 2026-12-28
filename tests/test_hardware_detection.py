from __future__ import annotations

from types import SimpleNamespace

import pytest

from kriya.core import hardware


def test_detect_ram_uses_positive_sysconf_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = {"SC_PHYS_PAGES": 4 * 1024, "SC_PAGE_SIZE": 1024 * 1024}
    monkeypatch.setattr(hardware.os, "sysconf", lambda key: values[key])
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")

    assert hardware._detect_ram_gb() == 4.0


def test_detect_ram_falls_back_to_sysctl_on_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_key: str) -> int:
        raise ValueError("sysconf unsupported")

    monkeypatch.setattr(hardware.os, "sysconf", unavailable)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    calls: list[list[str]] = []

    def run(args: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(args)
        assert kwargs["check"] is True
        assert kwargs["timeout"] == 2
        return SimpleNamespace(stdout=str(16 * 1024**3))

    monkeypatch.setattr(hardware.subprocess, "run", run)

    assert hardware._detect_ram_gb() == 16.0
    assert calls == [["sysctl", "-n", "hw.memsize"]]


def test_detect_ram_falls_back_to_windows_memory_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_key: str) -> int:
        raise ValueError("sysconf unsupported")

    def global_memory_status(pointer: object) -> bool:
        pointer._obj.ullTotalPhys = 32 * 1024**3  # type: ignore[attr-defined]
        return True

    monkeypatch.setattr(hardware.os, "sysconf", unavailable)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    kernel32 = SimpleNamespace(GlobalMemoryStatusEx=global_memory_status)
    monkeypatch.setattr(
        hardware.ctypes,
        "windll",
        SimpleNamespace(kernel32=kernel32),
        raising=False,
    )

    assert hardware._detect_ram_gb() == 32.0


def test_detect_ram_preserves_unknown_when_platform_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_key: str) -> int:
        raise ValueError("sysconf unsupported")

    monkeypatch.setattr(hardware.os, "sysconf", unavailable)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    def timeout(*_args: object, **_kwargs: object) -> None:
        raise hardware.subprocess.TimeoutExpired("sysctl", 2)

    monkeypatch.setattr(hardware.subprocess, "run", timeout)

    assert hardware._detect_ram_gb() == 0.0


def test_detect_nvidia_uses_the_smallest_per_device_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        hardware.shutil,
        "which",
        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
    )
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            stdout="GPU with 24 GB, 24576\nGPU with 12 GB, 12288\n"
        ),
    )

    name, vram_gb, cuda_available = hardware._detect_nvidia()

    assert name == "GPU with 12 GB (per-device minimum across 2 NVIDIA GPUs)"
    assert vram_gb == 12.0
    assert cuda_available is True


def test_detect_nvidia_preserves_unknown_when_probe_cannot_be_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hardware.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")

    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("nvidia-smi disappeared after lookup")

    monkeypatch.setattr(hardware.subprocess, "run", unavailable)

    assert hardware._detect_nvidia() == (None, None, False)


@pytest.mark.parametrize("stdout", ["", "GPU, N/A", "GPU, 0", "GPU, nan"])
def test_detect_nvidia_preserves_unknown_for_invalid_device_metadata(
    monkeypatch: pytest.MonkeyPatch, stdout: str,
) -> None:
    monkeypatch.setattr(hardware.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=stdout),
    )

    assert hardware._detect_nvidia() == (None, None, False)
