"""GPU/VRAM/RAM/disk diagnostics and strict memory cleanup utilities."""

from __future__ import annotations

import gc
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Information about a single detected CUDA GPU."""

    index: int
    name: str
    total_vram_gb: float
    allocated_vram_gb: float
    reserved_vram_gb: float
    free_vram_gb: float
    compute_capability: str


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time system RAM, CUDA VRAM, and disk telemetry."""

    cuda_available: bool
    gpu_count: int
    gpus: List[GPUDeviceInfo]
    ram_total_gb: Optional[float]
    ram_available_gb: Optional[float]
    ram_used_percent: Optional[float]
    disk_total_gb: float
    disk_free_gb: float
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def cleanup_memory() -> Dict[str, Any]:
    """Run Python garbage collection and release unused CUDA cache safely."""
    collected = gc.collect()
    cuda_cleared = False
    vram_after_mb: Optional[float] = None

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            cuda_cleared = True
            vram_after_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
    except ImportError:
        pass

    return {
        "gc_collected": collected,
        "cuda_cache_cleared": cuda_cleared,
        "vram_allocated_mb": vram_after_mb,
    }


def _get_ram_stats() -> tuple[Optional[float], Optional[float], Optional[float]]:
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024 ** 3), 2),
            round(vm.available / (1024 ** 3), 2),
            round(float(vm.percent), 1),
        )
    except ImportError:
        pass

    if os.name == "posix" and Path("/proc/meminfo").exists():
        info: Dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                val_parts = parts[1].strip().split()
                if val_parts and val_parts[0].isdigit():
                    info[parts[0]] = int(val_parts[0])
        if "MemTotal" in info and "MemAvailable" in info:
            total_gb = round(info["MemTotal"] / (1024 ** 2), 2)
            avail_gb = round(info["MemAvailable"] / (1024 ** 2), 2)
            used_pct = round(((total_gb - avail_gb) / total_gb) * 100.0, 1) if total_gb > 0 else None
            return total_gb, avail_gb, used_pct

    return None, None, None


def get_memory_snapshot(path_for_disk: Optional[Path] = None) -> MemorySnapshot:
    """Capture current GPU VRAM, system RAM, and disk space without mutating state."""
    target_path = (path_for_disk or Path.cwd()).resolve()
    disk = shutil.disk_usage(target_path)
    disk_total_gb = round(disk.total / (1024 ** 3), 2)
    disk_free_gb = round(disk.free / (1024 ** 3), 2)
    ram_total, ram_avail, ram_pct = _get_ram_stats()

    gpus: List[GPUDeviceInfo] = []
    cuda_available = False
    gpu_count = 0
    note = "CUDA unavailable (CPU mode)."

    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_count = int(torch.cuda.device_count())
            for idx in range(gpu_count):
                props = torch.cuda.get_device_properties(idx)
                total_b = props.total_memory
                alloc_b = torch.cuda.memory_allocated(idx)
                res_b = torch.cuda.memory_reserved(idx)
                free_b = max(0, total_b - res_b)
                gpus.append(
                    GPUDeviceInfo(
                        index=idx,
                        name=str(props.name),
                        total_vram_gb=round(total_b / (1024 ** 3), 2),
                        allocated_vram_gb=round(alloc_b / (1024 ** 3), 2),
                        reserved_vram_gb=round(res_b / (1024 ** 3), 2),
                        free_vram_gb=round(free_b / (1024 ** 3), 2),
                        compute_capability=f"{props.major}.{props.minor}",
                    )
                )
            note = (
                "Multi-GPU detected: VRAM is per-GPU, not pooled across devices."
                if gpu_count > 1
                else "Single CUDA GPU active."
            )
    except ImportError:
        note = "PyTorch not installed in this environment (expected for local CPU-only tests)."

    return MemorySnapshot(
        cuda_available=cuda_available,
        gpu_count=gpu_count,
        gpus=gpus,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        ram_used_percent=ram_pct,
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
        note=note,
    )


def get_primary_vram_mb() -> Dict[str, Optional[float]]:
    """Return primary GPU allocated and reserved VRAM in MB (None when CPU-only)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return {
                "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
                "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2),
                "max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
            }
    except ImportError:
        pass
    return {"allocated_mb": None, "reserved_mb": None, "max_allocated_mb": None}
