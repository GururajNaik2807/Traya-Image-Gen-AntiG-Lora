"""Startup environment initialization, model/adapter checks, and Kaggle GPU compatibility testing."""

from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from traya_studio.config import (
    RuntimeExecutionConfig,
    StudioConfig,
    load_studio_config,
)
from traya_studio.logging_utils import StageTimer, get_logger
from traya_studio.memory import MemorySnapshot, cleanup_memory, get_memory_snapshot

logger = get_logger(__name__)


@dataclass
class AdapterStatus:
    """Availability status of a single LoRA adapter."""

    name: str
    asset_type: str
    trigger_word: str
    expected_path: str
    available: bool
    file_size_mb: Optional[float] = None


@dataclass
class StartupReport:
    """Structured report emitted by notebook initialization (without training or generation)."""

    project_name: str
    version: str
    python_version: str
    platform_info: str
    is_kaggle: bool
    model_id: str
    model_source: str
    model_available: bool
    model_license: str
    commercial_use_note: str
    adapters: Dict[str, AdapterStatus]
    memory_snapshot: MemorySnapshot
    stage_timings_sec: Dict[str, float]
    total_init_sec: float
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["memory_snapshot"] = self.memory_snapshot.to_dict()
        return payload


@dataclass
class GPUCompatibilityReport:
    """Pre-training Kaggle GPU compatibility diagnostic result."""

    cuda_available: bool
    gpu_name: Optional[str]
    total_vram_gb: float
    sdxl_lora_recommended: bool
    fp16_tensor_test_passed: bool
    bitsandbytes_available: bool
    xformers_available: bool
    sdpa_available: bool
    recommended_optimizations: List[str]
    sd15_fallback_available: bool
    diagnostics: str


def is_kaggle_environment() -> bool:
    """Detect whether execution is running inside a Kaggle notebook."""
    return Path("/kaggle/working").exists() or Path("/kaggle/input").exists()


def check_adapter_statuses(config: StudioConfig) -> Dict[str, AdapterStatus]:
    """Inspect whether traya_banner and traya_infographic adapter weights exist."""
    statuses: Dict[str, AdapterStatus] = {}
    for asset_type, spec in config.adapters.items():
        w_path = spec.weights_path(config.project_root)
        exists = w_path.exists() and w_path.is_file() and w_path.stat().st_size > 0
        size_mb = round(w_path.stat().st_size / (1024 ** 2), 2) if exists else None
        statuses[asset_type] = AdapterStatus(
            name=spec.name,
            asset_type=asset_type,
            trigger_word=spec.trigger_word,
            expected_path=str(w_path),
            available=exists,
            file_size_mb=size_mb,
        )
    return statuses


def initialize_studio(
    project_root: Optional[Path] = None,
    runtime_cfg: Optional[RuntimeExecutionConfig] = None,
    package_install_duration_sec: float = 0.0,
) -> tuple[StudioConfig, StartupReport]:
    """Run startup checks only: validate config, detect hardware, check model & adapter availability.

    Explicitly does NOT start training and does NOT generate images.
    """
    timer = StageTimer()
    if package_install_duration_sec > 0:
        timer.timings["package_install_sec"] = round(package_install_duration_sec, 4)

    with timer.track("config_validation_sec"):
        config = load_studio_config(project_root=project_root)
        if runtime_cfg is not None:
            # Startup only validates runtime configuration structure when not triggering training accidentally
            if runtime_cfg.mode == "generate":
                runtime_cfg.validate()

    with timer.track("hardware_detection_sec"):
        snapshot = get_memory_snapshot(config.project_root)

    warnings: List[str] = []
    model_source = "local" if (runtime_cfg and runtime_cfg.model_source == "local") else "huggingface"
    local_path = (
        runtime_cfg.local_model_path
        if runtime_cfg and runtime_cfg.local_model_path
        else config.model.local_model_path
    )

    with timer.track("model_availability_check_sec"):
        if model_source == "local":
            resolved = Path(local_path) if local_path else Path("__missing__")
            model_available = resolved.exists() and any(resolved.iterdir()) if resolved.exists() else False
            if not model_available:
                warnings.append(
                    f"Local offline model directory not found or empty: {local_path}"
                )
        else:
            # Avoid downloading multi-GB weights on initialization
            model_available = True
            if config.model.model_revision is None:
                warnings.append(
                    "model_revision is unset (null); resolved HF commit hash will be recorded at load time."
                )

    with timer.track("adapter_availability_check_sec"):
        adapters = check_adapter_statuses(config)
        for asset_type, status in adapters.items():
            if not status.available:
                warnings.append(
                    f"Adapter '{status.name}' ({asset_type}) not found at {status.expected_path}. "
                    f"Train it with MODE='train' or attach a trained Kaggle Dataset."
                )

    if not snapshot.cuda_available:
        warnings.append("No CUDA GPU detected. SDXL training and inference require a Kaggle GPU runtime.")
    if snapshot.disk_free_gb < 15.0:
        warnings.append(
            f"Low free disk space ({snapshot.disk_free_gb} GB). SDXL weights and checkpoints require >= 20 GB."
        )

    report = StartupReport(
        project_name=config.project_name,
        version=config.version,
        python_version=sys.version.split()[0],
        platform_info=platform.platform(),
        is_kaggle=is_kaggle_environment(),
        model_id=local_path if (model_source == "local" and local_path) else config.model.base_model_id,
        model_source=model_source,
        model_available=model_available,
        model_license=config.model.license_name,
        commercial_use_note=config.model.commercial_use_note,
        adapters=adapters,
        memory_snapshot=snapshot,
        stage_timings_sec=dict(timer.timings),
        total_init_sec=timer.total(),
        warnings=warnings,
    )
    logger.info("Initialization complete in %.2fs (no training or generation executed).", report.total_init_sec)
    return config, report


def run_gpu_compatibility_test() -> GPUCompatibilityReport:
    """Diagnose whether current GPU supports SDXL LoRA training and report concrete optimizations."""
    recommendations = [
        "batch_size=1 with gradient_accumulation_steps=4",
        "gradient_checkpointing=True",
        "mixed_precision='fp16' with madebyollin/sdxl-vae-fp16-fix",
        "cache_latents=True before UNet LoRA loop to free VAE VRAM",
    ]
    bitsandbytes_ok = False
    xformers_ok = False
    sdpa_ok = False
    fp16_ok = False
    gpu_name: Optional[str] = None
    total_vram_gb = 0.0
    cuda_ok = False

    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        sdpa_ok = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            total_vram_gb = round(props.total_memory / (1024 ** 3), 2)
            try:
                test_a = torch.randn((512, 512), device="cuda:0", dtype=torch.float16)
                test_b = torch.randn((512, 512), device="cuda:0", dtype=torch.float16)
                _ = test_a @ test_b
                del test_a, test_b
                fp16_ok = True
            except RuntimeError:
                fp16_ok = False
            finally:
                cleanup_memory()
    except ImportError:
        return GPUCompatibilityReport(
            cuda_available=False,
            gpu_name=None,
            total_vram_gb=0.0,
            sdxl_lora_recommended=False,
            fp16_tensor_test_passed=False,
            bitsandbytes_available=False,
            xformers_available=False,
            sdpa_available=False,
            recommended_optimizations=recommendations,
            sd15_fallback_available=True,
            diagnostics="PyTorch not installed; GPU compatibility test skipped on local CPU environment.",
        )

    try:
        import bitsandbytes  # type: ignore  # noqa: F401

        bitsandbytes_ok = True
        recommendations.append("use_8bit_adam=True via bitsandbytes")
    except Exception:
        recommendations.append("bitsandbytes unavailable: fall back to standard AdamW with latent caching")

    try:
        import xformers  # type: ignore  # noqa: F401

        xformers_ok = True
        recommendations.append("xformers memory-efficient attention available")
    except Exception:
        if sdpa_ok:
            recommendations.append("Using PyTorch native SDPA attention")

    sdxl_ok = cuda_ok and fp16_ok and total_vram_gb >= 14.5
    if not cuda_ok:
        diag = "CUDA GPU not available. Enable GPU T4 x2 or P100/T4 in Kaggle Notebook Settings."
    elif total_vram_gb < 14.5:
        diag = (
            f"Detected {gpu_name} with {total_vram_gb} GB VRAM (< 14.5 GB). "
            "SDXL LoRA training may OOM; reduce bucket resolution or opt in to ALLOW_SD15_FALLBACK=True."
        )
    elif not fp16_ok:
        diag = f"Detected {gpu_name} ({total_vram_gb} GB), but FP16 CUDA matmul failed."
    else:
        diag = (
            f"GPU compatible for SDXL LoRA training with strict memory optimizations: "
            f"{gpu_name} ({total_vram_gb} GB VRAM)."
        )

    return GPUCompatibilityReport(
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        total_vram_gb=total_vram_gb,
        sdxl_lora_recommended=sdxl_ok,
        fp16_tensor_test_passed=fp16_ok,
        bitsandbytes_available=bitsandbytes_ok,
        xformers_available=xformers_ok,
        sdpa_available=sdpa_ok,
        recommended_optimizations=recommendations,
        sd15_fallback_available=True,
        diagnostics=diag,
    )
