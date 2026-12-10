"""Typed configuration loading, validation, and asset-type routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

VALID_ASSET_TYPES = ("banner", "infographic")
VALID_MODES = ("generate", "train")
VALID_QUALITY_PRESETS = ("draft", "balanced", "high")


class ConfigurationError(ValueError):
    """Raised when configuration values are missing or invalid."""


@dataclass(frozen=True)
class ModelSpec:
    """Base model specification and licensing metadata."""

    base_model_id: str
    model_revision: Optional[str]
    vae_fix_id: Optional[str]
    license_name: str
    commercial_use_note: str
    dtype: str
    local_model_path: Optional[str] = None


@dataclass(frozen=True)
class AdapterSpec:
    """LoRA adapter artifact specification."""

    name: str
    trigger_word: str
    artifact_dir: str
    weights_filename: str
    default_scale: float

    def weights_path(self, project_root: Path) -> Path:
        """Return the expected safetensors weights file path."""
        return (project_root / self.artifact_dir / self.weights_filename).resolve()


@dataclass(frozen=True)
class AssetSpec:
    """Routing specification for an asset category (banner or infographic)."""

    asset_type: str
    adapter_name: str
    trigger_word: str
    aspect_ratio: str
    native_width: int
    native_height: int
    final_width: int
    final_height: int
    upscale_strategy: str
    webp_quality: int
    webp_method: int
    webp_lossless: bool
    prompt_library_path: str
    dataset_dir: str
    output_subdir: str
    preview_filename: str
    allow_programmatic_text_overlay: bool


@dataclass(frozen=True)
class QualityPreset:
    """Inference parameters for a named quality preset."""

    num_inference_steps: int
    guidance_scale: float
    high_quality_upscale: bool


@dataclass(frozen=True)
class MemoryConfig:
    """GPU and system memory control flags."""

    batch_size: int
    enable_vae_slicing: bool
    enable_attention_slicing: bool
    enable_xformers_if_available: bool
    enable_cpu_offload_only_on_pressure: bool
    preview_max_dimension: int


@dataclass
class StudioConfig:
    """Top-level Traya AI Creative Studio configuration."""

    project_root: Path
    project_name: str
    version: str
    model: ModelSpec
    adapters: Dict[str, AdapterSpec]
    assets: Dict[str, AssetSpec]
    quality_presets: Dict[str, QualityPreset]
    paths: Dict[str, str]
    memory: MemoryConfig

    def get_asset_spec(self, asset_type: str) -> AssetSpec:
        """Return validated AssetSpec for the requested asset type."""
        normalized = asset_type.strip().lower()
        if normalized not in self.assets:
            raise ConfigurationError(
                f"Unsupported asset_type '{asset_type}'. Expected one of: {list(self.assets.keys())}."
            )
        return self.assets[normalized]

    def get_adapter_spec(self, asset_type: str) -> AdapterSpec:
        """Return AdapterSpec paired with the requested asset type."""
        normalized = asset_type.strip().lower()
        if normalized not in self.adapters:
            raise ConfigurationError(
                f"No adapter configured for asset_type '{asset_type}'."
            )
        return self.adapters[normalized]

    def get_quality_preset(self, preset_name: str) -> QualityPreset:
        """Return validated QualityPreset."""
        normalized = preset_name.strip().lower()
        if normalized not in self.quality_presets:
            raise ConfigurationError(
                f"Unsupported quality preset '{preset_name}'. "
                f"Expected one of: {list(self.quality_presets.keys())}."
            )
        return self.quality_presets[normalized]

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a path relative to project_root unless already absolute."""
        candidate = Path(relative_or_abs)
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()


@dataclass
class TrainingConfig:
    """Independent LoRA training configuration for one asset category."""

    project_root: Path
    adapter_name: str
    asset_type: str
    trigger_word: str
    dataset_dir: str
    output_dir: str
    checkpoint_dir: str
    validation_output_dir: str
    base_model_id: str
    model_revision: Optional[str]
    vae_fix_id: Optional[str]
    lora: Dict[str, Any]
    training: Dict[str, Any]
    dataset_preprocessing: Dict[str, Any]
    validation: Dict[str, Any]
    sd15_fallback: Dict[str, Any] = field(default_factory=dict)

    @property
    def aspect_buckets(self) -> List[Tuple[int, int]]:
        """Return integer (width, height) aspect-ratio buckets."""
        raw = self.dataset_preprocessing.get("aspect_buckets", [])
        return [(int(w), int(h)) for w, h in raw]

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve path relative to project_root."""
        candidate = Path(relative_or_abs)
        return candidate if candidate.is_absolute() else (self.project_root / candidate).resolve()


@dataclass(frozen=True)
class RuntimeExecutionConfig:
    """Validated user-facing notebook/CLI execution controls."""

    mode: str = "generate"
    asset_type: str = "banner"
    quality_preset: str = "high"
    number_of_images: int = 1
    seed: int = 42
    confirm_training: bool = False
    allow_sd15_fallback: bool = False
    use_benchmark_steps: bool = False
    resume_from_checkpoint: Optional[str] = None
    model_source: str = "huggingface"
    local_model_path: Optional[str] = None

    def validate(self) -> None:
        """Validate execution flags and enforce safety guards."""
        if self.mode not in VALID_MODES:
            raise ConfigurationError(f"Invalid MODE '{self.mode}'. Must be one of {VALID_MODES}.")
        if self.asset_type not in VALID_ASSET_TYPES:
            raise ConfigurationError(
                f"Invalid ASSET_TYPE '{self.asset_type}'. Must be one of {VALID_ASSET_TYPES}."
            )
        if self.quality_preset not in VALID_QUALITY_PRESETS:
            raise ConfigurationError(
                f"Invalid QUALITY_PRESET '{self.quality_preset}'. Must be one of {VALID_QUALITY_PRESETS}."
            )
        if self.number_of_images < 1 or self.number_of_images > 20:
            raise ConfigurationError("NUMBER_OF_IMAGES must be between 1 and 20.")
        if self.seed < 0:
            raise ConfigurationError("SEED must be a non-negative integer.")
        if self.mode == "train" and not self.confirm_training:
            raise ConfigurationError(
                "Training requires explicit confirmation: set CONFIRM_TRAINING = True to run MODE = 'train'."
            )
        if self.model_source not in ("huggingface", "local"):
            raise ConfigurationError("model_source must be 'huggingface' or 'local'.")
        if self.model_source == "local" and not self.local_model_path:
            raise ConfigurationError("local_model_path must be provided when model_source='local'.")


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration file must contain a YAML mapping: {path}")
    return data


def _validate_studio_data(data: Dict[str, Any]) -> None:
    required_top = ("project", "model", "adapters", "assets", "quality_presets", "paths", "memory")
    for key in required_top:
        if key not in data:
            raise ConfigurationError(f"Missing required section '{key}' in studio_config.yaml")

    for asset_key in VALID_ASSET_TYPES:
        if asset_key not in data["assets"]:
            raise ConfigurationError(f"Missing asset spec '{asset_key}' in studio_config.yaml")
        if asset_key not in data["adapters"]:
            raise ConfigurationError(f"Missing adapter spec '{asset_key}' in studio_config.yaml")

    banner_trigger = data["adapters"]["banner"]["trigger_word"]
    info_trigger = data["adapters"]["infographic"]["trigger_word"]
    if banner_trigger == info_trigger:
        raise ConfigurationError("Banner and infographic trigger words must be distinct.")

    if int(data["memory"]["batch_size"]) != 1:
        raise ConfigurationError("memory.batch_size must remain 1 for single-image Kaggle GPU safety.")


def load_studio_config(
    config_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> StudioConfig:
    """Load and validate the master StudioConfig."""
    root = (project_root or Path.cwd()).resolve()
    resolved_cfg = config_path or (root / "configs" / "studio_config.yaml")
    data = _load_yaml(resolved_cfg)
    _validate_studio_data(data)

    model_raw = data["model"]
    model = ModelSpec(
        base_model_id=model_raw["base_model_id"],
        model_revision=model_raw.get("model_revision"),
        vae_fix_id=model_raw.get("vae_fix_id"),
        license_name=model_raw["license_name"],
        commercial_use_note=model_raw["commercial_use_note"].strip(),
        dtype=model_raw.get("dtype", "float16"),
        local_model_path=model_raw.get("local_model_path"),
    )

    adapters = {
        key: AdapterSpec(**val)
        for key, val in data["adapters"].items()
    }
    assets = {
        key: AssetSpec(**val)
        for key, val in data["assets"].items()
    }
    presets = {
        key: QualityPreset(**val)
        for key, val in data["quality_presets"].items()
    }
    memory = MemoryConfig(**data["memory"])

    return StudioConfig(
        project_root=root,
        project_name=data["project"]["name"],
        version=data["project"]["version"],
        model=model,
        adapters=adapters,
        assets=assets,
        quality_presets=presets,
        paths=dict(data["paths"]),
        memory=memory,
    )


def load_training_config(
    asset_type: str,
    project_root: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> TrainingConfig:
    """Load independent training config for either 'banner' or 'infographic'."""
    normalized = asset_type.strip().lower()
    if normalized not in VALID_ASSET_TYPES:
        raise ConfigurationError(
            f"Unsupported training asset_type '{asset_type}'. Must be one of {VALID_ASSET_TYPES}."
        )
    root = (project_root or Path.cwd()).resolve()
    default_file = "banner_training.yaml" if normalized == "banner" else "infographic_training.yaml"
    resolved_cfg = config_path or (root / "configs" / default_file)
    data = _load_yaml(resolved_cfg)

    if data.get("asset_type") != normalized:
        raise ConfigurationError(
            f"Training config mismatch: expected asset_type '{normalized}', got '{data.get('asset_type')}'."
        )

    expected_dataset_dir = "datasets/banners" if normalized == "banner" else "datasets/infographics"
    if data.get("dataset_dir") != expected_dataset_dir:
        raise ConfigurationError(
            f"Dataset isolation violation: {normalized} training must use '{expected_dataset_dir}', "
            f"got '{data.get('dataset_dir')}'."
        )

    return TrainingConfig(
        project_root=root,
        adapter_name=data["adapter_name"],
        asset_type=data["asset_type"],
        trigger_word=data["trigger_word"],
        dataset_dir=data["dataset_dir"],
        output_dir=data["output_dir"],
        checkpoint_dir=data["checkpoint_dir"],
        validation_output_dir=data["validation_output_dir"],
        base_model_id=data["base_model_id"],
        model_revision=data.get("model_revision"),
        vae_fix_id=data.get("vae_fix_id"),
        lora=dict(data["lora"]),
        training=dict(data["training"]),
        dataset_preprocessing=dict(data["dataset_preprocessing"]),
        validation=dict(data["validation"]),
        sd15_fallback=dict(data.get("sd15_fallback", {})),
    )
