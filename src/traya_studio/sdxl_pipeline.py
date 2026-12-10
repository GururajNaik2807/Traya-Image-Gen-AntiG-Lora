"""Shared SDXL base model loader, single-adapter switcher, and mock test backend."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from PIL import Image, ImageDraw

from traya_studio.config import AdapterSpec, AssetSpec, StudioConfig
from traya_studio.logging_utils import get_logger
from traya_studio.memory import cleanup_memory

logger = get_logger(__name__)


class MissingAdapterError(FileNotFoundError):
    """Raised when required trained LoRA weights are missing."""


class ModelLoadError(RuntimeError):
    """Raised when SDXL model loading fails."""


class ImageGeneratorBackend(Protocol):
    """Protocol implemented by both live SDXLStudioEngine and CPU-only MockSDXLEngine."""

    active_adapter: Optional[str]
    resolved_revision: Optional[str]

    def load_base_model(self) -> float: ...
    def switch_adapter(self, asset_type: str) -> float: ...
    def generate_native(
        self,
        asset_type: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        reference_image: Optional[Image.Image] = None,
        reference_strength: float = 0.45,
    ) -> Image.Image: ...


@dataclass
class AdapterState:
    """Tracks currently loaded adapter inside the shared SDXL pipeline."""

    adapter_name: str
    weights_path: Path
    scale: float


def build_missing_adapter_message(adapter_spec: AdapterSpec, asset_type: str, project_root: Path) -> str:
    """Return actionable instructions when a required LoRA artifact is missing."""
    expected = adapter_spec.weights_path(project_root)
    return (
        f"Trained LoRA adapter '{adapter_spec.name}' for asset type '{asset_type}' was not found at:\n"
        f"  {expected}\n\n"
        "Generation cannot proceed without a trained adapter (automatic silent training is disabled).\n"
        "How to resolve:\n"
        f"  1. Train it explicitly in the Kaggle notebook by setting MODE = 'train', "
        f"ASSET_TYPE = '{asset_type}', and CONFIRM_TRAINING = True.\n"
        f"  2. OR attach your previously saved Kaggle Dataset containing '{adapter_spec.weights_filename}' "
        f"and copy/link it to '{expected}'."
    )


class SDXLStudioEngine:
    """Manages one shared SDXL 1.0 base model and switches between independent LoRA adapters."""

    def __init__(
        self,
        config: StudioConfig,
        model_source: str = "huggingface",
        local_model_path: Optional[str] = None,
    ) -> None:
        self.config = config
        self.model_source = model_source
        self.local_model_path = local_model_path or config.model.local_model_path
        self.pipe: Any = None
        self.img2img_pipe: Any = None
        self.active_adapter: Optional[str] = None
        self._loaded_adapters: Dict[str, AdapterState] = {}
        self.resolved_revision: Optional[str] = config.model.model_revision

    def load_base_model(self) -> float:
        """Load the shared SDXL 1.0 base model once with Kaggle T4 memory optimizations."""
        if self.pipe is not None:
            return 0.0

        start = time.perf_counter()
        try:
            import torch  # type: ignore
            from diffusers import AutoencoderKL, StableDiffusionXLPipeline  # type: ignore
        except ImportError as exc:
            raise ModelLoadError(
                "diffusers/torch not available. Run SDXL inference in Kaggle GPU environment."
            ) from exc

        model_ref = (
            self.local_model_path
            if (self.model_source == "local" and self.local_model_path)
            else self.config.model.base_model_id
        )
        local_only = self.model_source == "local"
        dtype = torch.float16 if (self.config.model.dtype == "float16" and torch.cuda.is_available()) else torch.float32

        vae = None
        if self.config.model.vae_fix_id and not local_only:
            try:
                vae = AutoencoderKL.from_pretrained(
                    self.config.model.vae_fix_id,
                    torch_dtype=dtype,
                )
            except Exception as exc:
                logger.warning("Could not load fp16-fix VAE (%s); using base model VAE.", exc)

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "use_safetensors": True,
            "local_files_only": local_only,
        }
        if dtype == torch.float16 and not local_only:
            load_kwargs["variant"] = "fp16"
        if self.config.model.model_revision and not local_only:
            load_kwargs["revision"] = self.config.model.model_revision
        if vae is not None:
            load_kwargs["vae"] = vae

        self.pipe = StableDiffusionXLPipeline.from_pretrained(model_ref, **load_kwargs)
        self.resolved_revision = getattr(self.pipe.config, "_commit_hash", None) or self.resolved_revision

        if torch.cuda.is_available():
            try:
                self.pipe.to("cuda")
            except torch.cuda.OutOfMemoryError:
                if self.config.memory.enable_cpu_offload_only_on_pressure:
                    logger.warning("VRAM pressure during model load; enabling sequential CPU offload.")
                    self.pipe.enable_model_cpu_offload()
                else:
                    raise

        if self.config.memory.enable_vae_slicing:
            self.pipe.enable_vae_slicing()
        if self.config.memory.enable_attention_slicing:
            self.pipe.enable_attention_slicing("auto")
        if self.config.memory.enable_xformers_if_available:
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

        elapsed = round(time.perf_counter() - start, 4)
        logger.info("Loaded shared SDXL base model (%s) in %.2fs.", model_ref, elapsed)
        return elapsed

    def switch_adapter(self, asset_type: str) -> float:
        """Activate only the LoRA adapter matching `asset_type`, keeping base SDXL loaded."""
        adapter_spec = self.config.get_adapter_spec(asset_type)
        weights_path = adapter_spec.weights_path(self.config.project_root)
        if not weights_path.exists() or weights_path.stat().st_size == 0:
            raise MissingAdapterError(
                build_missing_adapter_message(adapter_spec, asset_type, self.config.project_root)
            )

        if self.pipe is None:
            self.load_base_model()

        if self.active_adapter == adapter_spec.name:
            return 0.0

        start = time.perf_counter()
        if adapter_spec.name not in self._loaded_adapters:
            self.pipe.load_lora_weights(
                str(weights_path.parent),
                weight_name=weights_path.name,
                adapter_name=adapter_spec.name,
            )
            self._loaded_adapters[adapter_spec.name] = AdapterState(
                adapter_name=adapter_spec.name,
                weights_path=weights_path,
                scale=adapter_spec.default_scale,
            )

        # Ensure ONLY the selected adapter is active
        self.pipe.set_adapters([adapter_spec.name], adapter_weights=[adapter_spec.default_scale])
        self.active_adapter = adapter_spec.name
        elapsed = round(time.perf_counter() - start, 4)
        logger.info("Switched active LoRA adapter to '%s' in %.2fs.", adapter_spec.name, elapsed)
        return elapsed

    def generate_native(
        self,
        asset_type: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        reference_image: Optional[Image.Image] = None,
        reference_strength: float = 0.45,
    ) -> Image.Image:
        """Generate a single native-resolution image with the selected adapter active."""
        import torch  # type: ignore

        self.switch_adapter(asset_type)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)

        if reference_image is not None:
            from diffusers import StableDiffusionXLImg2ImgPipeline  # type: ignore

            # Share loaded components without duplicating weights in VRAM
            if self.img2img_pipe is None:
                self.img2img_pipe = StableDiffusionXLImg2ImgPipeline(**self.pipe.components)
            ref_resized = reference_image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            result = self.img2img_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=ref_resized,
                strength=reference_strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
        else:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )

        image = result.images[0]
        del result
        cleanup_memory()
        return image


class MockSDXLEngine:
    """Deterministic CPU-only mock backend for local testing without SDXL weights."""

    def __init__(self, config: StudioConfig, require_adapter_file: bool = True) -> None:
        self.config = config
        self.require_adapter_file = require_adapter_file
        self.base_loaded = False
        self.active_adapter: Optional[str] = None
        self.resolved_revision: Optional[str] = "mock-revision-cpu-test"
        self.switch_history: list[str] = []

    def load_base_model(self) -> float:
        self.base_loaded = True
        return 0.01

    def switch_adapter(self, asset_type: str) -> float:
        adapter_spec = self.config.get_adapter_spec(asset_type)
        if self.require_adapter_file:
            w_path = adapter_spec.weights_path(self.config.project_root)
            if not w_path.exists() or w_path.stat().st_size == 0:
                raise MissingAdapterError(
                    build_missing_adapter_message(adapter_spec, asset_type, self.config.project_root)
                )
        if not self.base_loaded:
            self.load_base_model()
        if self.active_adapter == adapter_spec.name:
            return 0.0
        self.active_adapter = adapter_spec.name
        self.switch_history.append(adapter_spec.name)
        return 0.01

    def generate_native(
        self,
        asset_type: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        reference_image: Optional[Image.Image] = None,
        reference_strength: float = 0.45,
    ) -> Image.Image:
        self.switch_adapter(asset_type)
        # Render clean synthetic gradient/diagram placeholder at exact native dimensions
        bg_color = (232, 224, 212) if asset_type == "banner" else (250, 248, 244)
        canvas = Image.new("RGB", (width, height), bg_color)
        draw = ImageDraw.Draw(canvas)
        if asset_type == "banner":
            # Soft warm travertine pedestal block on right third, clean negative space on left
            draw.rectangle(
                [int(width * 0.58), int(height * 0.55), int(width * 0.90), int(height * 0.90)],
                fill=(206, 193, 174),
            )
            draw.rounded_rectangle(
                [int(width * 0.70), int(height * 0.24), int(width * 0.79), int(height * 0.62)],
                radius=14,
                fill=(136, 84, 46),
            )
        else:
            # Minimal abstract anatomical follicle curves in center (no text)
            cx, cy = width // 2, int(height * 0.52)
            draw.ellipse([cx - 110, cy - 160, cx + 110, cy + 160], outline=(88, 114, 92), width=5)
            draw.ellipse([cx - 55, cy + 40, cx + 55, cy + 145], fill=(198, 128, 102))
            draw.line([(cx, cy - 190), (cx, cy + 80)], fill=(65, 75, 68), width=8)
        return canvas
