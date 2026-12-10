"""Single-image-at-a-time generation pipeline with upscaling, compositing, WebP export, and cleanup."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from traya_studio.compositor import InfographicCompositor, composite_product_photo
from traya_studio.config import RuntimeExecutionConfig, StudioConfig
from traya_studio.logging_utils import get_logger
from traya_studio.memory import cleanup_memory, get_primary_vram_mb
from traya_studio.naming import resolve_unique_webp_path
from traya_studio.prompts import BuiltPrompt, PromptLibrary
from traya_studio.sdxl_pipeline import ImageGeneratorBackend
from traya_studio.upscaling import upscale_image
from traya_studio.webp_exporter import ExportResult, export_webp, save_small_preview_jpeg

logger = get_logger(__name__)


@dataclass
class GeneratedAssetRecord:
    """Manifest record for a single generated creative asset."""

    asset_type: str
    adapter_name: str
    trigger_word: str
    template_name: str
    seed: int
    prompt: str
    negative_prompt: str
    native_size: tuple[int, int]
    final_size: tuple[int, int]
    output_webp_path: str
    preview_jpg_path: str
    file_size_kb: float
    webp_quality: int
    webp_lossless: bool
    generation_time_sec: float
    vram_before_mb: Optional[float]
    vram_after_mb: Optional[float]
    model_id: str
    model_revision: Optional[str]
    used_reference_image: bool
    used_product_composite: bool
    created_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _append_json_list(path: Path, entry: Dict[str, Any], top_key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {top_key: []}
    else:
        payload = {top_key: []}
    items = payload.setdefault(top_key, [])
    items.append(entry)
    payload["count"] = len(items)
    payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class GenerationPipeline:
    """Orchestrates end-to-end single-image generation, export, manifest logging, and memory cleanup."""

    def __init__(self, config: StudioConfig, backend: ImageGeneratorBackend) -> None:
        self.config = config
        self.backend = backend
        self.compositor = InfographicCompositor()

    def run(
        self,
        runtime_cfg: RuntimeExecutionConfig,
        template_name: Optional[str] = None,
        prompt_overrides: Optional[Dict[str, str]] = None,
        custom_prompt: Optional[str] = None,
        preferred_slug: Optional[str] = None,
        text_spec: Optional[Dict[str, Any]] = None,
        logo_path: Optional[Path] = None,
        reference_image_path: Optional[Path] = None,
        reference_strength: float = 0.45,
        product_cutout_path: Optional[Path] = None,
        lossless_webp: Optional[bool] = None,
        allow_overwrite: bool = False,
    ) -> List[GeneratedAssetRecord]:
        """Generate `runtime_cfg.number_of_images` sequentially, freeing memory after each image."""
        runtime_cfg.validate()
        if runtime_cfg.mode != "generate":
            raise ValueError("GenerationPipeline.run requires runtime_cfg.mode == 'generate'.")

        asset_spec = self.config.get_asset_spec(runtime_cfg.asset_type)
        preset = self.config.get_quality_preset(runtime_cfg.quality_preset)
        prompt_lib = PromptLibrary(self.config.resolve_path(asset_spec.prompt_library_path))

        built: BuiltPrompt = prompt_lib.build_prompt(
            template_name=template_name,
            overrides=prompt_overrides,
            custom_prompt=custom_prompt,
            text_spec=text_spec,
        )

        # Ensure adapter exists and base model is loaded before loop
        self.backend.switch_adapter(asset_spec.asset_type)

        output_dir = self.config.resolve_path(self.config.paths["outputs_dir"]) / asset_spec.output_subdir
        previews_dir = self.config.resolve_path(self.config.paths["previews_dir"])
        manifest_path = self.config.resolve_path(self.config.paths["manifests_dir"]) / "generation_manifest.json"
        report_path = self.config.resolve_path(self.config.paths["reports_dir"]) / "generation_report.json"

        ref_image: Optional[Image.Image] = None
        if reference_image_path is not None:
            if not reference_image_path.exists():
                raise FileNotFoundError(f"Reference image not found: {reference_image_path}")
            with Image.open(reference_image_path) as loaded_ref:
                ref_image = loaded_ref.convert("RGB")

        records: List[GeneratedAssetRecord] = []
        native_size = (asset_spec.native_width, asset_spec.native_height)
        final_size = (asset_spec.final_width, asset_spec.final_height)
        use_lossless = asset_spec.webp_lossless if lossless_webp is None else lossless_webp

        try:
            for idx in range(runtime_cfg.number_of_images):
                img_seed = runtime_cfg.seed + idx
                vram_before = get_primary_vram_mb().get("allocated_mb")
                t0 = time.perf_counter()

                native_img = self.backend.generate_native(
                    asset_type=asset_spec.asset_type,
                    prompt=built.prompt,
                    negative_prompt=built.negative_prompt,
                    width=asset_spec.native_width,
                    height=asset_spec.native_height,
                    num_inference_steps=preset.num_inference_steps,
                    guidance_scale=preset.guidance_scale,
                    seed=img_seed,
                    reference_image=ref_image,
                    reference_strength=reference_strength,
                )

                if native_img.size != native_size:
                    raise ValueError(
                        f"Generated native image size {native_img.size} != expected {native_size}."
                    )

                upscaled_img, _ = upscale_image(
                    native_img,
                    target_size=final_size,
                    strategy=asset_spec.upscale_strategy,
                    high_quality_mode=preset.high_quality_upscale,
                )

                if asset_spec.asset_type == "infographic" and built.text_spec:
                    final_img = self.compositor.compose(
                        diagram_image=upscaled_img,
                        text_spec=built.text_spec,
                        target_size=final_size,
                        logo_path=logo_path,
                    )
                    upscaled_img.close()
                elif asset_spec.asset_type == "banner" and product_cutout_path is not None:
                    final_img = composite_product_photo(upscaled_img, product_cutout_path)
                    upscaled_img.close()
                else:
                    final_img = upscaled_img

                slug_source = preferred_slug or (
                    built.text_spec.get("heading") if built.text_spec else built.template_name.replace("_", " ")
                )
                webp_path = resolve_unique_webp_path(
                    description=str(slug_source),
                    output_dir=output_dir,
                    asset_type=asset_spec.asset_type,
                    preferred_slug=preferred_slug,
                    allow_overwrite=allow_overwrite,
                )

                export_res: ExportResult = export_webp(
                    image=final_img,
                    output_path=webp_path,
                    expected_size=final_size,
                    quality=asset_spec.webp_quality,
                    method=asset_spec.webp_method,
                    lossless=use_lossless,
                    allow_overwrite=allow_overwrite,
                )

                preview_path = previews_dir / asset_spec.preview_filename
                save_small_preview_jpeg(
                    final_img,
                    preview_path=preview_path,
                    max_dimension=self.config.memory.preview_max_dimension,
                )

                elapsed = round(time.perf_counter() - t0, 4)

                # Release full-res temporary images immediately before memory reporting
                native_img.close()
                final_img.close()
                del native_img, final_img
                cleanup_memory()
                vram_after = get_primary_vram_mb().get("allocated_mb")

                record = GeneratedAssetRecord(
                    asset_type=asset_spec.asset_type,
                    adapter_name=asset_spec.adapter_name,
                    trigger_word=asset_spec.trigger_word,
                    template_name=built.template_name,
                    seed=img_seed,
                    prompt=built.prompt,
                    negative_prompt=built.negative_prompt,
                    native_size=native_size,
                    final_size=final_size,
                    output_webp_path=export_res.output_path,
                    preview_jpg_path=str(preview_path),
                    file_size_kb=export_res.file_size_kb,
                    webp_quality=export_res.quality,
                    webp_lossless=export_res.lossless,
                    generation_time_sec=elapsed,
                    vram_before_mb=vram_before,
                    vram_after_mb=vram_after,
                    model_id=self.config.model.base_model_id,
                    model_revision=self.backend.resolved_revision,
                    used_reference_image=ref_image is not None,
                    used_product_composite=product_cutout_path is not None and asset_spec.asset_type == "banner",
                    created_utc=datetime.now(timezone.utc).isoformat(),
                )
                records.append(record)

                _append_json_list(manifest_path, record.to_dict(), top_key="generations")
                _append_json_list(
                    report_path,
                    {
                        "asset_type": record.asset_type,
                        "output_webp": Path(record.output_webp_path).name,
                        "dimensions": f"{record.final_size[0]}x{record.final_size[1]}",
                        "file_size_kb": record.file_size_kb,
                        "generation_time_sec": record.generation_time_sec,
                        "vram_before_mb": record.vram_before_mb,
                        "vram_after_mb": record.vram_after_mb,
                        "created_utc": record.created_utc,
                    },
                    top_key="reports",
                )
                logger.info(
                    "Generated %s (%dx%d, %.1f KB) in %.2fs -> %s",
                    record.asset_type,
                    record.final_size[0],
                    record.final_size[1],
                    record.file_size_kb,
                    record.generation_time_sec,
                    record.output_webp_path,
                )
        finally:
            if ref_image is not None:
                ref_image.close()
                del ref_image
            cleanup_memory()

        return records
