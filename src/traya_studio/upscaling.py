"""Aspect-ratio-preserving image upscaling with exact target dimensions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple

from PIL import Image, ImageFilter


class UpscaleError(ValueError):
    """Raised when image dimensions or aspect ratios violate upscaling constraints."""


@dataclass(frozen=True)
class UpscaleResult:
    """Details of an upscaling operation."""

    source_size: Tuple[int, int]
    target_size: Tuple[int, int]
    strategy: str
    high_quality_mode: bool
    aspect_ratio_delta: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_aspect_ratio_delta(size_a: Tuple[int, int], size_b: Tuple[int, int]) -> float:
    """Return absolute difference in width/height aspect ratio between two sizes."""
    ar_a = size_a[0] / size_a[1]
    ar_b = size_b[0] / size_b[1]
    return round(abs(ar_a - ar_b), 6)


def upscale_image(
    image: Image.Image,
    target_size: Tuple[int, int],
    strategy: str = "lanczos_unsharp",
    high_quality_mode: bool = False,
    max_aspect_delta: float = 0.03,
) -> tuple[Image.Image, UpscaleResult]:
    """Upscale an image deterministically without stretching or fabricating detail claims.

    Uses multi-pass Lanczos resampling when high_quality_mode is enabled, followed by
    a gentle unsharp mask tuned for crisp edges without halo artifacts.
    """
    src_w, src_h = image.size
    tgt_w, tgt_h = target_size
    if src_w <= 0 or src_h <= 0 or tgt_w <= 0 or tgt_h <= 0:
        raise UpscaleError(f"Invalid dimensions: source={image.size}, target={target_size}")

    delta = compute_aspect_ratio_delta(image.size, target_size)
    if delta > max_aspect_delta:
        raise UpscaleError(
            f"Aspect ratio mismatch (delta={delta}) between source {image.size} and target {target_size}. "
            "Refusing to stretch image."
        )

    working = image.convert("RGB")
    if (src_w, src_h) == (tgt_w, tgt_h):
        return working, UpscaleResult(
            source_size=(src_w, src_h),
            target_size=target_size,
            strategy=strategy,
            high_quality_mode=high_quality_mode,
            aspect_ratio_delta=delta,
        )

    if high_quality_mode and tgt_w > src_w * 1.4:
        # Two-stage progressive Lanczos reduces ringing compared to a single large jump
        mid_w = round((src_w + tgt_w) / 2)
        mid_h = round((src_h + tgt_h) / 2)
        working = working.resize((mid_w, mid_h), Image.Resampling.LANCZOS)

    upscaled = working.resize((tgt_w, tgt_h), Image.Resampling.LANCZOS)

    if strategy == "lanczos_unsharp":
        percent = 65 if high_quality_mode else 45
        upscaled = upscaled.filter(ImageFilter.UnsharpMask(radius=1.1, percent=percent, threshold=3))

    if upscaled.size != target_size:
        raise UpscaleError(f"Upscaled size {upscaled.size} does not match expected {target_size}.")

    return upscaled, UpscaleResult(
        source_size=(src_w, src_h),
        target_size=target_size,
        strategy=strategy,
        high_quality_mode=high_quality_mode,
        aspect_ratio_delta=delta,
    )
