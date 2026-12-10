"""Pillow-based WebP export engine with dimension, format, and size verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import Image


class WebPExportError(ValueError):
    """Raised when WebP export validation or collision rules fail."""


@dataclass(frozen=True)
class ExportResult:
    """Metadata returned after exporting and verifying a WebP file."""

    output_path: str
    width: int
    height: int
    quality: int
    method: int
    lossless: bool
    file_size_bytes: int
    file_size_kb: float
    verified_format: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def export_webp(
    image: Image.Image,
    output_path: Path,
    expected_size: Tuple[int, int],
    quality: int = 82,
    method: int = 6,
    lossless: bool = False,
    allow_overwrite: bool = False,
) -> ExportResult:
    """Export an exact-dimension RGB/RGBA Pillow image to WebP and verify output integrity."""
    if image.size != expected_size:
        raise WebPExportError(
            f"Image size {image.size} does not match expected output dimensions {expected_size}."
        )
    if not (1 <= quality <= 100):
        raise WebPExportError(f"WebP quality must be between 1 and 100, got {quality}.")
    if not (0 <= method <= 6):
        raise WebPExportError(f"WebP method must be between 0 and 6, got {method}.")
    if output_path.suffix.lower() != ".webp":
        raise WebPExportError(f"Output path must end in .webp, got {output_path.name}.")
    if output_path.exists() and not allow_overwrite:
        raise WebPExportError(
            f"Refusing to overwrite existing file without explicit permission: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_img = image.convert("RGBA") if image.mode == "RGBA" else image.convert("RGB")

    # Save without forwarding untrusted EXIF blobs; WebP stores clean RGB payload
    export_img.save(
        output_path,
        format="WEBP",
        quality=quality,
        method=method,
        lossless=lossless,
    )

    with Image.open(output_path) as verified:
        verified.load()
        if verified.format != "WEBP":
            raise WebPExportError(f"Exported file format is {verified.format}, expected WEBP.")
        if verified.size != expected_size:
            raise WebPExportError(
                f"Verified WebP size {verified.size} does not match expected {expected_size}."
            )
        verified_fmt = verified.format

    file_size = output_path.stat().st_size
    if file_size <= 0:
        raise WebPExportError(f"Exported WebP file is empty: {output_path}")

    return ExportResult(
        output_path=str(output_path),
        width=expected_size[0],
        height=expected_size[1],
        quality=quality,
        method=method,
        lossless=lossless,
        file_size_bytes=file_size,
        file_size_kb=round(file_size / 1024.0, 2),
        verified_format=verified_fmt,
    )


def save_small_preview_jpeg(
    image: Image.Image,
    preview_path: Path,
    max_dimension: int = 480,
    quality: int = 80,
) -> Path:
    """Save a small JPEG preview copy for notebook display without keeping full-res output refs."""
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview = image.convert("RGB")
    preview.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    preview.save(preview_path, format="JPEG", quality=quality, optimize=True)
    return preview_path
