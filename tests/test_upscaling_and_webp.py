"""Tests for upscaling aspect ratios, exact target dimensions, and WebP export."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from traya_studio.upscaling import UpscaleError, upscale_image
from traya_studio.webp_exporter import WebPExportError, export_webp


def test_upscale_banner_and_infographic_exact_dimensions() -> None:
    banner_native = Image.new("RGB", (1024, 576), (220, 210, 195))
    banner_up, banner_meta = upscale_image(banner_native, (1920, 1080), high_quality_mode=True)
    assert banner_up.size == (1920, 1080)
    assert banner_meta.aspect_ratio_delta < 0.01

    info_native = Image.new("RGB", (768, 1024), (250, 248, 244))
    info_up, info_meta = upscale_image(info_native, (1080, 1440), high_quality_mode=False)
    assert info_up.size == (1080, 1440)
    assert info_meta.aspect_ratio_delta == 0.0


def test_upscale_refuses_stretching_mismatched_aspect_ratio() -> None:
    square = Image.new("RGB", (1024, 1024), (200, 200, 200))
    with pytest.raises(UpscaleError, match="Refusing to stretch"):
        upscale_image(square, (1920, 1080))


def test_webp_export_quality_lossless_and_overwrite_guard(isolated_workspace: Path) -> None:
    img = Image.new("RGB", (1920, 1080), (210, 200, 185))
    out_file = isolated_workspace / "outputs" / "banners" / "botanical-haircare-banner.webp"

    res = export_webp(img, out_file, expected_size=(1920, 1080), quality=82)
    assert res.verified_format == "WEBP"
    assert res.quality == 82
    assert res.file_size_bytes > 0

    with pytest.raises(WebPExportError, match="Refusing to overwrite"):
        export_webp(img, out_file, expected_size=(1920, 1080), quality=82, allow_overwrite=False)

    lossless_file = isolated_workspace / "outputs" / "infographics" / "healthy-scalp-guide.webp"
    info_img = Image.new("RGB", (1080, 1440), (250, 248, 244))
    res_ll = export_webp(info_img, lossless_file, expected_size=(1080, 1440), quality=90, lossless=True)
    assert res_ll.lossless is True
    assert res_ll.width == 1080 and res_ll.height == 1440
