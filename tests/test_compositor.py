"""Tests for InfographicCompositor layouts, overflow checks, logo, and product photo compositing."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from traya_studio.compositor import (
    SUPPORTED_INFOGRAPHIC_LAYOUTS,
    InfographicCompositor,
    LayoutOverflowError,
    composite_product_photo,
)


@pytest.mark.parametrize("layout_name", SUPPORTED_INFOGRAPHIC_LAYOUTS)
def test_infographic_compositor_all_layouts(isolated_workspace: Path, layout_name: str) -> None:
    diagram = Image.new("RGB", (768, 1024), (240, 238, 232))
    logo_path = isolated_workspace / "logo.png"
    Image.new("RGBA", (120, 40), (65, 95, 72, 255)).save(logo_path)

    compositor = InfographicCompositor()
    spec = {
        "layout_name": layout_name,
        "section_label": "SCALP SCIENCE",
        "heading": "Understanding the Hair Growth Cycle",
        "subheading": "Minimal educational overview with clear visual hierarchy.",
        "callouts": [
            {"label": "Epidermis Layer", "anchor": [0.35, 0.40], "text_pos": [0.08, 0.36]},
            {"label": "Dermal Papilla", "anchor": [0.62, 0.65], "text_pos": [0.60, 0.66]},
        ],
        "footer": "Educational content provided by user",
    }

    composed = compositor.compose(diagram, spec, target_size=(1080, 1440), logo_path=logo_path)
    assert composed.size == (1080, 1440)


def test_infographic_compositor_detects_text_overflow() -> None:
    diagram = Image.new("RGB", (768, 1024), (245, 245, 245))
    compositor = InfographicCompositor()
    excessive_heading = " ".join(["Scalp"] * 120)

    with pytest.raises(LayoutOverflowError):
        compositor.compose(
            diagram,
            {"layout_name": "top_hero_callouts", "heading": excessive_heading},
            target_size=(1080, 1440),
        )


def test_product_photo_compositing(isolated_workspace: Path) -> None:
    banner_bg = Image.new("RGB", (1920, 1080), (226, 218, 206))
    cutout_path = isolated_workspace / "bottle.png"
    cutout = Image.new("RGBA", (300, 600), (0, 0, 0, 0))
    for x in range(80, 220):
        for y in range(60, 560):
            cutout.putpixel((x, y), (120, 75, 40, 255))
    cutout.save(cutout_path)

    result = composite_product_photo(banner_bg, cutout_path)
    assert result.size == (1920, 1080)
