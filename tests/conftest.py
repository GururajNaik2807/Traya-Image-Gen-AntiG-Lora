"""Shared pytest fixtures for CPU-only Traya AI Creative Studio tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def isolated_workspace(tmp_path: Path) -> Path:
    """Create a temporary workspace with repo configs and prompts copied over."""
    shutil.copytree(PROJECT_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(PROJECT_ROOT / "prompts", tmp_path / "prompts")
    for sub in (
        "datasets/banners/images",
        "datasets/banners/captions",
        "datasets/infographics/images",
        "datasets/infographics/captions",
        "outputs/banners",
        "outputs/infographics",
        "outputs/previews",
        "outputs/manifests",
        "outputs/reports",
        "artifacts/adapters/traya_banner",
        "artifacts/adapters/traya_infographic",
    ):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return tmp_path


def make_test_image(path: Path, size: tuple[int, int], color: tuple[int, int, int] = (200, 190, 175), pattern: int = 0) -> Path:
    """Save a synthetic RGB test image with distinct geometry for dedup tests."""
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20 + pattern * 30, 20, size[0] // 2, size[1] // 2], fill=(90, 120, 95))
    draw.ellipse([size[0] // 3, size[1] // 3, size[0] - 40, size[1] - 40], outline=(160, 95, 70), width=6)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
