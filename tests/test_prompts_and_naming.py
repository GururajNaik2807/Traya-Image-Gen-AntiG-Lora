"""Tests for independent prompt libraries, validation, and filename generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from traya_studio.naming import (
    build_descriptive_slug,
    is_valid_output_filename,
    resolve_unique_webp_path,
)
from traya_studio.prompts import PromptLibrary, PromptValidationError


def test_banner_and_infographic_prompt_libraries(isolated_workspace: Path) -> None:
    banner_lib = PromptLibrary(isolated_workspace / "prompts" / "banner_prompts.json")
    info_lib = PromptLibrary(isolated_workspace / "prompts" / "infographic_prompts.json")

    built_banner = banner_lib.build_prompt()
    assert "cleartraya_banner" in built_banner.prompt
    assert "cleartraya_infographic" not in built_banner.prompt
    assert built_banner.text_spec is None

    built_info = info_lib.build_prompt()
    assert "cleartraya_infographic" in built_info.prompt
    assert built_info.text_spec is not None
    assert "heading" in built_info.text_spec


def test_prompt_validation_blocks_text_in_banner_and_unverified_claims_in_infographic(
    isolated_workspace: Path,
) -> None:
    banner_lib = PromptLibrary(isolated_workspace / "prompts" / "banner_prompts.json")
    with pytest.raises(PromptValidationError):
        banner_lib.build_prompt(custom_prompt="serum bottle with headline text on left")

    with pytest.raises(PromptValidationError):
        banner_lib.build_prompt(custom_prompt="cleartraya_infographic wrong trigger")

    info_lib = PromptLibrary(isolated_workspace / "prompts" / "infographic_prompts.json")
    with pytest.raises(PromptValidationError):
        info_lib.build_prompt(
            text_spec={
                "heading": "95% more regrowth guaranteed",
                "layout_name": "top_hero_callouts",
            }
        )


def test_filename_generation_and_duplicate_safety(isolated_workspace: Path) -> None:
    out_dir = isolated_workspace / "outputs" / "banners"

    slug = build_descriptive_slug("cleartraya_banner, Premium Hair Serum Campaign 20261210", asset_type="banner")
    parts = slug.split("-")
    assert 3 <= len(parts) <= 5
    assert "20261210" not in slug

    first = resolve_unique_webp_path("Premium Hair Serum Campaign", out_dir, asset_type="banner")
    assert first.name == "premium-hair-serum-campaign.webp"
    assert is_valid_output_filename(first.name)

    first.write_bytes(b"placeholder")
    second = resolve_unique_webp_path("Premium Hair Serum Campaign", out_dir, asset_type="banner")
    assert second.name == "premium-hair-serum-campaign-2.webp"
    assert second != first
    assert is_valid_output_filename(second.name)
