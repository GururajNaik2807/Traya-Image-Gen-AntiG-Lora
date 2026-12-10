"""Tests for dataset validation, duplicate detection, captions, and aspect-ratio bucketing."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from tests.conftest import make_test_image
from traya_studio.config import RuntimeExecutionConfig, load_training_config
from traya_studio.dataset import (
    DatasetValidationError,
    create_starter_captions,
    preprocess_image_to_bucket,
    select_aspect_bucket,
    update_caption,
    validate_dataset,
)
from traya_studio.trainer import TrainingError, prepare_training_plan


def test_dataset_validation_valid_and_manifest(isolated_workspace: Path) -> None:
    cfg = load_training_config("banner", project_root=isolated_workspace)
    ds_dir = cfg.resolve_path(cfg.dataset_dir)

    make_test_image(ds_dir / "images" / "serum_01.jpg", (1280, 720), pattern=0)
    make_test_image(ds_dir / "images" / "serum_02.webp", (1024, 640), color=(180, 175, 165), pattern=4)
    update_caption(ds_dir, "serum_01", "amber serum bottle on stone", cfg.trigger_word)
    update_caption(ds_dir, "serum_02", "botanical hair oil bottle in sunlight", cfg.trigger_word)

    records, report = validate_dataset(ds_dir, cfg.trigger_word, cfg.dataset_preprocessing)
    assert report.is_ready_for_training is True
    assert report.valid_count == 2
    assert (ds_dir / "dataset_manifest.json").exists()
    assert (ds_dir / "dataset_report.json").exists()
    assert records[0].assigned_bucket == (1024, 576)


def test_dataset_detects_corrupt_duplicates_low_res_extreme_ar_and_bad_captions(isolated_workspace: Path) -> None:
    cfg = load_training_config("banner", project_root=isolated_workspace)
    ds_dir = cfg.resolve_path(cfg.dataset_dir)

    # Corrupted file
    (ds_dir / "images" / "broken.png").write_bytes(b"not-an-image")
    (ds_dir / "captions" / "broken.txt").write_text("cleartraya_banner, broken", encoding="utf-8")

    # Exact duplicate pair
    p1 = make_test_image(ds_dir / "images" / "orig.png", (1024, 576), pattern=1)
    (ds_dir / "images" / "copy.png").write_bytes(p1.read_bytes())
    update_caption(ds_dir, "orig", "clean editorial bottle", cfg.trigger_word)
    update_caption(ds_dir, "copy", "clean editorial bottle", cfg.trigger_word)

    # Low resolution + extreme aspect ratio
    make_test_image(ds_dir / "images" / "tiny.jpg", (200, 100), pattern=2)
    update_caption(ds_dir, "tiny", "small bottle", cfg.trigger_word)

    make_test_image(ds_dir / "images" / "ultrawide.jpg", (2400, 400), pattern=3)
    update_caption(ds_dir, "ultrawide", "panoramic strip", cfg.trigger_word)

    # Cross-contaminated caption
    make_test_image(ds_dir / "images" / "wrong_trigger.jpg", (1024, 576), color=(140, 160, 140), pattern=5)
    (ds_dir / "captions" / "wrong_trigger.txt").write_text("cleartraya_infographic, mixed", encoding="utf-8")

    # Empty caption + orphan caption
    make_test_image(ds_dir / "images" / "empty_cap.jpg", (1024, 576), color=(110, 130, 150), pattern=6)
    (ds_dir / "captions" / "empty_cap.txt").write_text("   \n", encoding="utf-8")
    (ds_dir / "captions" / "orphan.txt").write_text("cleartraya_banner, orphan", encoding="utf-8")

    _, report = validate_dataset(ds_dir, cfg.trigger_word, cfg.dataset_preprocessing)
    assert report.is_ready_for_training is False
    assert "broken.png" in report.corrupted_files
    assert len(report.exact_duplicates) == 1
    assert any(item["file"] == "tiny.jpg" for item in report.low_resolution_files)
    assert any(item["file"] == "ultrawide.jpg" for item in report.extreme_aspect_ratio_files)
    assert "empty_cap.txt" in report.empty_captions
    assert "orphan.txt" in report.orphan_captions
    assert len(report.cross_contaminated_captions) == 1


def test_caption_editing_and_starter_templates(isolated_workspace: Path) -> None:
    cfg = load_training_config("infographic", project_root=isolated_workspace)
    ds_dir = cfg.resolve_path(cfg.dataset_dir)
    make_test_image(ds_dir / "images" / "follicle_01.png", (768, 1024))

    created = create_starter_captions(ds_dir, cfg.trigger_word, "minimal scalp follicle illustration")
    assert len(created) == 1
    assert cfg.trigger_word in created[0].read_text(encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        update_caption(ds_dir, "follicle_01", "   ", cfg.trigger_word)

    with pytest.raises(DatasetValidationError):
        update_caption(
            ds_dir,
            "follicle_01",
            "cleartraya_banner, invalid cross trigger",
            cfg.trigger_word,
            forbidden_triggers=["cleartraya_banner"],
        )


def test_aspect_bucket_selection_preserves_orientation() -> None:
    banner_buckets = [(1024, 576), (1152, 640), (1024, 768)]
    assert select_aspect_bucket(1920, 1080, banner_buckets) == (1024, 576)

    raw = Image.new("RGB", (1920, 1080), (200, 200, 200))
    prepped = preprocess_image_to_bucket(raw, (1024, 576))
    assert prepped.size == (1024, 576)


def test_prepare_training_plan_enforces_dataset_readiness(isolated_workspace: Path) -> None:
    rt = RuntimeExecutionConfig(mode="train", asset_type="banner", confirm_training=True)
    with pytest.raises(TrainingError, match="not ready for training"):
        prepare_training_plan(rt, project_root=isolated_workspace)
