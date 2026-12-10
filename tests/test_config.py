"""Tests for studio/training configuration validation and routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from traya_studio.config import (
    ConfigurationError,
    RuntimeExecutionConfig,
    load_studio_config,
    load_training_config,
)


def test_studio_config_routing_and_distinct_triggers(isolated_workspace: Path) -> None:
    cfg = load_studio_config(project_root=isolated_workspace)
    banner_spec = cfg.get_asset_spec("banner")
    info_spec = cfg.get_asset_spec("infographic")

    assert banner_spec.adapter_name == "traya_banner"
    assert banner_spec.trigger_word == "cleartraya_banner"
    assert (banner_spec.native_width, banner_spec.native_height) == (1024, 576)
    assert (banner_spec.final_width, banner_spec.final_height) == (1920, 1080)
    assert banner_spec.webp_quality == 82

    assert info_spec.adapter_name == "traya_infographic"
    assert info_spec.trigger_word == "cleartraya_infographic"
    assert (info_spec.native_width, info_spec.native_height) == (768, 1024)
    assert (info_spec.final_width, info_spec.final_height) == (1080, 1440)
    assert info_spec.webp_quality == 90
    assert banner_spec.trigger_word != info_spec.trigger_word


def test_training_config_isolation(isolated_workspace: Path) -> None:
    banner_train = load_training_config("banner", project_root=isolated_workspace)
    info_train = load_training_config("infographic", project_root=isolated_workspace)

    assert banner_train.dataset_dir == "datasets/banners"
    assert info_train.dataset_dir == "datasets/infographics"
    assert banner_train.trigger_word == "cleartraya_banner"
    assert info_train.trigger_word == "cleartraya_infographic"
    assert all(w > h for w, h in banner_train.aspect_buckets)
    assert all(h > w for w, h in info_train.aspect_buckets)


def test_runtime_config_requires_explicit_training_confirmation() -> None:
    rt = RuntimeExecutionConfig(mode="train", asset_type="banner", confirm_training=False)
    with pytest.raises(ConfigurationError, match="CONFIRM_TRAINING"):
        rt.validate()

    rt_ok = RuntimeExecutionConfig(mode="train", asset_type="banner", confirm_training=True)
    rt_ok.validate()


def test_runtime_config_rejects_invalid_values() -> None:
    with pytest.raises(ConfigurationError):
        RuntimeExecutionConfig(mode="invalid").validate()
    with pytest.raises(ConfigurationError):
        RuntimeExecutionConfig(asset_type="poster").validate()
    with pytest.raises(ConfigurationError):
        RuntimeExecutionConfig(quality_preset="ultra").validate()
    with pytest.raises(ConfigurationError):
        RuntimeExecutionConfig(model_source="local", local_model_path=None).validate()
