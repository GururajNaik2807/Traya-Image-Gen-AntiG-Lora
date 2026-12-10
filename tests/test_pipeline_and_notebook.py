"""Tests for memory cleanup, missing adapter handling, mock generation pipeline, and notebook validity."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat
import pytest

from tests.conftest import PROJECT_ROOT
from traya_studio.config import RuntimeExecutionConfig, load_studio_config
from traya_studio.environment import initialize_studio
from traya_studio.generator import GenerationPipeline
from traya_studio.memory import cleanup_memory, get_memory_snapshot
from traya_studio.sdxl_pipeline import MissingAdapterError, MockSDXLEngine


def test_memory_cleanup_and_snapshot(isolated_workspace: Path) -> None:
    res = cleanup_memory()
    assert "gc_collected" in res
    snap = get_memory_snapshot(isolated_workspace)
    assert snap.disk_total_gb > 0
    assert snap.disk_free_gb > 0


def test_missing_adapter_raises_clear_instructions_without_training(isolated_workspace: Path) -> None:
    cfg = load_studio_config(project_root=isolated_workspace)
    backend = MockSDXLEngine(config=cfg, require_adapter_file=True)

    with pytest.raises(MissingAdapterError, match="MODE = 'train'"):
        backend.switch_adapter("banner")


def test_startup_initialization_does_not_train_or_generate(isolated_workspace: Path) -> None:
    rt = RuntimeExecutionConfig(mode="generate", asset_type="banner")
    _, report = initialize_studio(project_root=isolated_workspace, runtime_cfg=rt)
    assert report.total_init_sec >= 0.0
    assert report.adapters["banner"].available is False
    assert report.adapters["infographic"].available is False
    assert not list((isolated_workspace / "outputs" / "banners").glob("*.webp"))


def test_mock_generation_pipeline_end_to_end(isolated_workspace: Path) -> None:
    cfg = load_studio_config(project_root=isolated_workspace)
    # Create dummy non-empty adapter artifacts to verify adapter-presence path
    cfg.get_adapter_spec("banner").weights_path(isolated_workspace).write_bytes(b"mock-lora-banner")
    cfg.get_adapter_spec("infographic").weights_path(isolated_workspace).write_bytes(b"mock-lora-info")

    backend = MockSDXLEngine(config=cfg, require_adapter_file=True)
    pipeline = GenerationPipeline(config=cfg, backend=backend)

    banner_records = pipeline.run(
        RuntimeExecutionConfig(mode="generate", asset_type="banner", quality_preset="high", number_of_images=1, seed=42)
    )
    info_records = pipeline.run(
        RuntimeExecutionConfig(mode="generate", asset_type="infographic", quality_preset="high", number_of_images=1, seed=42)
    )

    assert len(banner_records) == 1
    assert len(info_records) == 1
    assert banner_records[0].final_size == (1920, 1080)
    assert info_records[0].final_size == (1080, 1440)
    assert Path(banner_records[0].output_webp_path).exists()
    assert Path(info_records[0].output_webp_path).exists()
    assert Path(banner_records[0].preview_jpg_path).exists()
    assert Path(info_records[0].preview_jpg_path).exists()
    assert backend.switch_history == ["traya_banner", "traya_infographic"]

    manifest_file = isolated_workspace / "outputs" / "manifests" / "generation_manifest.json"
    report_file = isolated_workspace / "outputs" / "reports" / "generation_report.json"
    assert manifest_file.exists()
    assert report_file.exists()
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest_data["count"] == 2


def test_unified_kaggle_notebook_structure_and_python_syntax() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "traya_ai_creative_studio.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) >= 10

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert len(code_cells) >= 6
    assert len(md_cells) >= 6

    combined_source = "\n".join(c.source for c in code_cells)
    for required_var in ("MODE =", "ASSET_TYPE =", "QUALITY_PRESET =", "NUMBER_OF_IMAGES =", "SEED =", "CONFIRM_TRAINING ="):
        assert required_var in combined_source

    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"notebook_cell_{idx}")
