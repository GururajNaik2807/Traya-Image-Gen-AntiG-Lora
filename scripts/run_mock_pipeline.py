"""Local CPU-only mock pipeline runner (verifies prompts, upscaling, composition, WebP export)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traya_studio.config import RuntimeExecutionConfig, load_studio_config  # noqa: E402
from traya_studio.generator import GenerationPipeline  # noqa: E402
from traya_studio.sdxl_pipeline import MockSDXLEngine  # noqa: E402


def main() -> int:
    config = load_studio_config(project_root=PROJECT_ROOT)
    backend = MockSDXLEngine(config=config, require_adapter_file=False)
    pipeline = GenerationPipeline(config=config, backend=backend)

    all_records = []
    for asset_type in ("banner", "infographic"):
        rt = RuntimeExecutionConfig(
            mode="generate",
            asset_type=asset_type,
            quality_preset="high",
            number_of_images=1,
            seed=42,
        )
        records = pipeline.run(rt)
        all_records.extend(r.to_dict() for r in records)

    print(json.dumps({"mock_generations": all_records}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
