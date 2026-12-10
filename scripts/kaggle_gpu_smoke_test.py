"""Optional Kaggle-only GPU integration test.

Executes the 7-step GPU verification sequence:
1. Load base SDXL model
2. Load one LoRA adapter
3. Generate one test image
4. Upscale to target dimensions
5. Export WebP
6. Validate output integrity
7. Record generation time and VRAM
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traya_studio.config import RuntimeExecutionConfig, load_studio_config  # noqa: E402
from traya_studio.environment import run_gpu_compatibility_test  # noqa: E402
from traya_studio.generator import GenerationPipeline  # noqa: E402
from traya_studio.sdxl_pipeline import SDXLStudioEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle GPU smoke test for Traya AI Creative Studio.")
    parser.add_argument("--asset-type", choices=["banner", "infographic"], default="banner")
    parser.add_argument("--model-source", choices=["huggingface", "local"], default="huggingface")
    parser.add_argument("--local-model-path", default=None)
    args = parser.parse_args()

    compat = run_gpu_compatibility_test()
    if not compat.cuda_available:
        print("CUDA GPU is required for kaggle_gpu_smoke_test.py. Exiting cleanly.")
        print(json.dumps(compat.__dict__, indent=2))
        return 1

    config = load_studio_config(project_root=PROJECT_ROOT)
    engine = SDXLStudioEngine(
        config=config,
        model_source=args.model_source,
        local_model_path=args.local_model_path,
    )
    load_sec = engine.load_base_model()
    pipeline = GenerationPipeline(config=config, backend=engine)

    rt = RuntimeExecutionConfig(
        mode="generate",
        asset_type=args.asset_type,
        quality_preset="balanced",
        number_of_images=1,
        seed=42,
        model_source=args.model_source,
        local_model_path=args.local_model_path,
    )
    records = pipeline.run(rt)
    summary = {
        "base_model_load_sec": load_sec,
        "gpu_compatibility": compat.__dict__,
        "generated": [r.to_dict() for r in records],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
