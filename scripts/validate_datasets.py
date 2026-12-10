"""Local CPU CLI tool to validate banner and infographic datasets before Kaggle upload."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traya_studio.config import load_training_config  # noqa: E402
from traya_studio.dataset import validate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Traya AI Creative Studio datasets.")
    parser.add_argument(
        "--asset-type",
        choices=["banner", "infographic", "all"],
        default="all",
        help="Which dataset to validate.",
    )
    args = parser.parse_args()

    targets = ["banner", "infographic"] if args.asset_type == "all" else [args.asset_type]
    exit_code = 0

    for asset in targets:
        cfg = load_training_config(asset, project_root=PROJECT_ROOT)
        dataset_dir = cfg.resolve_path(cfg.dataset_dir)
        records, report = validate_dataset(
            dataset_dir=dataset_dir,
            trigger_word=cfg.trigger_word,
            preprocessing_cfg=cfg.dataset_preprocessing,
            write_artifacts=True,
        )
        print(f"\n=== Dataset Report: {asset.upper()} ({cfg.trigger_word}) ===")
        print(json.dumps(report.to_dict(), indent=2))
        if not report.is_ready_for_training:
            print(f"[INFO] {asset} dataset is not ready for training yet ({len(records)} valid items).")
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
