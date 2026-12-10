"""Dataset validation, duplicate detection, caption management, and aspect-ratio bucketing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


class DatasetValidationError(ValueError):
    """Raised when dataset validation fails fatally or caption editing violates rules."""


@dataclass
class ImageRecord:
    """Validated image + caption metadata entry."""

    stem: str
    image_path: str
    caption_path: str
    caption: str
    width: int
    height: int
    aspect_ratio: float
    assigned_bucket: Tuple[int, int]
    sha256: str
    dhash: str
    file_size_bytes: int


@dataclass
class DatasetReport:
    """Comprehensive validation report for a single dataset category."""

    dataset_dir: str
    trigger_word: str
    total_images_found: int
    valid_count: int
    corrupted_files: List[str] = field(default_factory=list)
    exact_duplicates: List[Dict[str, str]] = field(default_factory=list)
    near_duplicates: List[Dict[str, Any]] = field(default_factory=list)
    low_resolution_files: List[Dict[str, Any]] = field(default_factory=list)
    extreme_aspect_ratio_files: List[Dict[str, Any]] = field(default_factory=list)
    missing_captions: List[str] = field(default_factory=list)
    empty_captions: List[str] = field(default_factory=list)
    missing_trigger_captions: List[str] = field(default_factory=list)
    cross_contaminated_captions: List[Dict[str, str]] = field(default_factory=list)
    orphan_captions: List[str] = field(default_factory=list)
    bucket_distribution: Dict[str, int] = field(default_factory=dict)

    @property
    def is_ready_for_training(self) -> bool:
        """Return True when at least one valid pair exists and no blocking errors exist."""
        has_blocking_errors = any(
            [
                self.corrupted_files,
                self.missing_captions,
                self.empty_captions,
                self.cross_contaminated_captions,
                self.low_resolution_files,
                self.extreme_aspect_ratio_files,
            ]
        )
        return self.valid_count > 0 and not has_blocking_errors

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report to JSON-friendly dictionary."""
        data = asdict(self)
        data["is_ready_for_training"] = self.is_ready_for_training
        return data


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    grayscale = ImageOps.exif_transpose(image).convert("L")
    resized = grayscale.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(resized.getdata())
    bits: List[str] = []
    stride = hash_size + 1
    for row in range(hash_size):
        offset = row * stride
        for col in range(hash_size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance between two equal-length hex hashes."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def select_aspect_bucket(
    width: int,
    height: int,
    buckets: Sequence[Tuple[int, int]],
) -> Tuple[int, int]:
    """Select the aspect-ratio bucket closest to (width, height) without squaring."""
    if width <= 0 or height <= 0:
        raise DatasetValidationError(f"Invalid image dimensions: {width}x{height}")
    if not buckets:
        raise DatasetValidationError("At least one aspect-ratio bucket must be provided.")

    image_ar = width / height
    image_area = width * height

    def score(bucket: Tuple[int, int]) -> Tuple[float, int]:
        bw, bh = bucket
        bucket_ar = bw / bh
        ar_diff = abs(image_ar - bucket_ar)
        area_diff = abs(image_area - (bw * bh))
        return (round(ar_diff, 6), area_diff)

    return min(buckets, key=score)


def preprocess_image_to_bucket(
    image: Image.Image,
    target_bucket: Tuple[int, int],
    center_crop: bool = True,
) -> Image.Image:
    """Resize preserving aspect ratio and minimally crop to exact bucket dimensions."""
    target_w, target_h = target_bucket
    if target_w <= 0 or target_h <= 0:
        raise DatasetValidationError(f"Invalid target bucket: {target_bucket}")

    oriented = ImageOps.exif_transpose(image).convert("RGB")
    src_w, src_h = oriented.size
    scale = max(target_w / src_w, target_h / src_h)
    scaled_w = max(target_w, round(src_w * scale))
    scaled_h = max(target_h, round(src_h * scale))

    resized = oriented.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    if scaled_w == target_w and scaled_h == target_h:
        return resized

    if center_crop:
        left = (scaled_w - target_w) // 2
        top = (scaled_h - target_h) // 2
    else:
        left = 0
        top = 0
    return resized.crop((left, top, left + target_w, top + target_h))


def read_caption(caption_path: Path) -> str:
    """Read UTF-8 caption text stripped of leading/trailing whitespace."""
    if not caption_path.exists():
        raise DatasetValidationError(f"Caption file not found: {caption_path}")
    return caption_path.read_text(encoding="utf-8").strip()


def update_caption(
    dataset_dir: Path,
    image_stem: str,
    new_caption: str,
    trigger_word: str,
    ensure_trigger: bool = True,
    forbidden_triggers: Sequence[str] = (),
) -> Path:
    """Manually update or create a caption file with validation."""
    cleaned = new_caption.strip()
    if not cleaned:
        raise DatasetValidationError("Caption cannot be empty.")

    lowered = cleaned.lower()
    for bad_trigger in forbidden_triggers:
        if bad_trigger.lower() in lowered:
            raise DatasetValidationError(
                f"Caption for '{image_stem}' contains forbidden other-dataset trigger '{bad_trigger}'."
            )

    if ensure_trigger and trigger_word.lower() not in lowered:
        cleaned = f"{trigger_word}, {cleaned}"

    captions_dir = dataset_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)
    caption_path = captions_dir / f"{image_stem}.txt"
    caption_path.write_text(cleaned + "\n", encoding="utf-8")
    return caption_path


def create_starter_captions(
    dataset_dir: Path,
    trigger_word: str,
    default_description: str,
    overwrite: bool = False,
) -> List[Path]:
    """Create starter caption files for images that lack one, preserving existing captions."""
    images_dir = dataset_dir / "images"
    captions_dir = dataset_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    created: List[Path] = []
    if not images_dir.exists():
        return created

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        cap_path = captions_dir / f"{img_path.stem}.txt"
        if cap_path.exists() and not overwrite:
            continue
        cap_path.write_text(f"{trigger_word}, {default_description.strip()}\n", encoding="utf-8")
        created.append(cap_path)
    return created


def validate_dataset(
    dataset_dir: Path,
    trigger_word: str,
    preprocessing_cfg: Dict[str, Any],
    near_duplicate_threshold: int = 4,
    write_artifacts: bool = True,
) -> Tuple[List[ImageRecord], DatasetReport]:
    """Validate images, duplicates, resolution, aspect ratios, and captions for one dataset."""
    images_dir = dataset_dir / "images"
    captions_dir = dataset_dir / "captions"
    if not images_dir.exists() or not captions_dir.exists():
        raise DatasetValidationError(
            f"Dataset directory '{dataset_dir}' must contain 'images/' and 'captions/' subdirectories."
        )

    supported_exts = tuple(
        ext.lower() for ext in preprocessing_cfg.get("supported_extensions", SUPPORTED_IMAGE_EXTENSIONS)
    )
    min_width = int(preprocessing_cfg.get("min_width", 512))
    min_height = int(preprocessing_cfg.get("min_height", 512))
    min_ar = float(preprocessing_cfg.get("min_aspect_ratio", 0.35))
    max_ar = float(preprocessing_cfg.get("max_aspect_ratio", 3.0))
    buckets = [(int(w), int(h)) for w, h in preprocessing_cfg.get("aspect_buckets", [(1024, 576)])]
    forbidden_triggers = [t.lower() for t in preprocessing_cfg.get("forbidden_other_triggers", [])]

    image_files = [
        p for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in supported_exts
    ]
    image_stems = {p.stem for p in image_files}

    report = DatasetReport(
        dataset_dir=str(dataset_dir),
        trigger_word=trigger_word,
        total_images_found=len(image_files),
        valid_count=0,
    )

    for cap_file in sorted(captions_dir.iterdir()):
        if cap_file.is_file() and cap_file.suffix.lower() == ".txt" and cap_file.stem not in image_stems:
            report.orphan_captions.append(cap_file.name)

    seen_sha256: Dict[str, str] = {}
    seen_dhash: List[Tuple[str, str]] = []
    valid_records: List[ImageRecord] = []

    for img_path in image_files:
        try:
            with Image.open(img_path) as probe:
                probe.verify()
            with Image.open(img_path) as loaded:
                loaded.load()
                oriented = ImageOps.exif_transpose(loaded)
                width, height = oriented.size
                dhash = compute_dhash(oriented)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            report.corrupted_files.append(img_path.name)
            continue

        sha256 = compute_sha256(img_path)
        if sha256 in seen_sha256:
            report.exact_duplicates.append({"file": img_path.name, "duplicate_of": seen_sha256[sha256]})
        else:
            seen_sha256[sha256] = img_path.name
            for prev_name, prev_hash in seen_dhash:
                dist = hamming_distance_hex(dhash, prev_hash)
                if dist <= near_duplicate_threshold:
                    report.near_duplicates.append(
                        {"file": img_path.name, "similar_to": prev_name, "hamming_distance": dist}
                    )
                    break
            seen_dhash.append((img_path.name, dhash))

        has_issue = False
        if width < min_width or height < min_height:
            report.low_resolution_files.append(
                {
                    "file": img_path.name,
                    "width": width,
                    "height": height,
                    "min_required": f"{min_width}x{min_height}",
                }
            )
            has_issue = True

        aspect_ratio = round(width / height, 4)
        if aspect_ratio < min_ar or aspect_ratio > max_ar:
            report.extreme_aspect_ratio_files.append(
                {
                    "file": img_path.name,
                    "aspect_ratio": aspect_ratio,
                    "allowed_range": [min_ar, max_ar],
                }
            )
            has_issue = True

        cap_path = captions_dir / f"{img_path.stem}.txt"
        if not cap_path.exists():
            report.missing_captions.append(img_path.name)
            has_issue = True
            caption_text = ""
        else:
            caption_text = read_caption(cap_path)
            if not caption_text:
                report.empty_captions.append(cap_path.name)
                has_issue = True
            else:
                cap_lower = caption_text.lower()
                if trigger_word.lower() not in cap_lower:
                    report.missing_trigger_captions.append(cap_path.name)
                for bad_trigger in forbidden_triggers:
                    if bad_trigger in cap_lower:
                        report.cross_contaminated_captions.append(
                            {"file": cap_path.name, "forbidden_trigger": bad_trigger}
                        )
                        has_issue = True

        if has_issue:
            continue

        bucket = select_aspect_bucket(width, height, buckets)
        bucket_key = f"{bucket[0]}x{bucket[1]}"
        report.bucket_distribution[bucket_key] = report.bucket_distribution.get(bucket_key, 0) + 1

        valid_records.append(
            ImageRecord(
                stem=img_path.stem,
                image_path=str(img_path),
                caption_path=str(cap_path),
                caption=caption_text,
                width=width,
                height=height,
                aspect_ratio=aspect_ratio,
                assigned_bucket=bucket,
                sha256=sha256,
                dhash=dhash,
                file_size_bytes=img_path.stat().st_size,
            )
        )

    report.valid_count = len(valid_records)

    if write_artifacts:
        manifest_path = dataset_dir / "dataset_manifest.json"
        report_path = dataset_dir / "dataset_report.json"
        manifest_payload = {
            "dataset_dir": str(dataset_dir),
            "trigger_word": trigger_word,
            "count": len(valid_records),
            "records": [asdict(rec) for rec in valid_records],
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return valid_records, report
