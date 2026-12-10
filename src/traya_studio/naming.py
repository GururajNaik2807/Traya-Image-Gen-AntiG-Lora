"""Automatic descriptive WebP filename generation with duplicate protection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Optional

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "clean", "for", "from",
    "in", "into", "is", "it", "minimal", "minimalist", "no", "of", "on", "or",
    "photo", "photography", "placed", "set", "style", "the", "to", "with",
    "without", "strictly", "ultra", "cleartraya_banner", "cleartraya_infographic",
    "cleartraya", "banner", "infographic", "text", "labels",
}

DATE_OR_ID_TOKEN = re.compile(r"^(?:\d{4,}|\d{2}[-_]\d{2}|[0-9a-f]{8,})$", re.IGNORECASE)
VALID_FILENAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+){2,5}\.webp$")


class FilenameError(ValueError):
    """Raised when filename generation or collision resolution fails."""


def _tokenize_meaningful_words(text: str, extra_ignore: Iterable[str] = ()) -> List[str]:
    ignored = set(STOPWORDS) | {w.lower() for w in extra_ignore}
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    meaningful: List[str] = []
    for tok in raw_tokens:
        if tok in ignored or DATE_OR_ID_TOKEN.match(tok):
            continue
        clean_tok = tok.replace("_", "")
        if len(clean_tok) < 2 or clean_tok.isdigit():
            continue
        if clean_tok not in meaningful:
            meaningful.append(clean_tok)
    return meaningful


def build_descriptive_slug(
    description: str,
    asset_type: str = "banner",
    min_words: int = 3,
    max_words: int = 5,
) -> str:
    """Build a 3-to-5 word lowercase hyphenated slug without dates or random IDs."""
    if min_words < 3 or max_words > 5 or min_words > max_words:
        raise FilenameError("Word bounds must satisfy 3 <= min_words <= max_words <= 5.")

    words = _tokenize_meaningful_words(description)[:max_words]
    fallback_pool = (
        ["traya", "haircare", "campaign", "visual"]
        if asset_type == "banner"
        else ["traya", "scalp", "science", "guide"]
    )
    for fallback_word in fallback_pool:
        if len(words) >= min_words:
            break
        if fallback_word not in words:
            words.append(fallback_word)

    return "-".join(words[:max_words])


def resolve_unique_webp_path(
    description: str,
    output_dir: Path,
    asset_type: str = "banner",
    preferred_slug: Optional[str] = None,
    allow_overwrite: bool = False,
) -> Path:
    """Generate a duplicate-safe `.webp` path inside `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if preferred_slug:
        slug = build_descriptive_slug(preferred_slug, asset_type=asset_type, min_words=3, max_words=5)
    else:
        slug = build_descriptive_slug(description, asset_type=asset_type, min_words=3, max_words=5)

    candidate = output_dir / f"{slug}.webp"
    if allow_overwrite or not candidate.exists():
        return candidate

    # Trim to 4 words before appending numeric version suffix so total hyphen parts stay <= 5
    base_parts = slug.split("-")[:4]
    base_slug = "-".join(base_parts)
    counter = 2
    while True:
        numbered = output_dir / f"{base_slug}-{counter}.webp"
        if not numbered.exists():
            return numbered
        counter += 1


def is_valid_output_filename(filename: str) -> bool:
    """Validate that a filename follows lowercase 3-5 word hyphenated .webp rules."""
    if " " in filename or not filename.endswith(".webp"):
        return False
    return bool(VALID_FILENAME_PATTERN.match(filename))
