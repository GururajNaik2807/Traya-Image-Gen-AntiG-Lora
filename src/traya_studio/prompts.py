"""Independent prompt engineering, validation, and metadata logging."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from traya_studio.config import VALID_ASSET_TYPES

BANNED_UNVERIFIED_CLAIM_PATTERNS = (
    re.compile(r"\b\d+\s*%\s*(?:more|less|reduction|regrowth|effective|faster)\b", re.IGNORECASE),
    re.compile(r"\bclinically\s+proven\s+to\s+cure\b", re.IGNORECASE),
    re.compile(r"\bguaranteed\s+(?:regrowth|cure)\b", re.IGNORECASE),
)

BANNED_BANNER_TEXT_PATTERNS = (
    re.compile(r"\bwith\s+(?:headline|title|text|logo|watermark)\b", re.IGNORECASE),
    re.compile(r"\bprinted\s+words\b", re.IGNORECASE),
)


class PromptValidationError(ValueError):
    """Raised when a prompt violates brand, safety, or template constraints."""


@dataclass
class BuiltPrompt:
    """Validated prompt bundle ready for image generation and metadata logging."""

    asset_type: str
    template_name: str
    trigger_word: str
    prompt: str
    negative_prompt: str
    fields: Dict[str, str]
    text_spec: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)

    def to_metadata(self) -> Dict[str, Any]:
        """Return structured dictionary for generation manifests and reports."""
        return asdict(self)


class PromptLibrary:
    """Loads and validates an independent prompt library JSON file."""

    def __init__(self, library_path: Path) -> None:
        if not library_path.exists():
            raise PromptValidationError(f"Prompt library not found: {library_path}")
        self.library_path = library_path
        with library_path.open("r", encoding="utf-8") as handle:
            self.data: Dict[str, Any] = json.load(handle)
        self._validate_library()

    def _validate_library(self) -> None:
        for key in ("asset_type", "trigger_word", "default_negative_prompt", "templates"):
            if key not in self.data:
                raise PromptValidationError(f"Prompt library missing required key '{key}': {self.library_path}")
        if self.data["asset_type"] not in VALID_ASSET_TYPES:
            raise PromptValidationError(f"Invalid asset_type in prompt library: {self.data['asset_type']}")
        if not self.data["templates"]:
            raise PromptValidationError(f"Prompt library has no templates: {self.library_path}")

    @property
    def asset_type(self) -> str:
        return str(self.data["asset_type"])

    @property
    def trigger_word(self) -> str:
        return str(self.data["trigger_word"])

    @property
    def default_negative_prompt(self) -> str:
        return str(self.data["default_negative_prompt"])

    def list_templates(self) -> List[str]:
        """Return available template names."""
        return sorted(self.data["templates"].keys())

    def build_prompt(
        self,
        template_name: Optional[str] = None,
        overrides: Optional[Dict[str, str]] = None,
        custom_prompt: Optional[str] = None,
        extra_negative_prompt: Optional[str] = None,
        text_spec: Optional[Dict[str, Any]] = None,
    ) -> BuiltPrompt:
        """Build and validate a prompt using the library rules and trigger word."""
        templates = self.data["templates"]
        selected_name = template_name or next(iter(templates.keys()))
        if selected_name not in templates:
            raise PromptValidationError(
                f"Template '{selected_name}' not found in {self.asset_type} library. "
                f"Available: {list(templates.keys())}"
            )

        tpl = templates[selected_name]
        merged_fields: Dict[str, str] = dict(tpl.get("defaults", {}))
        if overrides:
            for k, v in overrides.items():
                if v is not None and str(v).strip():
                    merged_fields[k] = str(v).strip()

        if custom_prompt and custom_prompt.strip():
            raw_prompt = custom_prompt.strip()
            if self.trigger_word.lower() not in raw_prompt.lower():
                raw_prompt = f"{self.trigger_word}, {raw_prompt}"
        else:
            raw_prompt = tpl["prompt_template"].format(
                trigger_word=self.trigger_word,
                **merged_fields,
            )

        other_trigger = (
            "cleartraya_infographic" if self.asset_type == "banner" else "cleartraya_banner"
        )
        if other_trigger in raw_prompt.lower():
            raise PromptValidationError(
                f"Cross-adapter trigger '{other_trigger}' is not allowed in {self.asset_type} prompts."
            )

        warnings: List[str] = []
        if self.asset_type == "banner":
            for pattern in BANNED_BANNER_TEXT_PATTERNS:
                if pattern.search(raw_prompt):
                    raise PromptValidationError(
                        "Banner prompt requests embedded text/logos/watermarks, which is strictly forbidden."
                    )
        else:
            for pattern in BANNED_UNVERIFIED_CLAIM_PATTERNS:
                if pattern.search(raw_prompt):
                    raise PromptValidationError(
                        "Infographic prompt contains unverified efficacy percentage or medical cure claim."
                    )

        neg_prompt = self.default_negative_prompt
        if extra_negative_prompt and extra_negative_prompt.strip():
            neg_prompt = f"{neg_prompt}, {extra_negative_prompt.strip()}"

        resolved_text_spec: Optional[Dict[str, Any]] = None
        if self.asset_type == "infographic":
            resolved_text_spec = text_spec if text_spec is not None else tpl.get("default_text_spec")
            if resolved_text_spec:
                self._validate_text_spec(resolved_text_spec)

        return BuiltPrompt(
            asset_type=self.asset_type,
            template_name=selected_name,
            trigger_word=self.trigger_word,
            prompt=raw_prompt,
            negative_prompt=neg_prompt,
            fields=merged_fields,
            text_spec=resolved_text_spec,
            warnings=warnings,
        )

    @staticmethod
    def _validate_text_spec(text_spec: Dict[str, Any]) -> None:
        """Ensure infographic text content does not contain unverified efficacy claims."""
        combined_parts: List[str] = [
            str(text_spec.get("heading", "")),
            str(text_spec.get("subheading", "")),
            str(text_spec.get("section_label", "")),
            str(text_spec.get("footer", "")),
        ]
        for callout in text_spec.get("callouts", []):
            combined_parts.append(str(callout.get("label", "")))
        joined = " ".join(combined_parts)
        for pattern in BANNED_UNVERIFIED_CLAIM_PATTERNS:
            if pattern.search(joined):
                raise PromptValidationError(
                    "Infographic text specification contains unverified efficacy statistics or medical claims."
                )
