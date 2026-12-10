"""Structured logging and timing utilities for Traya AI Creative Studio."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator


def get_logger(name: str = "traya_studio", level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


@dataclass
class StageTimer:
    """Tracks durations of named execution stages in seconds."""

    timings: Dict[str, float] = field(default_factory=dict)

    @contextmanager
    def track(self, stage_name: str) -> Iterator[None]:
        """Measure elapsed wall-clock time for a named stage."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.timings[stage_name] = round(elapsed, 4)

    def total(self) -> float:
        """Return total recorded duration across all stages."""
        return round(sum(self.timings.values()), 4)
