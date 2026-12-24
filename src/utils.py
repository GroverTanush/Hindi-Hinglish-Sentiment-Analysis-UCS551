"""Shared constants, seeding, paths, and serialization utilities."""

from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_TEST_DIR = DATA_DIR / "external_test"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"
METRICS_DIR = RESULTS_DIR / "metrics"
ERROR_ANALYSIS_DIR = RESULTS_DIR / "error_analysis"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_SEED = 42

LABEL_TO_ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID_TO_LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}
CLASS_NAMES = ["Negative", "Neutral", "Positive"]


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for d in (
        RAW_DATA_DIR / "youtube_hinglish",
        RAW_DATA_DIR / "hindi_sentiment",
        RAW_DATA_DIR / "additional_sources",
        PROCESSED_DATA_DIR,
        EXTERNAL_TEST_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        TABLES_DIR,
        METRICS_DIR,
        ERROR_ANALYSIS_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix Python and NumPy random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def save_json(data: Any, path: str | Path) -> Path:
    """Save a JSON-serializable object cleanly with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return target


def load_json(path: str | Path) -> Any:
    """Load JSON file with UTF-8 encoding."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Measure elapsed wall-clock seconds."""
    info = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed"] = time.perf_counter() - start
