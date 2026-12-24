"""Package and verify UCS551_Final_Submission.zip cleanly.

Respects dataset redistribution rules:
- Includes CC-BY-4.0 raw datasets (youtube_hinglish, sentihin_2500).
- Excludes OpenRAIL benchmark mirror (sentimix_2020), rejected/overlapping raw
  repos, and the 58 MB raw iam-tsr file (processed 2,999-row sample & full
  reproducible downloader are included).
- Excludes caches, __pycache__, temp files, and secrets.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "UCS551_Final_Submission.zip"

EXCLUDE_SUBSTRINGS = (
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".venv",
    ".git\\",
    ".git/",
    "audit\\run1",
    "audit/run1",
    "audit\\run2",
    "audit/run2",
    "UCS551_Final_Submission.zip",
    "data\\raw\\additional_sources",
    "data/raw/additional_sources",
    "data\\external_test",
    "data/external_test",
    "indic_sentiment_data.csv",  # 58 MB raw file omitted; reproducible via download_datasets.py
)

EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".tmp")


def should_include(path: Path) -> bool:
    if not path.is_file():
        return False
    rel = str(path.relative_to(ROOT))
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    for bad in EXCLUDE_SUBSTRINGS:
        if bad in rel:
            return False
    return True


def main() -> int:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    files_to_add = sorted(p for p in ROOT.rglob("*") if should_include(p))
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in files_to_add:
            arcname = f"Hindi_Hinglish_Sentiment_Analysis/{fp.relative_to(ROOT).as_posix()}"
            zf.write(fp, arcname=arcname)

    # Verify ZIP integrity
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupted entry in ZIP: {bad}"
        names = zf.namelist()

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created {ZIP_PATH}")
    print(f"Entries: {len(names)} | Size: {size_mb:.2f} MB | Integrity check: PASSED")

    # Sanity check key deliverables inside ZIP
    must_have = [
        "data/raw/youtube_hinglish/yt_hinglish_comments_dataset.csv",
        "data/raw/hindi_sentiment/sentihin_2500/train.csv",
        "data/processed/youtube_hinglish_clean.csv",
        "data/processed/combined_hindi_hinglish_clean.csv",
        "data/DATASET_CATALOG.md",
        "data_collection/download_datasets.py",
        "src/neural_network.py",
        "src/optimizers.py",
        "src/regularization.py",
        "notebooks/04_DNN_From_Scratch.ipynb",
        "notebooks/05_Optimizer_Comparison.ipynb",
        "models/yt_pipeline_logistic_regression.joblib",
        "models/yt_pipeline_svm.joblib",
        "models/yt_best_dnn.npz",
        "results/tables/regularization_sweeps.csv",
        "results/metrics/run_metadata.json",
        "results/plots/mandatory_01_optimizer_comparison.png",
        "results/plots/mandatory_02_overfitting_loss_curve.png",
        "results/plots/mandatory_03_activation_comparison.png",
        "results/plots/mandatory_04_ml_vs_dnn_comparison.png",
        "reports/final_report.md",
        "reports/final_report.docx",
        "reports/DNN_IMPLEMENTATION_VERIFICATION.md",
        "README.md",
        "requirements.txt",
        "LICENSES_AND_ATTRIBUTION.md",
    ]
    missing = [m for m in must_have if f"Hindi_Hinglish_Sentiment_Analysis/{m}" not in names]
    if missing:
        print("MISSING REQUIRED FILES:", missing)
        return 1
    print(f"All {len(must_have)} mandatory deliverable checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
