"""Package and verify dist/UCS551_Final_Submission.zip cleanly.

Respects dataset redistribution rules:
- Includes CC-BY-4.0 raw datasets (youtube_hinglish, sentihin_2500).
- Excludes OpenRAIL benchmark mirror (sentimix_2020), raw Zenodo/Process-Venue/
  rejected/overlapping raw folders under data/raw/additional_sources/, and the
  58 MB raw iam-tsr file (all reproducible via download_datasets.py).
- Excludes caches, __pycache__, .venv, .git, dist/, temp files, and secrets.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist"
ZIP_PATH = DIST_DIR / "UCS551_Final_Submission.zip"

EXCLUDE_SUBSTRINGS = (
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".venv",
    ".git\\",
    ".git/",
    "dist\\",
    "dist/",
    "audit\\run1",
    "audit/run1",
    "audit\\run2",
    "audit/run2",
    "audit\\",
    "audit/",
    "FINAL_ACCEPTANCE_REPORT.md",
    ".env",
    "data\\own_collection\\private",
    "data/own_collection/private",
    "data\\annotation_progress",
    "data/annotation_progress",
    "models\\retrained_with_part_a",
    "models/retrained_with_part_a",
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
    if path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example":
        return False
    for bad in EXCLUDE_SUBSTRINGS:
        if bad == ".env":
            continue
        if bad in rel:
            return False
    return True


def main() -> int:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    files_to_add = sorted(p for p in ROOT.rglob("*") if should_include(p))
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in files_to_add:
            arcname = f"Hindi_Hinglish_Sentiment_Analysis/{fp.relative_to(ROOT).as_posix()}"
            zf.write(fp, arcname=arcname)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupted entry in ZIP: {bad}"
        names = zf.namelist()

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created {ZIP_PATH}")
    print(f"Entries: {len(names)} | Size: {size_mb:.2f} MB | Integrity check: PASSED")

    must_have = [
        "data/raw/youtube_hinglish/yt_hinglish_comments_dataset.csv",
        "data/raw/hindi_sentiment/sentihin_2500/train.csv",
        "data/processed/youtube_hinglish_clean.csv",
        "data/processed/combined_hindi_hinglish_clean.csv",
        "data/processed/unified_hindi_hinglish_dataset.csv",
        "data/data_sources.csv",
        "data/DATASET_CATALOG.md",
        "data/annotation_guidelines.md",
        "data/annotation_template.csv",
        "data_collection/download_datasets.py",
        "data_collection/collect_youtube_comments.py",
        "data_collection/refresh_or_delete_api_data.py",
        "data/own_collection/collection_methodology.md",
        "data/own_collection/annotation_guidelines.md",
        "data/own_collection/annotation_status.md",
        "data/own_collection/data_retention.md",
        "data/own_collection/dataset_manifest.csv",
        "data/own_collection/consented_survey_guide.md",
        "data/own_collection/survey_responses_template.csv",
        ".env.example",
        "pages/1_Annotation_Tool.py",
        "src/annotation.py",
        "src/own_annotation_qc.py",
        "src/own_evaluation.py",
        "src/eda_pipeline.py",
        "src/task3_features.py",
        "src/neural_network.py",
        "src/optimizers.py",
        "src/regularization.py",
        "models/yt_pipeline_logistic_regression.joblib",
        "models/yt_pipeline_svm.joblib",
        "models/yt_best_dnn.npz",
        "notebooks/01_EDA.ipynb",
        "notebooks/02_Preprocessing_Features.ipynb",
        "notebooks/03_Traditional_ML.ipynb",
        "notebooks/04_DNN_From_Scratch.ipynb",
        "notebooks/05_Optimizer_Comparison.ipynb",
        "notebooks/06_Hyperparameter_Tuning.ipynb",
        "notebooks/07_Final_Evaluation.ipynb",
        "results/eda/eda_01_class_distribution.png",
        "results/tables/task3_feature_comparison.csv",
        "results/tables/regularization_sweeps.csv",
        "results/tables/dnn_hyperparameter_search.csv",
        "results/error_analysis/misclassified_samples.csv",
        "results/plots/mandatory_01_optimizer_comparison.png",
        "results/plots/mandatory_02_overfitting_loss_curve.png",
        "results/plots/mandatory_03_activation_comparison.png",
        "results/plots/mandatory_04_ml_vs_dnn_comparison.png",
        "results/plots/optimizer_metrics_summary.png",
        "results/plots/hyperparameter_search_results.png",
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
