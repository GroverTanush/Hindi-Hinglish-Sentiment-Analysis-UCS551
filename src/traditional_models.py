"""Traditional Machine Learning models and leakage-safe CV tuning (Scikit-learn).

Implements all 4 mandatory algorithms from the UCS551 assignment:
1. K-Nearest Neighbors (KNN)
2. Decision Tree
3. Random Forest
4. Naive Bayes (MultinomialNB / ComplementNB / GaussianNB)

Plus 2 additional strong linear baselines:
5. Logistic Regression
6. Support Vector Machine (LinearSVC, calibrated on train folds for ranking/probs)

LEAKAGE SAFETY:
- ``train_and_tune_text_pipelines()`` places TF-IDF vectorization inside a
  Scikit-learn ``Pipeline`` so vocabulary and IDF weights are fitted separately
  inside every GridSearchCV training fold.
- Best model selection uses mean CV Macro F1 on training data ONLY.

NOTE: Scikit-learn is used ONLY for these traditional ML baselines.
The Deep Neural Network is implemented 100% from scratch in src/neural_network.py.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse import issparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .feature_extraction import TOKEN_PATTERN_MULTILINGUAL


def _is_nonnegative(X) -> bool:
    if issparse(X):
        return bool(X.min() >= 0) if X.nnz > 0 else True
    return bool(np.min(X) >= 0)


def build_tfidf_word_char_union(max_features: int = 12000, min_df: int = 2) -> FeatureUnion:
    """Build an unfitted Word+Char TF-IDF FeatureUnion using multilingual Devanagari regex."""
    half = max(1, max_features // 2)
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=half,
                min_df=min_df,
                sublinear_tf=True,
                token_pattern=TOKEN_PATTERN_MULTILINGUAL,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=half,
                min_df=min_df,
                sublinear_tf=True,
            ),
        ),
    ])


def get_text_pipeline_specs(
    max_features: int = 12000,
    min_df: int = 2,
    seed: int = 42,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Return dict of model_name -> (unfitted Pipeline, param_grid) for raw text."""
    specs: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {
        "KNN": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", KNeighborsClassifier())]),
            {
                "model__n_neighbors": [3, 5, 7, 11, 15],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["cosine", "euclidean"],
            },
        ),
        "Decision Tree": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", DecisionTreeClassifier(random_state=seed))]),
            {
                "model__max_depth": [10, 20, 40, None],
                "model__min_samples_split": [2, 5, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", RandomForestClassifier(random_state=seed, n_jobs=-1))]),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [20, 40, None],
                "model__min_samples_split": [2, 5],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Naive Bayes": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", MultinomialNB())]),
            {"model__alpha": [0.1, 0.3, 0.5, 1.0, 2.0]},
        ),
        "Complement NB": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", ComplementNB())]),
            {"model__alpha": [0.1, 0.5, 1.0, 2.0]},
        ),
        "Logistic Regression": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", LogisticRegression(max_iter=1500, random_state=seed))]),
            {
                "model__C": [0.1, 0.5, 1.0, 2.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            Pipeline([("tfidf", build_tfidf_word_char_union(max_features, min_df)), ("model", LinearSVC(random_state=seed, max_iter=3000))]),
            {
                "model__C": [0.05, 0.1, 0.5, 1.0, 2.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
    }
    return specs


def train_and_tune_text_pipelines(
    texts_train: list[str],
    y_train: np.ndarray,
    max_features: int = 12000,
    min_df: int = 2,
    cv_folds: int = 5,
    scoring: str = "f1_macro",
    seed: int = 42,
    verbose: bool = True,
    models_subset: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Leakage-safe GridSearchCV where TF-IDF fits inside each CV training fold.

    Returns complete fitted ``Pipeline`` objects accepting raw cleaned text.
    """
    specs = get_text_pipeline_specs(max_features=max_features, min_df=min_df, seed=seed)
    if models_subset is not None:
        specs = {k: v for k, v in specs.items() if k in models_subset}

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results: dict[str, dict[str, Any]] = {}

    for name, (pipe, grid) in specs.items():
        if verbose:
            print(f"  Tuning Pipeline[{name}] with {cv_folds}-fold leakage-safe CV...")
        t0 = time.perf_counter()
        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            cv=cv,
            scoring=scoring,
            n_jobs=1,  # deterministic, avoids Python 3.14 joblib resource-tracker spam
            refit=True,
        )
        search.fit(texts_train, y_train)
        best_pipe = search.best_estimator_

        # Wrap LinearSVC inside a full raw-text Pipeline with 3-fold calibration
        if name == "SVM":
            cal_pipe = Pipeline([
                ("tfidf", build_tfidf_word_char_union(max_features, min_df)),
                (
                    "model",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=search.best_params_["model__C"],
                            class_weight=search.best_params_["model__class_weight"],
                            random_state=seed,
                            max_iter=3000,
                        ),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ])
            cal_pipe.fit(texts_train, y_train)
            best_pipe = cal_pipe

        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"    Best {name}: CV {scoring}={search.best_score_:.4f} | "
                f"params={search.best_params_} | time={elapsed:.2f}s"
            )
        results[name] = {
            "estimator": best_pipe,
            "best_params": search.best_params_,
            "best_cv_score": float(search.best_score_),
            "training_time_sec": float(elapsed),
        }

    return results


def get_traditional_model_specs(
    X_train,
    seed: int = 42,
) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return dict of model_name -> (estimator, param_grid) suited to precomputed matrices."""
    nonneg = _is_nonnegative(X_train)

    if nonneg:
        nb_est = MultinomialNB()
        nb_grid = {"alpha": [0.1, 0.3, 0.5, 1.0, 2.0]}
        nb_alt = ("Complement NB", ComplementNB(), {"alpha": [0.1, 0.5, 1.0, 2.0]})
    else:
        nb_est = GaussianNB()
        nb_grid = {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]}
        nb_alt = None

    specs: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "KNN": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7, 11, 15],
                "weights": ["uniform", "distance"],
                "metric": ["cosine", "euclidean"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed),
            {
                "max_depth": [10, 20, 40, None],
                "min_samples_split": [2, 5, 10],
                "class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_depth": [20, 40, None],
                "min_samples_split": [2, 5],
                "class_weight": [None, "balanced"],
            },
        ),
        "Naive Bayes": (nb_est, nb_grid),
        "Logistic Regression": (
            LogisticRegression(max_iter=1500, random_state=seed),
            {
                "C": [0.1, 0.5, 1.0, 2.0, 5.0],
                "class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            LinearSVC(random_state=seed, max_iter=3000),
            {
                "C": [0.05, 0.1, 0.5, 1.0, 2.0],
                "class_weight": [None, "balanced"],
            },
        ),
    }

    if nb_alt is not None:
        specs[nb_alt[0]] = (nb_alt[1], nb_alt[2])
    return specs


def train_and_tune_traditional_models(
    X_train,
    y_train: np.ndarray,
    cv_folds: int = 5,
    scoring: str = "f1_macro",
    seed: int = 42,
    verbose: bool = True,
    models_subset: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run GridSearchCV on precomputed feature matrices (used for smoke/dense tests)."""
    specs = get_traditional_model_specs(X_train, seed=seed)
    if models_subset is not None:
        specs = {k: v for k, v in specs.items() if k in models_subset}

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results: dict[str, dict[str, Any]] = {}

    for name, (estimator, grid) in specs.items():
        if verbose:
            print(f"  Tuning {name} with {cv_folds}-fold CV...")
        t0 = time.perf_counter()
        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        if name == "SVM":
            cal_svc = CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=search.best_params_["C"],
                    class_weight=search.best_params_["class_weight"],
                    random_state=seed,
                    max_iter=3000,
                ),
                cv=3,
                method="sigmoid",
            )
            cal_svc.fit(X_train, y_train)
            best_model = cal_svc

        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"    Best {name}: CV {scoring}={search.best_score_:.4f} | "
                f"params={search.best_params_} | time={elapsed:.2f}s"
            )
        results[name] = {
            "estimator": best_model,
            "best_params": search.best_params_,
            "best_cv_score": float(search.best_score_),
            "training_time_sec": float(elapsed),
        }

    return results
