"""Feature extraction, feature selection, and dimensionality reduction utilities.

Implements and compares:
- Bag of Words (CountVectorizer): word unigrams/ngrams, char ngrams
- TF-IDF (TfidfVectorizer): word unigrams/ngrams, char ngrams, combined word+char
- Feature selection: Chi-square (chi2), Mutual Information (mutual_info_classif)
- Dimensionality reduction: TruncatedSVD (for sparse text), PCA (for dense inputs)

IMPORTANT: Every transformer MUST be fitted strictly on training data only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
from scipy.sparse import hstack, issparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.preprocessing import StandardScaler


@dataclass
class WordCharVectorizerBundle:
    """Combines word-level and char_wb TF-IDF vectorizers."""

    word_vec: TfidfVectorizer
    char_vec: TfidfVectorizer

    def fit_transform(self, texts: list[str]):
        xw = self.word_vec.fit_transform(texts)
        xc = self.char_vec.fit_transform(texts)
        return hstack([xw, xc]).tocsr()

    def transform(self, texts: list[str]):
        xw = self.word_vec.transform(texts)
        xc = self.char_vec.transform(texts)
        return hstack([xw, xc]).tocsr()


# Preserves Devanagari combining marks (matras), Roman words, numbers, and emojis
TOKEN_PATTERN_MULTILINGUAL = r"(?u)[\w\u0900-\u0963\u0966-\u097F]+|[\U0001F300-\U0001FAFF\u2600-\u27BF]"


def build_vectorizer(kind: str, max_features: int = 10000, min_df: int = 2) -> Any:
    """Factory for BoW / TF-IDF vectorizers across word and character levels."""
    k = kind.lower().strip()
    token_pat = TOKEN_PATTERN_MULTILINGUAL

    if k == "bow_word":
        return CountVectorizer(
            ngram_range=(1, 1),
            max_features=max_features,
            min_df=min_df,
            token_pattern=token_pat,
        )
    if k == "bow_word_ngram":
        return CountVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=min_df,
            token_pattern=token_pat,
        )
    if k == "bow_char":
        return CountVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features,
            min_df=min_df,
        )
    if k == "tfidf_word":
        return TfidfVectorizer(
            ngram_range=(1, 1),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
            token_pattern=token_pat,
        )
    if k == "tfidf_word_ngram":
        return TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
            token_pattern=token_pat,
        )
    if k == "tfidf_char":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
        )
    if k == "tfidf_word_char":
        return WordCharVectorizerBundle(
            word_vec=TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=max_features // 2,
                min_df=min_df,
                sublinear_tf=True,
                token_pattern=token_pat,
            ),
            char_vec=TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=max_features // 2,
                min_df=min_df,
                sublinear_tf=True,
            ),
        )
    raise ValueError(f"Unknown vectorizer kind '{kind}'.")


def apply_feature_selection(
    X_train,
    y_train: np.ndarray,
    X_val,
    X_test,
    method: str = "chi2",
    k: int = 2000,
    seed: int = 42,
):
    """Fit Chi-square or Mutual Information selector strictly on training data."""
    n_features = X_train.shape[1]
    eff_k = min(int(k), n_features)
    m = method.lower().strip()
    if m == "chi2":
        selector = SelectKBest(score_func=chi2, k=eff_k)
    elif m == "mutual_info":
        def mi_fn(X, y):
            # For sparse continuous TF-IDF, binarize token presence for fast, exact discrete MI
            if issparse(X) and not np.issubdtype(X.dtype, np.integer):
                X_bin = (X > 0).astype(np.int32)
                return mutual_info_classif(X_bin, y, random_state=seed, discrete_features=True)
            is_int = np.issubdtype(X.dtype, np.integer)
            return mutual_info_classif(X, y, random_state=seed, discrete_features=is_int)
        selector = SelectKBest(score_func=mi_fn, k=eff_k)
    else:
        raise ValueError(f"Unknown feature selection method '{method}'.")

    X_tr_s = selector.fit_transform(X_train, y_train)
    X_val_s = selector.transform(X_val)
    X_te_s = selector.transform(X_test)
    return selector, X_tr_s, X_val_s, X_te_s


def apply_svd_reduction(
    X_train,
    X_val,
    X_test,
    n_components: int = 250,
    scale_output: bool = True,
    seed: int = 42,
):
    """Fit TruncatedSVD (and optional StandardScaler) strictly on training data."""
    eff_comp = min(int(n_components), max(2, X_train.shape[1] - 1), max(2, X_train.shape[0] - 1))
    svd = TruncatedSVD(n_components=eff_comp, random_state=seed)
    X_tr_d = svd.fit_transform(X_train)
    X_val_d = svd.transform(X_val)
    X_te_d = svd.transform(X_test)

    scaler = None
    if scale_output:
        scaler = StandardScaler()
        X_tr_d = scaler.fit_transform(X_tr_d)
        X_val_d = scaler.transform(X_val_d)
        X_te_d = scaler.transform(X_te_d)

    return (svd, scaler), X_tr_d.astype(np.float64), X_val_d.astype(np.float64), X_te_d.astype(np.float64)


def apply_pca_reduction(
    X_train_dense: np.ndarray,
    X_val_dense: np.ndarray,
    X_test_dense: np.ndarray,
    n_components: int = 150,
    seed: int = 42,
):
    """Fit PCA strictly on dense training features (e.g., after SVD or top-k selection)."""
    eff_comp = min(int(n_components), X_train_dense.shape[1], X_train_dense.shape[0] - 1)
    pca = PCA(n_components=eff_comp, random_state=seed)
    X_tr_p = pca.fit_transform(X_train_dense)
    X_val_p = pca.transform(X_val_dense)
    X_te_p = pca.transform(X_test_dense)
    return pca, X_tr_p.astype(np.float64), X_val_p.astype(np.float64), X_te_p.astype(np.float64)


def save_transformer(obj: Any, path: str) -> None:
    joblib.dump(obj, path)


def load_transformer(path: str) -> Any:
    return joblib.load(path)
