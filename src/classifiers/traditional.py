"""Traditional baseline strategies for phishing URL classification.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import validate_threshold

try:  # Keep import errors actionable when only the neural stack is installed.
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:  # pragma: no cover - exercised in minimal installs.
    joblib = None  # type: ignore[assignment]
    TfidfVectorizer = LogisticRegression = Pipeline = StandardScaler = None  # type: ignore[assignment,misc]
    _SKLEARN_IMPORT_ERROR: ImportError | None = exc
else:
    _SKLEARN_IMPORT_ERROR = None


def _require_sklearn() -> None:
    if _SKLEARN_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Traditional classifiers require scikit-learn and joblib. "
            "Install the project requirements first."
        ) from _SKLEARN_IMPORT_ERROR


class _PersistableThresholdClassifier:
    """Common thresholding and joblib persistence behavior."""

    model_name = "classifier"

    def predict(self, inputs: Any, threshold: float = 0.5) -> NDArray[np.int64]:
        value = validate_threshold(threshold)
        return (self.predict_scores(inputs) >= value).astype(np.int64)

    def save(self, path: str | Path) -> Path:
        _require_sklearn()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        assert joblib is not None
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> Self:
        _require_sklearn()
        assert joblib is not None
        instance = joblib.load(Path(path))
        if not isinstance(instance, cls):
            raise TypeError(f"Artifact does not contain {cls.__name__}")
        return instance


class MajorityClassifier(_PersistableThresholdClassifier):
    """Constant baseline using training-set phishing prevalence as its score."""

    model_name = "majority_baseline"

    def __init__(self) -> None:
        self.positive_prevalence_: float | None = None

    def fit(self, inputs: Any, labels: ArrayLike) -> Self:
        del inputs
        values = np.asarray(labels, dtype=np.int64).reshape(-1)
        if values.size == 0:
            raise ValueError("labels must contain at least one value")
        if not np.isin(values, [0, 1]).all():
            raise ValueError("labels must be binary values 0 or 1")
        self.positive_prevalence_ = float(values.mean())
        return self

    def predict_scores(self, inputs: Any) -> NDArray[np.float64]:
        if self.positive_prevalence_ is None:
            raise RuntimeError("classifier must be fitted before prediction")
        try:
            count = len(inputs)
        except TypeError as exc:
            raise TypeError("inputs must be sized") from exc
        return np.full(count, self.positive_prevalence_, dtype=np.float64)


class LexicalLogisticClassifier(_PersistableThresholdClassifier):
    """Logistic regression over standardized, engineered lexical features."""

    model_name = "lexical_logistic_regression"

    def __init__(
        self,
        *,
        c: float = 1.0,
        max_iter: int = 1_000,
        class_weight: str | dict[int, float] | None = "balanced",
        random_state: int = 42,
    ) -> None:
        _require_sklearn()
        if c <= 0:
            raise ValueError("c must be positive")
        assert Pipeline is not None and StandardScaler is not None
        assert LogisticRegression is not None
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=c,
                        max_iter=max_iter,
                        class_weight=class_weight,
                        random_state=random_state,
                        solver="liblinear",
                    ),
                ),
            ]
        )

    def fit(self, inputs: ArrayLike, labels: ArrayLike) -> Self:
        matrix = np.asarray(inputs, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("lexical inputs must have shape [samples, features]")
        self.pipeline.fit(matrix, np.asarray(labels, dtype=np.int64))
        return self

    def predict_scores(self, inputs: ArrayLike) -> NDArray[np.float64]:
        matrix = np.asarray(inputs, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("lexical inputs must have shape [samples, features]")
        probabilities = self.pipeline.predict_proba(matrix)
        classes = self.pipeline.named_steps["classifier"].classes_
        positive_columns = np.flatnonzero(classes == 1)
        if positive_columns.size != 1:
            raise RuntimeError("fitted classifier is missing phishing class 1")
        return np.asarray(probabilities[:, positive_columns[0]], dtype=np.float64)

    @property
    def coefficients_(self) -> NDArray[np.float64]:
        """Return coefficients in standardized feature space."""

        classifier = self.pipeline.named_steps["classifier"]
        return np.asarray(classifier.coef_[0], dtype=np.float64)

    def feature_contributions(self, inputs: ArrayLike) -> NDArray[np.float64]:
        """Return per-feature logit contributions for explainability."""

        matrix = np.asarray(inputs, dtype=np.float64)
        scaled = self.pipeline.named_steps["scaler"].transform(matrix)
        return np.asarray(scaled * self.coefficients_, dtype=np.float64)


class TfidfClassifier(_PersistableThresholdClassifier):
    """Character n-gram TF-IDF with logistic regression."""

    model_name = "character_tfidf_logistic_regression"

    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = (3, 5),
        min_df: int = 2,
        max_features: int | None = 100_000,
        sublinear_tf: bool = True,
        c: float = 4.0,
        max_iter: int = 1_000,
        class_weight: str | dict[int, float] | None = "balanced",
        random_state: int = 42,
    ) -> None:
        _require_sklearn()
        if ngram_range[0] < 1 or ngram_range[0] > ngram_range[1]:
            raise ValueError("ngram_range must be a positive increasing pair")
        assert Pipeline is not None and TfidfVectorizer is not None
        assert LogisticRegression is not None
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=ngram_range,
                        min_df=min_df,
                        max_features=max_features,
                        sublinear_tf=sublinear_tf,
                        lowercase=False,
                        dtype=np.float32,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=c,
                        max_iter=max_iter,
                        class_weight=class_weight,
                        random_state=random_state,
                        solver="liblinear",
                    ),
                ),
            ]
        )

    @staticmethod
    def _normalize_urls(inputs: Any) -> list[str]:
        urls = [str(value) for value in inputs]
        if not urls:
            raise ValueError("at least one URL is required")
        return urls

    def fit(self, inputs: Any, labels: ArrayLike) -> Self:
        self.pipeline.fit(self._normalize_urls(inputs), np.asarray(labels, dtype=np.int64))
        return self

    def predict_scores(self, inputs: Any) -> NDArray[np.float64]:
        probabilities = self.pipeline.predict_proba(self._normalize_urls(inputs))
        classes = self.pipeline.named_steps["classifier"].classes_
        positive_columns = np.flatnonzero(classes == 1)
        if positive_columns.size != 1:
            raise RuntimeError("fitted classifier is missing phishing class 1")
        return np.asarray(probabilities[:, positive_columns[0]], dtype=np.float64)
