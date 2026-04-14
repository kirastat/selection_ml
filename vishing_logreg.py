
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from vishing_detector import FRAUD_PATTERNS, TRIGGER_CATEGORIES, VishingDetector

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_DIR = REPO_ROOT / "vishing" / "samples"
DEFAULT_MODEL_PATH = REPO_ROOT / "artifacts" / "logreg_model.joblib"
FRAUD_LABEL = 0
NOT_FRAUD_LABEL = 1


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Extracts a field from a list of dict samples for sklearn pipelines."""

    def __init__(self, field_name: str, default):
        self.field_name = field_name
        self.default = default

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [sample.get(self.field_name, self.default) for sample in X]


@dataclass
class ThresholdMetrics:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float


def _safe_float(value: Optional[float]) -> float:
    if value is None:
        return 0.0
    return float(value)


def make_numeric_features(
    transcript: str,
    text_analysis: Dict,
    audio_features: Dict,
) -> Dict[str, float]:
    """Convert baseline outputs into dense numeric features for the ML model."""
    matched_patterns = text_analysis.get("matched_patterns", [])
    matched_triggers = text_analysis.get("matched_triggers", [])

    features: Dict[str, float] = {
        "baseline_total_score": _safe_float(text_analysis.get("total_score")),
        "trigger_density": _safe_float(text_analysis.get("trigger_density")),
        "categories_hit": _safe_float(text_analysis.get("categories_hit")),
        "matched_trigger_count": float(sum(count for _, count in matched_triggers)),
        "matched_trigger_unique": float(len(matched_triggers)),
        "matched_pattern_count": float(sum(count for _, count, _ in matched_patterns)),
        "matched_pattern_unique": float(len(matched_patterns)),
        "transcript_word_count": float(len(transcript.split())),
        "transcript_char_count": float(len(transcript)),
    }

    for category_name in TRIGGER_CATEGORIES:
        features[f"category_score::{category_name}"] = _safe_float(
            text_analysis.get("category_scores", {}).get(category_name)
        )

    pattern_hits_by_pattern = {
        pattern: float(count) for pattern, count, _weight in matched_patterns
    }
    for pattern_idx, (pattern, _weight) in enumerate(FRAUD_PATTERNS):
        features[f"pattern_hits::{pattern_idx:02d}"] = pattern_hits_by_pattern.get(
            pattern, 0.0
        )

    for feature_name in ("rms_mean", "zcr_mean", "mfcc0_mean", "voice_ratio"):
        features[f"audio::{feature_name}"] = _safe_float(audio_features.get(feature_name))

    return features


def build_logreg_pipeline(c_value: float) -> Pipeline:
    """Build a text + numeric feature pipeline."""
    return Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    transformer_list=[
                        (
                            "char_tfidf",
                            Pipeline(
                                steps=[
                                    ("select", FeatureSelector("transcript", "")),
                                    (
                                        "tfidf",
                                        TfidfVectorizer(
                                            analyzer="char_wb",
                                            ngram_range=(3, 5),
                                            lowercase=False,
                                            min_df=1,
                                            sublinear_tf=True,
                                        ),
                                    ),
                                ]
                            ),
                        ),
                        (
                            "numeric",
                            Pipeline(
                                steps=[
                                    ("select", FeatureSelector("numeric_features", {})),
                                    ("dictvec", DictVectorizer(sparse=True)),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=4000,
                    random_state=42,
                    solver="liblinear",
                ),
            ),
        ]
    )


def fraud_probability_from_proba(
    pipeline: Pipeline,
    probabilities: np.ndarray,
) -> np.ndarray:
    """Return P(label=0 fraud) regardless of class ordering inside sklearn."""
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    fraud_index = classes.index(FRAUD_LABEL)
    return probabilities[:, fraud_index]


def find_best_threshold(
    y_true: Sequence[int],
    fraud_probabilities: Sequence[float],
) -> ThresholdMetrics:
    """Pick a probability threshold on CV predictions, optimizing fraud F1."""
    candidate_thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(0.20, 0.80, 25),
                np.asarray(fraud_probabilities, dtype=float),
            ]
        )
    )

    best_metrics: Optional[ThresholdMetrics] = None

    for threshold in candidate_thresholds:
        predicted = [
            FRAUD_LABEL if prob >= threshold else NOT_FRAUD_LABEL
            for prob in fraud_probabilities
        ]
        metrics = ThresholdMetrics(
            threshold=float(threshold),
            accuracy=accuracy_score(y_true, predicted),
            precision=precision_score(
                y_true, predicted, pos_label=FRAUD_LABEL, zero_division=0
            ),
            recall=recall_score(
                y_true, predicted, pos_label=FRAUD_LABEL, zero_division=0
            ),
            f1=f1_score(y_true, predicted, pos_label=FRAUD_LABEL, zero_division=0),
        )

        if best_metrics is None:
            best_metrics = metrics
            continue

        if metrics.f1 > best_metrics.f1:
            best_metrics = metrics
            continue

        if metrics.f1 == best_metrics.f1 and metrics.recall > best_metrics.recall:
            best_metrics = metrics
            continue

        if (
            metrics.f1 == best_metrics.f1
            and metrics.recall == best_metrics.recall
            and metrics.threshold < best_metrics.threshold
        ):
            best_metrics = metrics

    return best_metrics or ThresholdMetrics(0.5, 0.0, 0.0, 0.0, 0.0)


def gather_labeled_wavs(root_dir: Path) -> List[Tuple[Path, int]]:
    """Collect labeled WAV files from Fraud/ and NotFraud/ subdirectories."""
    fraud_dir = root_dir / "Fraud"
    not_fraud_dir = root_dir / "NotFraud"

    labeled_files: List[Tuple[Path, int]] = []

    for wav_path in sorted(fraud_dir.glob("*.wav")):
        labeled_files.append((wav_path, FRAUD_LABEL))
    for wav_path in sorted(not_fraud_dir.glob("*.wav")):
        labeled_files.append((wav_path, NOT_FRAUD_LABEL))

    if not labeled_files:
        raise FileNotFoundError(
            f"No labeled WAV files found in {root_dir}. "
            "Expected Fraud/ and NotFraud/ subdirectories."
        )

    return labeled_files


class LogisticRegressionVishingDetector(VishingDetector):
    """Primary classifier based on logistic regression over ASR-derived features."""

    def __init__(
        self,
        vosk_model_path: Optional[str] = None,
        decision_threshold: float = 0.5,
        model_bundle_path: Optional[str] = None,
    ):
        super().__init__(vosk_model_path=vosk_model_path, threshold=decision_threshold)
        self.decision_threshold = decision_threshold
        self.pipeline: Optional[Pipeline] = None
        self.model_bundle_path = str(model_bundle_path) if model_bundle_path else None
        self.metadata: Dict = {}

    def build_sample(self, wav_path: str) -> Dict:
        transcript = self.transcribe(wav_path)
        text_analysis = self.analyze_text(transcript)
        audio_features = self.extract_audio_features(wav_path)
        numeric_features = make_numeric_features(
            transcript=transcript,
            text_analysis=text_analysis,
            audio_features=audio_features,
        )

        return {
            "path": wav_path,
            "transcript": transcript,
            "text_analysis": text_analysis,
            "audio_features": audio_features,
            "numeric_features": numeric_features,
        }

    def load(self, model_path: str) -> None:
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.decision_threshold = float(bundle["decision_threshold"])
        self.threshold = self.decision_threshold
        self.metadata = bundle.get("metadata", {})
        self.model_bundle_path = model_path
        logger.info(
            "Loaded logistic regression model from %s (threshold=%.3f)",
            model_path,
            self.decision_threshold,
        )

    def save(self, model_path: str) -> None:
        if self.pipeline is None:
            raise RuntimeError("Cannot save model before training.")

        output_path = Path(model_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "decision_threshold": self.decision_threshold,
                "metadata": self.metadata,
            },
            output_path,
        )
        self.model_bundle_path = str(output_path)
        logger.info("Saved logistic regression model to %s", output_path)

    def train(
        self,
        train_dir: str,
        output_model_path: Optional[str] = None,
        c_candidates: Optional[Sequence[float]] = None,
    ) -> Dict:
        if self.model is None:
            raise RuntimeError(
                "Vosk model is required to train the logistic regression detector."
            )

        train_root = Path(train_dir)
        labeled_files = gather_labeled_wavs(train_root)
        logger.info("Preparing training set from %s (%d files)", train_root, len(labeled_files))

        prepared_samples: List[Dict] = []
        labels: List[int] = []
        started_at = time()

        for idx, (wav_path, label) in enumerate(labeled_files, start=1):
            logger.info("  [%d/%d] Feature extraction: %s", idx, len(labeled_files), wav_path.name)
            sample = self.build_sample(str(wav_path))
            prepared_samples.append(sample)
            labels.append(label)

        X_train = prepared_samples
        y_train = np.asarray(labels, dtype=int)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        best_candidate: Optional[Dict] = None
        c_candidates = c_candidates or (0.5, 1.0, 2.0, 4.0)

        logger.info("Selecting regularization strength via 5-fold CV")
        for c_value in c_candidates:
            pipeline = build_logreg_pipeline(c_value=c_value)
            oof_proba = cross_val_predict(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=None,
            )
            pipeline.fit(X_train, y_train)
            fraud_proba = fraud_probability_from_proba(pipeline, oof_proba)
            threshold_metrics = find_best_threshold(y_train, fraud_proba)

            candidate = {
                "c_value": float(c_value),
                "threshold_metrics": threshold_metrics,
            }

            logger.info(
                "  CV candidate C=%.2f -> F1=%.3f, recall=%.3f, precision=%.3f, threshold=%.3f",
                c_value,
                threshold_metrics.f1,
                threshold_metrics.recall,
                threshold_metrics.precision,
                threshold_metrics.threshold,
            )

            if best_candidate is None:
                best_candidate = candidate
                continue

            current = candidate["threshold_metrics"]
            best = best_candidate["threshold_metrics"]
            if current.f1 > best.f1:
                best_candidate = candidate
            elif current.f1 == best.f1 and current.recall > best.recall:
                best_candidate = candidate

        assert best_candidate is not None

        best_c = best_candidate["c_value"]
        threshold_metrics = best_candidate["threshold_metrics"]
        self.pipeline = build_logreg_pipeline(c_value=best_c)
        self.pipeline.fit(X_train, y_train)
        self.decision_threshold = threshold_metrics.threshold
        self.threshold = self.decision_threshold
        self.metadata = {
            "train_dir": str(train_root),
            "train_size": len(labeled_files),
            "cv_best_c": best_c,
            "cv_accuracy": threshold_metrics.accuracy,
            "cv_precision": threshold_metrics.precision,
            "cv_recall": threshold_metrics.recall,
            "cv_f1": threshold_metrics.f1,
            "decision_threshold": self.decision_threshold,
            "training_seconds": round(time() - started_at, 2),
        }

        logger.info(
            "Training complete: C=%.2f, threshold=%.3f, CV F1=%.3f",
            best_c,
            self.decision_threshold,
            threshold_metrics.f1,
        )

        if output_model_path:
            self.save(output_model_path)

        return self.metadata

    def ensure_model(
        self,
        model_path: Optional[str],
        train_dir: Optional[str],
        retrain: bool = False,
    ) -> None:
        resolved_model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

        if resolved_model_path.exists() and not retrain:
            self.load(str(resolved_model_path))
            return

        resolved_train_dir = Path(train_dir) if train_dir else DEFAULT_TRAIN_DIR
        logger.info(
            "Logistic regression model not found or retraining requested. "
            "Training from %s",
            resolved_train_dir,
        )
        self.train(str(resolved_train_dir), output_model_path=str(resolved_model_path))

    def predict(self, wav_path: str) -> Tuple[int, float, Dict]:
        if self.pipeline is None:
            raise RuntimeError(
                "Logistic regression model is not loaded. "
                "Call ensure_model() or train() before predict()."
            )

        sample = self.build_sample(wav_path)
        probabilities = self.pipeline.predict_proba([sample])
        fraud_probability = float(fraud_probability_from_proba(self.pipeline, probabilities)[0])
        label = FRAUD_LABEL if fraud_probability >= self.decision_threshold else NOT_FRAUD_LABEL

        details = {
            "transcript": sample["transcript"],
            "text_analysis": sample["text_analysis"],
            "audio_features": sample["audio_features"],
            "numeric_features": sample["numeric_features"],
            "fraud_probability": fraud_probability,
            "decision_threshold": self.decision_threshold,
            "metadata": self.metadata,
        }

        return label, fraud_probability, details
