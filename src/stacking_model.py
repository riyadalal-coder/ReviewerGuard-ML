"""Leak-free Stacking Classifier (RF + SVM + KNN -> Logistic Regression) and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.anomaly_detection import UnsupervisedPipeline, fit_unsupervised_pipeline
from src.config import (
    ANOMALY_FEATURE_COLUMNS,
    DEFAULT_CONFIG,
    FEATURE_COLUMNS,
    MODELS_DIR,
)

ALL_MODEL_FEATURES = FEATURE_COLUMNS + ANOMALY_FEATURE_COLUMNS


@dataclass
class AnalysisBundle:
    """Complete output of the ReviewerGuard ML pipeline."""

    reviewer_df: pd.DataFrame
    unsupervised_pipeline: UnsupervisedPipeline
    supervised_trained: bool
    supervised_status_message: str
    train_size: int = 0
    test_size: int = 0
    model_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion_mat: Optional[np.ndarray] = None
    classification_rep: str = ""
    stacking_model: Optional[StackingClassifier] = None
    base_models: dict[str, Pipeline] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


def _make_base_pipeline(estimator: Any) -> Pipeline:
    """Wrap an estimator with median imputation and standard scaling."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def _evaluate_binary_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, and F1 on held-out test data."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def run_full_analysis(
    reviewer_features_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> AnalysisBundle:
    """Run unsupervised anomaly detection and (if valid labels exist) leak-free Stacking Classifier."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    df = reviewer_features_df.copy()

    has_labels = "true_label" in df.columns and df["true_label"].notna().sum() >= 20
    if has_labels:
        labelled = df[df["true_label"].notna()].copy()
        y_all = labelled["true_label"].astype(int)
        class_counts = y_all.value_counts()
        if len(class_counts) < 2 or int(class_counts.min()) < 5:
            has_labels = False
            status_msg = (
                "Labelled data is insufficient for stratified train/test splitting "
                "(requires at least 20 labelled reviewers and >= 5 samples per class). "
                "Showing unsupervised Isolation Forest and DBSCAN results only."
            )
        else:
            status_msg = "Stacking Classifier trained and evaluated with leak-free stratified split."
    else:
        status_msg = (
            "No ground-truth label column (e.g., 'label' or 'is_outlier') with sufficient "
            "labelled reviewers (>= 20) was found. Showing unsupervised Isolation Forest and "
            "DBSCAN results without fabricating supervised accuracy metrics."
        )

    if not has_labels:
        unsup = fit_unsupervised_pipeline(df, cfg)
        enriched = unsup.transform_features(df)
        enriched["final_classification"] = np.where(
            (enriched["if_is_outlier"] == 1) | (enriched["dbscan_is_noise"] == 1),
            "Potential Outlier",
            "Normal",
        )
        enriched["outlier_probability"] = np.round(enriched["anomaly_score_0_100"] / 100.0, 3)
        enriched["prediction_source"] = "Unsupervised Consensus (IF + DBSCAN)"
        return AnalysisBundle(
            reviewer_df=enriched,
            unsupervised_pipeline=unsup,
            supervised_trained=False,
            supervised_status_message=status_msg,
            config=cfg,
        )

    # --- Supervised + Unsupervised Leak-Free Pipeline ---
    labelled_df = df[df["true_label"].notna()].copy()
    unlabelled_df = df[df["true_label"].isna()].copy()

    y_labelled = labelled_df["true_label"].astype(int).to_numpy()
    train_idx, test_idx = train_test_split(
        labelled_df.index.to_numpy(),
        test_size=float(cfg["test_size"]),
        random_state=int(cfg["random_state"]),
        stratify=y_labelled,
    )

    train_raw = labelled_df.loc[train_idx].copy()
    test_raw = labelled_df.loc[test_idx].copy()

    # Fit unsupervised anomaly models ONLY on training split to prevent data leakage
    unsup = fit_unsupervised_pipeline(train_raw, cfg)
    train_enriched = unsup.transform_features(train_raw)
    test_enriched = unsup.transform_features(test_raw)

    X_train = train_enriched[ALL_MODEL_FEATURES].to_numpy(dtype=float)
    y_train = train_enriched["true_label"].astype(int).to_numpy()
    X_test = test_enriched[ALL_MODEL_FEATURES].to_numpy(dtype=float)
    y_test = test_enriched["true_label"].astype(int).to_numpy()

    rs = int(cfg["random_state"])
    n_neighbors = max(1, min(5, len(X_train) - 1))
    min_class_train = int(pd.Series(y_train).value_counts().min())
    n_splits = max(2, min(int(cfg["cv_folds"]), min_class_train))

    rf_pipe = _make_base_pipeline(
        RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=rs
        )
    )
    svm_pipe = _make_base_pipeline(
        SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=rs)
    )
    knn_pipe = _make_base_pipeline(
        KNeighborsClassifier(n_neighbors=n_neighbors)
    )

    base_models = {
        "Random Forest": rf_pipe,
        "SVM": svm_pipe,
        "KNN": knn_pipe,
    }

    metrics: dict[str, dict[str, float]] = {}
    for name, pipe in base_models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics[name] = _evaluate_binary_model(y_test, preds)

    # Stacking Classifier uses out-of-fold predictions internally via StratifiedKFold
    stacking_clf = StackingClassifier(
        estimators=[
            ("rf", _make_base_pipeline(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=rs))),
            ("svm", _make_base_pipeline(SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=rs))),
            ("knn", _make_base_pipeline(KNeighborsClassifier(n_neighbors=n_neighbors))),
        ],
        final_estimator=LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=rs
        ),
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs),
        stack_method="predict_proba",
        n_jobs=1,
    )
    stacking_clf.fit(X_train, y_train)
    stack_preds = stacking_clf.predict(X_test)
    metrics["Stacking Classifier"] = _evaluate_binary_model(y_test, stack_preds)

    cm = confusion_matrix(y_test, stack_preds, labels=[0, 1])
    rep = classification_report(
        y_test,
        stack_preds,
        labels=[0, 1],
        target_names=["Normal", "Potential Outlier"],
        zero_division=0,
    )

    # Combine enriched dataframes and generate Stacking predictions
    parts = [train_enriched, test_enriched]
    if not unlabelled_df.empty:
        parts.append(unsup.transform_features(unlabelled_df))
    all_enriched = pd.concat(parts, axis=0).sort_index()

    X_all = all_enriched[ALL_MODEL_FEATURES].to_numpy(dtype=float)
    final_preds = stacking_clf.predict(X_all)
    final_probs = stacking_clf.predict_proba(X_all)[:, 1]

    all_enriched["final_classification"] = np.where(
        final_preds == 1, "Potential Outlier", "Normal"
    )
    all_enriched["outlier_probability"] = np.round(final_probs, 4)
    all_enriched["prediction_source"] = "Stacking Classifier"

    return AnalysisBundle(
        reviewer_df=all_enriched,
        unsupervised_pipeline=unsup,
        supervised_trained=True,
        supervised_status_message=status_msg,
        train_size=len(X_train),
        test_size=len(X_test),
        model_metrics=metrics,
        confusion_mat=cm,
        classification_rep=rep,
        stacking_model=stacking_clf,
        base_models=base_models,
        config=cfg,
    )


def save_model_bundle(bundle: AnalysisBundle, filename: str = "reviewerguard_bundle.joblib") -> Path:
    """Save trained unsupervised and stacking models to disk using Joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / filename
    payload = {
        "unsupervised_pipeline": bundle.unsupervised_pipeline,
        "stacking_model": bundle.stacking_model,
        "base_models": bundle.base_models,
        "model_metrics": bundle.model_metrics,
        "supervised_trained": bundle.supervised_trained,
        "config": bundle.config,
    }
    joblib.dump(payload, target)
    return target


def load_model_bundle(filepath: Path | None = None) -> Optional[dict[str, Any]]:
    """Load a saved model bundle from disk using Joblib."""
    target = filepath or (MODELS_DIR / "reviewerguard_bundle.joblib")
    if not target.exists():
        return None
    return joblib.load(target)
