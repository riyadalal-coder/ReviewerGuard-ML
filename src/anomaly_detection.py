"""Unsupervised anomaly detection (Isolation Forest & DBSCAN) with explainability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, FEATURE_COLUMNS


@dataclass
class UnsupervisedPipeline:
    """Train-fitted unsupervised anomaly detection pipeline (leak-free)."""

    imputer: SimpleImputer
    scaler: StandardScaler
    iso_forest: IsolationForest
    dbscan: DBSCAN
    pca: PCA
    core_samples: np.ndarray
    core_labels: np.ndarray
    eps: float
    if_score_min: float
    if_score_max: float
    feature_medians: dict[str, float]
    feature_stds: dict[str, float]
    n_clusters: int

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted Isolation Forest, DBSCAN, PCA, and 0-100 score to any dataframe."""
        out = df.copy()
        X_raw = out[FEATURE_COLUMNS].to_numpy(dtype=float)
        X_imp = self.imputer.transform(X_raw)
        X_scaled = self.scaler.transform(X_imp)

        # Isolation Forest: higher decision_function = more normal; negate for anomaly severity
        raw_if_decision = self.iso_forest.decision_function(X_scaled)
        if_pred = self.iso_forest.predict(X_scaled)  # -1 outlier, 1 normal
        if_is_outlier = (if_pred == -1).astype(int)

        # Normalize IF anomaly severity to [0, 1] using train bounds
        denom = max(self.if_score_max - self.if_score_min, 1e-6)
        if_severity = np.clip((self.if_score_max - raw_if_decision) / denom, 0.0, 1.0)

        # DBSCAN leak-free assignment via distance to train core samples
        if len(self.core_samples) > 0:
            dists = pairwise_distances(X_scaled, self.core_samples, metric="euclidean")
            nearest_idx = np.argmin(dists, axis=1)
            nearest_dist = dists[np.arange(len(X_scaled)), nearest_idx]
            db_labels = np.where(
                nearest_dist <= self.eps, self.core_labels[nearest_idx], -1
            )
        else:
            db_labels = np.full(len(X_scaled), -1, dtype=int)

        db_is_noise = (db_labels == -1).astype(int)

        # Behavioral z-score component (review frequency, extreme ratings, short/long text)
        z_freq = np.abs(
            (out["review_frequency_per_day"].to_numpy(dtype=float) - self.feature_medians["review_frequency_per_day"])
            / max(self.feature_stds["review_frequency_per_day"], 1e-3)
        )
        z_ext = np.abs(
            (out["extreme_rating_ratio"].to_numpy(dtype=float) - self.feature_medians["extreme_rating_ratio"])
            / max(self.feature_stds["extreme_rating_ratio"], 1e-3)
        )
        z_len = np.abs(
            (out["avg_review_length"].to_numpy(dtype=float) - self.feature_medians["avg_review_length"])
            / max(self.feature_stds["avg_review_length"], 1e-3)
        )
        behav_component = np.clip((z_freq + z_ext + z_len) / 9.0, 0.0, 1.0)

        # 0-100 Behavioural Anomaly Score
        score_0_100 = np.round(
            np.clip(
                (0.55 * if_severity + 0.25 * db_is_noise + 0.20 * behav_component) * 100.0,
                0.0,
                100.0,
            ),
            1,
        )

        # 2D PCA projection for interactive scatter plots
        coords = self.pca.transform(X_scaled)

        out["if_anomaly_score"] = np.round(-raw_if_decision, 4)
        out["if_is_outlier"] = if_is_outlier
        out["if_result"] = np.where(if_is_outlier == 1, "Potential Outlier", "Normal")
        out["dbscan_cluster"] = db_labels
        out["dbscan_is_noise"] = db_is_noise
        out["dbscan_result"] = np.where(db_is_noise == 1, "Noise (Outlier)", "Clustered")
        out["anomaly_score_0_100"] = score_0_100
        out["pca_1"] = np.round(coords[:, 0], 4)
        out["pca_2"] = np.round(coords[:, 1], 4)

        out["explanation"] = [
            _build_explanation(row, self.feature_medians)
            for _, row in out.iterrows()
        ]
        return out


def _build_explanation(row: pd.Series, medians: dict[str, float]) -> str:
    """Generate a clear, non-accusatory behavioral explanation for a reviewer."""
    reasons: list[str] = []

    if row["review_frequency_per_day"] > max(medians["review_frequency_per_day"] * 2.5, 1.0):
        reasons.append(
            f"High review frequency ({row['review_frequency_per_day']:.2f}/day vs median {medians['review_frequency_per_day']:.2f}/day)"
        )
    if row["extreme_rating_ratio"] >= 0.85 and row["total_reviews"] >= 2:
        reasons.append(
            f"Predominantly extreme ratings ({row['extreme_rating_ratio']*100:.0f}% are 1★ or 5★)"
        )
    if row["rating_std"] == 0.0 and row["total_reviews"] >= 3:
        reasons.append(
            f"Zero rating variation across {int(row['total_reviews'])} reviews (always {row['avg_rating']:.1f}★)"
        )
    if row["avg_review_length"] < max(medians["avg_review_length"] * 0.45, 25.0):
        reasons.append(
            f"Unusually short review length (avg {row['avg_review_length']:.0f} chars vs median {medians['avg_review_length']:.0f})"
        )
    if row["if_is_outlier"] == 1:
        reasons.append("Flagged by Isolation Forest as isolated in feature space")
    if row["dbscan_is_noise"] == 1:
        reasons.append("Classified as density noise (-1) by DBSCAN")

    if not reasons:
        return "Behavioural metrics fall within normal reviewer cluster boundaries."
    return "; ".join(reasons) + " — Requires Investigation."


def fit_unsupervised_pipeline(
    train_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> UnsupervisedPipeline:
    """Fit imputer, scaler, Isolation Forest, DBSCAN, and PCA on training data only."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    X_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_raw)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    iso_forest = IsolationForest(
        n_estimators=int(cfg["if_n_estimators"]),
        contamination=float(cfg["if_contamination"]),
        random_state=int(cfg["random_state"]),
    )
    iso_forest.fit(X_scaled)
    train_decisions = iso_forest.decision_function(X_scaled)

    dbscan = DBSCAN(
        eps=float(cfg["dbscan_eps"]),
        min_samples=int(cfg["dbscan_min_samples"]),
    )
    db_labels = dbscan.fit_predict(X_scaled)
    core_idx = dbscan.core_sample_indices_
    core_samples = X_scaled[core_idx] if len(core_idx) > 0 else np.empty((0, X_scaled.shape[1]))
    core_labels = db_labels[core_idx] if len(core_idx) > 0 else np.empty((0,), dtype=int)
    unique_clusters = [c for c in set(db_labels) if c != -1]

    n_components = min(2, X_scaled.shape[1], max(1, X_scaled.shape[0]))
    pca = PCA(n_components=2, random_state=int(cfg["random_state"]))
    if n_components < 2:
        # Pad if fewer than 2 samples/features
        pca.fit(np.pad(X_scaled, ((0, max(0, 2 - X_scaled.shape[0])), (0, 0))))
    else:
        pca.fit(X_scaled)

    medians = {col: float(train_df[col].median()) for col in FEATURE_COLUMNS}
    stds = {col: float(train_df[col].std(ddof=0) or 1.0) for col in FEATURE_COLUMNS}

    return UnsupervisedPipeline(
        imputer=imputer,
        scaler=scaler,
        iso_forest=iso_forest,
        dbscan=dbscan,
        pca=pca,
        core_samples=core_samples,
        core_labels=core_labels,
        eps=float(cfg["dbscan_eps"]),
        if_score_min=float(np.min(train_decisions)),
        if_score_max=float(np.max(train_decisions)),
        feature_medians=medians,
        feature_stds=stds,
        n_clusters=len(unique_clusters),
    )
