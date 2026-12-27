"""Reviewer-level behavioral feature extraction from cleaned review records."""

from __future__ import annotations

import numpy as np
import pandas as pd


def extract_reviewer_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate review-level records into reviewer-level behavioral features.

    Only uses fields present in the dataset; never invents personal attributes.
    """
    if cleaned_df.empty:
        return pd.DataFrame()

    df = cleaned_df.copy()
    df["review_length"] = df["review_text"].astype(str).str.len()
    df["is_extreme_rating"] = df["rating"].isin([1.0, 5.0]).astype(float)

    grouped = df.groupby("reviewer_id", sort=False)

    agg_dict: dict[str, tuple[str, Any]] = {
        "total_reviews": ("rating", "count"),
        "avg_rating": ("rating", "mean"),
        "rating_std": ("rating", "std"),
        "min_rating": ("rating", "min"),
        "max_rating": ("rating", "max"),
        "extreme_rating_ratio": ("is_extreme_rating", "mean"),
        "avg_review_length": ("review_length", "mean"),
        "std_review_length": ("review_length", "std"),
        "first_review_date": ("review_date", "min"),
        "last_review_date": ("review_date", "max"),
        "avg_helpful_votes": ("helpful_votes", "mean"),
    }

    reviewer_df = grouped.agg(**agg_dict).reset_index()

    # Fill std NaNs (when total_reviews == 1) with 0.0
    reviewer_df["rating_std"] = reviewer_df["rating_std"].fillna(0.0)
    reviewer_df["std_review_length"] = reviewer_df["std_review_length"].fillna(0.0)

    # Activity span in days (at least 1 day to avoid division by zero)
    span_days = (
        (reviewer_df["last_review_date"] - reviewer_df["first_review_date"])
        .dt.total_seconds()
        .div(86400.0)
        .clip(lower=0.0)
    )
    reviewer_df["active_days"] = np.maximum(span_days, 1.0)
    reviewer_df["review_frequency_per_day"] = (
        reviewer_df["total_reviews"] / reviewer_df["active_days"]
    )

    # Preserve ground-truth label if present (majority/max per reviewer)
    if "label" in df.columns:
        label_agg = (
            df.groupby("reviewer_id")["label"]
            .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else np.nan)
            .reset_index()
            .rename(columns={"label": "true_label"})
        )
        reviewer_df = reviewer_df.merge(label_agg, on="reviewer_id", how="left")

    # Round numeric display columns cleanly while keeping precision
    return reviewer_df


def build_activity_timeline(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build daily/monthly review volume timeline for dashboard visualization."""
    if cleaned_df.empty:
        return pd.DataFrame(columns=["period", "review_count", "avg_rating"])

    df = cleaned_df.copy()
    span_days = (df["review_date"].max() - df["review_date"].min()).days
    freq = "D" if span_days <= 90 else "W" if span_days <= 365 else "ME"
    timeline = (
        df.set_index("review_date")
        .resample(freq)
        .agg(review_count=("rating", "count"), avg_rating=("rating", "mean"))
        .reset_index()
        .rename(columns={"review_date": "period"})
    )
    timeline["avg_rating"] = timeline["avg_rating"].fillna(0.0)
    return timeline
