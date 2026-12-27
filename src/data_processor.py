"""CSV dataset validation, quality inspection, and cleaning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import LABEL_COLUMN_CANDIDATES, OPTIONAL_COLUMNS, REQUIRED_COLUMNS


@dataclass
class ValidationResult:
    """Result of validating an uploaded CSV dataframe."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    missing_required: list[str]
    has_helpful_votes: bool
    detected_label_column: Optional[str]


@dataclass
class DataQualityReport:
    """Dataset quality metrics before and after cleaning."""

    raw_rows: int
    cleaned_rows: int
    unique_reviewers_raw: int
    unique_reviewers_cleaned: int
    duplicate_rows: int
    missing_values_by_col: dict[str, int]
    total_missing_values: int
    invalid_rating_rows: int
    invalid_date_rows: int
    empty_text_rows: int
    removed_rows: int


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to stripped lowercase snake_case."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out


def validate_dataset(df: pd.DataFrame) -> ValidationResult:
    """Validate required columns, optional columns, and basic data integrity."""
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return ValidationResult(
            is_valid=False,
            errors=["Uploaded CSV file is empty or could not be parsed."],
            warnings=[],
            missing_required=list(REQUIRED_COLUMNS),
            has_helpful_votes=False,
            detected_label_column=None,
        )

    norm_cols = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    missing_required = [c for c in REQUIRED_COLUMNS if c not in norm_cols]
    if missing_required:
        errors.append(
            f"Missing required column(s): {', '.join(missing_required)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
        )

    has_helpful_votes = "helpful_votes" in norm_cols
    if not has_helpful_votes:
        warnings.append(
            "Optional column 'helpful_votes' not found. Defaulting helpful_votes to 0."
        )

    detected_label_column = next(
        (c for c in LABEL_COLUMN_CANDIDATES if c in norm_cols), None
    )
    if detected_label_column is None:
        warnings.append(
            "No ground-truth label column detected (e.g., 'label' or 'is_outlier'). "
            "Unsupervised anomaly detection (Isolation Forest & DBSCAN) will run, "
            "and Stacking Classifier training will be skipped to prevent fake metrics."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        missing_required=missing_required,
        has_helpful_votes=has_helpful_votes,
        detected_label_column=detected_label_column,
    )


def _normalize_label_series(series: pd.Series) -> pd.Series:
    """Map binary or text labels to {0, 1, NaN} where 1 = Potential Outlier."""
    def _map_val(v: Any) -> float:
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            if float(v) == 1.0:
                return 1.0
            if float(v) == 0.0:
                return 0.0
            return np.nan
        s = str(v).strip().lower()
        if s in {"1", "outlier", "potential outlier", "anomaly", "suspicious", "yes", "true", "fraud", "fake"}:
            return 1.0
        if s in {"0", "normal", "legit", "legitimate", "genuine", "no", "false"}:
            return 0.0
        return np.nan

    return series.map(_map_val)


def clean_and_inspect_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, DataQualityReport, ValidationResult]:
    """Inspect dataset quality, clean invalid/duplicate records, and return cleaned DataFrame."""
    df = normalize_column_names(raw_df)
    validation = validate_dataset(df)
    if not validation.is_valid:
        empty_report = DataQualityReport(
            raw_rows=len(df),
            cleaned_rows=0,
            unique_reviewers_raw=0,
            unique_reviewers_cleaned=0,
            duplicate_rows=0,
            missing_values_by_col={},
            total_missing_values=0,
            invalid_rating_rows=0,
            invalid_date_rows=0,
            empty_text_rows=0,
            removed_rows=len(df),
        )
        return pd.DataFrame(), empty_report, validation

    raw_rows = len(df)
    unique_reviewers_raw = int(df["reviewer_id"].dropna().astype(str).nunique())
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = int(sum(missing_by_col.values()))
    duplicate_rows = int(df.duplicated().sum())

    # 1. Remove exact duplicate rows
    cleaned = df.drop_duplicates().copy()

    # 2. Clean reviewer_id
    cleaned["reviewer_id"] = cleaned["reviewer_id"].astype(str).str.strip()
    cleaned = cleaned[~cleaned["reviewer_id"].isin(["", "nan", "None", "null"])]

    # 3. Clean rating (must be numeric in [1, 5])
    cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce")
    invalid_rating_mask = cleaned["rating"].isna() | (cleaned["rating"] < 1) | (cleaned["rating"] > 5)
    invalid_rating_rows = int(invalid_rating_mask.sum())
    cleaned = cleaned[~invalid_rating_mask]

    # 4. Clean review_date
    cleaned["review_date"] = pd.to_datetime(cleaned["review_date"], errors="coerce")
    invalid_date_mask = cleaned["review_date"].isna()
    invalid_date_rows = int(invalid_date_mask.sum())
    cleaned = cleaned[~invalid_date_mask]

    # 5. Clean review_text
    cleaned["review_text"] = cleaned["review_text"].fillna("").astype(str).str.strip()
    empty_text_mask = cleaned["review_text"].str.len() == 0
    empty_text_rows = int(empty_text_mask.sum())
    cleaned = cleaned[~empty_text_mask]

    # 6. Optional helpful_votes
    if "helpful_votes" in cleaned.columns:
        cleaned["helpful_votes"] = (
            pd.to_numeric(cleaned["helpful_votes"], errors="coerce")
            .fillna(0)
            .clip(lower=0)
        )
    else:
        cleaned["helpful_votes"] = 0.0

    # 7. Optional label column
    if validation.detected_label_column:
        cleaned["label"] = _normalize_label_series(
            cleaned[validation.detected_label_column]
        )

    cleaned = cleaned.reset_index(drop=True)
    quality = DataQualityReport(
        raw_rows=raw_rows,
        cleaned_rows=len(cleaned),
        unique_reviewers_raw=unique_reviewers_raw,
        unique_reviewers_cleaned=int(cleaned["reviewer_id"].nunique()),
        duplicate_rows=duplicate_rows,
        missing_values_by_col=missing_by_col,
        total_missing_values=total_missing,
        invalid_rating_rows=invalid_rating_rows,
        invalid_date_rows=invalid_date_rows,
        empty_text_rows=empty_text_rows,
        removed_rows=raw_rows - len(cleaned),
    )
    return cleaned, quality, validation
