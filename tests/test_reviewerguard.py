"""Comprehensive pytest suite for ReviewerGuard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from data.generate_sample_data import generate_sample_dataset
from src.charts import (
    chart_activity_timeline,
    chart_anomaly_score_distribution,
    chart_confusion_matrix,
    chart_dbscan_clusters,
    chart_isolation_forest_scatter,
    chart_model_comparison,
    chart_normal_vs_outlier_donut,
    chart_rating_distribution,
)
from src.data_processor import clean_and_inspect_dataset
from src.database import (
    authenticate_user,
    clear_analysis_history,
    get_analysis_history,
    init_db,
    register_user,
    save_analysis_run,
)
from src.feature_engineering import build_activity_timeline, extract_reviewer_features
from src.report_generator import generate_csv_report, generate_pdf_report
from src.stacking_model import load_model_bundle, run_full_analysis, save_model_bundle


@pytest.fixture(scope="module")
def sample_raw_df() -> pd.DataFrame:
    return generate_sample_dataset(output_path=None, seed=42)


def test_validation_rejects_missing_required_columns() -> None:
    bad_df = pd.DataFrame({"reviewer_id": ["U1"], "rating": [5]})
    cleaned, quality, validation = clean_and_inspect_dataset(bad_df)
    assert not validation.is_valid
    assert "review_date" in validation.missing_required
    assert "review_text" in validation.missing_required
    assert cleaned.empty


def test_missing_values_duplicates_and_optional_helpful_votes() -> None:
    df = pd.DataFrame(
        {
            "reviewer_id": ["U1", "U1", "U2", "U3", "U4"],
            "rating": [5, 5, 10, 4, 3],  # 10 is invalid
            "review_date": ["2025-01-01", "2025-01-01", "2025-01-02", "bad-date", "2025-01-04"],
            "review_text": ["Great!", "Great!", "Ok", "Nice", ""],  # row 1 dup, row 4 empty
        }
    )
    cleaned, quality, validation = clean_and_inspect_dataset(df)
    assert validation.is_valid
    assert not validation.has_helpful_votes
    assert quality.duplicate_rows == 1
    assert quality.invalid_rating_rows == 1
    assert quality.invalid_date_rows == 1
    assert quality.empty_text_rows == 1
    assert len(cleaned) == 1
    assert float(cleaned["helpful_votes"].iloc[0]) == 0.0


def test_feature_extraction_and_unsupervised_mode(sample_raw_df: pd.DataFrame) -> None:
    unlabelled = sample_raw_df.drop(columns=["label"])
    cleaned, _, validation = clean_and_inspect_dataset(unlabelled)
    assert validation.is_valid
    assert validation.detected_label_column is None

    features = extract_reviewer_features(cleaned)
    assert len(features) == cleaned["reviewer_id"].nunique()

    bundle = run_full_analysis(features)
    assert not bundle.supervised_trained
    assert bundle.model_metrics == {}
    assert "anomaly_score_0_100" in bundle.reviewer_df.columns
    assert bundle.reviewer_df["anomaly_score_0_100"].between(0, 100).all()
    assert set(bundle.reviewer_df["final_classification"]).issubset({"Normal", "Potential Outlier"})


def test_supervised_stacking_leak_free_and_persistence(
    sample_raw_df: pd.DataFrame, tmp_path: Path
) -> None:
    cleaned, _, validation = clean_and_inspect_dataset(sample_raw_df)
    assert validation.is_valid
    assert validation.detected_label_column == "label"

    features = extract_reviewer_features(cleaned)
    bundle = run_full_analysis(features)

    assert bundle.supervised_trained
    assert bundle.train_size > 0
    assert bundle.test_size > 0
    assert bundle.train_size + bundle.test_size == len(features)

    for model_name in ["Random Forest", "SVM", "KNN", "Stacking Classifier"]:
        assert model_name in bundle.model_metrics
        assert 0.0 <= bundle.model_metrics[model_name]["accuracy"] <= 1.0

    assert bundle.confusion_mat is not None
    assert bundle.confusion_mat.shape == (2, 2)

    # Search & filter simulation
    outliers = bundle.reviewer_df[bundle.reviewer_df["final_classification"] == "Potential Outlier"]
    assert len(outliers) > 0

    # Charts generation
    timeline = build_activity_timeline(cleaned)
    assert chart_normal_vs_outlier_donut(bundle.reviewer_df).data
    assert chart_rating_distribution(bundle.reviewer_df).data
    assert chart_activity_timeline(timeline).data
    assert chart_isolation_forest_scatter(bundle.reviewer_df).data
    assert chart_anomaly_score_distribution(bundle.reviewer_df).data
    assert chart_dbscan_clusters(bundle.reviewer_df).data
    assert chart_model_comparison(bundle.model_metrics).data
    assert chart_confusion_matrix(bundle.confusion_mat).data

    # CSV & PDF report generation
    csv_bytes = generate_csv_report(bundle.reviewer_df)
    assert b"reviewer_id" in csv_bytes
    pdf_bytes = generate_pdf_report(
        dataset_name="sample.csv",
        kpis={
            "total_reviews": len(cleaned),
            "total_reviewers": len(bundle.reviewer_df),
            "normal_reviewers": int((bundle.reviewer_df["final_classification"] == "Normal").sum()),
            "potential_outliers": len(outliers),
            "outlier_percentage": 15.0,
            "model_accuracy": bundle.model_metrics["Stacking Classifier"]["accuracy"],
        },
        reviewer_df=bundle.reviewer_df,
        model_metrics=bundle.model_metrics,
        supervised_trained=True,
    )
    assert pdf_bytes.startswith(b"%PDF-")

    # Joblib save & load
    saved_path = save_model_bundle(bundle, filename="test_bundle.joblib")
    assert saved_path.exists()
    loaded = load_model_bundle(saved_path)
    assert loaded is not None
    assert loaded["supervised_trained"] is True
    saved_path.unlink(missing_ok=True)


def test_sqlite_auth_and_history(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db_file = tmp_path / "test_rg.db"
    init_db(db_file)
    assert authenticate_user("admin", "admin123", db_file) is not None
    assert authenticate_user("admin", "wrong", db_file) is None

    ok, _ = register_user("tester", "Test Analyst", "secret123", db_path=db_file)
    assert ok
    assert authenticate_user("tester", "secret123", db_file) is not None

    cleaned, _, _ = clean_and_inspect_dataset(sample_raw_df)
    features = extract_reviewer_features(cleaned)
    bundle = run_full_analysis(features)
    run_id = save_analysis_run(
        "sample.csv",
        {
            "total_reviews": len(cleaned),
            "total_reviewers": len(bundle.reviewer_df),
            "normal_reviewers": 100,
            "potential_outliers": 40,
            "outlier_percentage": 28.5,
            "supervised_trained": True,
            "model_accuracy": 0.95,
        },
        bundle.reviewer_df,
        {"note": "test"},
        db_path=db_file,
    )
    assert run_id >= 1
    hist = get_analysis_history(db_file)
    assert len(hist) == 1
    clear_analysis_history(db_file)
    assert get_analysis_history(db_file).empty
