"""Application constants, theme palette, and default ML hyperparameters."""

from pathlib import Path

APP_TITLE = "ReviewerGuard"
APP_SUBTITLE = "Identifying Outlier Reviewers on TripAdvisor"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = DATA_DIR / "reviewerguard.db"
SAMPLE_DATA_PATH = DATA_DIR / "sample_tripadvisor_reviews.csv"

REQUIRED_COLUMNS = ["reviewer_id", "rating", "review_date", "review_text"]
OPTIONAL_COLUMNS = ["helpful_votes"]
LABEL_COLUMN_CANDIDATES = [
    "label",
    "is_outlier",
    "outlier_label",
    "target",
    "class",
    "anomaly_label",
]

FEATURE_COLUMNS = [
    "total_reviews",
    "avg_rating",
    "rating_std",
    "min_rating",
    "max_rating",
    "extreme_rating_ratio",
    "avg_review_length",
    "std_review_length",
    "review_frequency_per_day",
    "active_days",
    "avg_helpful_votes",
]

ANOMALY_FEATURE_COLUMNS = [
    "if_anomaly_score",
    "if_is_outlier",
    "dbscan_cluster",
    "dbscan_is_noise",
]

DEFAULT_CONFIG = {
    "if_contamination": 0.10,
    "if_n_estimators": 200,
    "dbscan_eps": 1.6,
    "dbscan_min_samples": 4,
    "test_size": 0.25,
    "cv_folds": 5,
    "random_state": 42,
}

THEME = {
    "bg_primary": "#070B14",
    "bg_secondary": "#0F172A",
    "bg_card": "#131C31",
    "bg_card_hover": "#192540",
    "border": "#1E293B",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#06B6D4",
    "accent_indigo": "#6366F1",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}
