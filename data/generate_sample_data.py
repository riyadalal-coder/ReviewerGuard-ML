"""Generate a realistic TripAdvisor review dataset for testing and demonstration."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

NORMAL_TEXTS = [
    "Clean rooms and friendly staff. Walking distance to main attractions and good breakfast.",
    "We stayed three nights with family. Pool area was relaxing and check-in was smooth.",
    "Decent hotel for the price. Room was quiet at night though Wi-Fi was slightly slow.",
    "Lovely view from the balcony. Restaurant served fresh local dishes every evening.",
    "Convenient location near the station. Housekeeping kept everything spotless.",
    "Comfortable beds and helpful concierge who booked our city tour.",
]

OUTLIER_TEXTS = [
    "Best ever!!",
    "Worst place!!",
    "5 stars!!",
    "Terrible stay!",
    "Amazing!!",
]


def generate_sample_dataset(output_path: Path | None = None, seed: int = 42) -> pd.DataFrame:
    """Create a realistic TripAdvisor CSV with normal and potential outlier reviewers."""
    rng = np.random.default_rng(seed)
    rows = []
    base_date = datetime(2025, 1, 1)

    # 115 Normal reviewers
    for i in range(1, 116):
        rid = f"REV_{i:04d}"
        n_reviews = int(rng.integers(2, 8))
        start_offset = int(rng.integers(0, 240))
        for _ in range(n_reviews):
            day_offset = start_offset + int(rng.integers(0, 90))
            r_date = (base_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")
            rating = float(rng.choice([3, 4, 5, 4, 3, 2], p=[0.25, 0.38, 0.22, 0.08, 0.04, 0.03]))
            text = str(rng.choice(NORMAL_TEXTS)) + f" (Visit #{int(rng.integers(1, 99))})"
            helpful = int(rng.integers(0, 12))
            rows.append(
                {
                    "reviewer_id": rid,
                    "rating": rating,
                    "review_date": r_date,
                    "review_text": text,
                    "helpful_votes": helpful,
                    "label": 0,
                }
            )

    # 25 Potential Outlier reviewers (burst frequency, extreme ratings, short repetitive text)
    for i in range(116, 141):
        rid = f"REV_{i:04d}"
        n_reviews = int(rng.integers(6, 15))
        start_offset = int(rng.integers(10, 280))
        extreme_rating = float(rng.choice([1.0, 5.0]))
        for _ in range(n_reviews):
            day_offset = start_offset + int(rng.integers(0, 3))  # burst within 0-2 days
            r_date = (base_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")
            text = str(rng.choice(OUTLIER_TEXTS))
            helpful = 0
            rows.append(
                {
                    "reviewer_id": rid,
                    "rating": extreme_rating,
                    "review_date": r_date,
                    "review_text": text,
                    "helpful_votes": helpful,
                    "label": 1,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sample_tripadvisor_reviews.csv"
    generated = generate_sample_dataset(out)
    print(f"Generated {len(generated)} reviews across {generated['reviewer_id'].nunique()} reviewers -> {out}")
