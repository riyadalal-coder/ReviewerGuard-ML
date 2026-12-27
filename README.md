# ReviewerGuard – Identifying Outlier Reviewers on TripAdvisor Using Isolation Forest, DBSCAN and Stacking Classifier

ReviewerGuard is a full-stack Machine Learning web application built with **Python** and **Streamlit** that analyses TripAdvisor reviewer behaviour, detects anomalous patterns using **Isolation Forest** and **DBSCAN**, and trains a leak-free **Stacking Classifier** (Random Forest + SVM + KNN with a Logistic Regression meta-classifier).

---

## Project Structure

```text
ReviewerGuard/
├── app.py                          # Main Streamlit application & auth/navigation
├── requirements.txt                # Python dependencies
├── README.md                       # Setup, dataset prep, run & testing guide
├── data/
│   ├── generate_sample_data.py     # Sample TripAdvisor dataset generator
│   └── sample_tripadvisor_reviews.csv
├── src/
│   ├── config.py                   # Constants, theme colors, default hyperparameters
│   ├── database.py                 # SQLite auth & analysis run persistence
│   ├── data_processor.py           # CSV validation, quality inspection, cleaning
│   ├── feature_engineering.py      # Reviewer-level behavioural feature extraction
│   ├── anomaly_detection.py        # Isolation Forest, DBSCAN, 0-100 score, explainability
│   ├── stacking_model.py           # Leak-free Stacking Classifier & Joblib save/load
│   ├── report_generator.py         # CSV & multi-page PDF report generation
│   └── charts.py                   # Interactive dark-navy Plotly visualizations
├── pages_ui/
│   ├── login.py                    # Login & Welcome page
│   ├── dashboard.py                # 6 KPI cards, 6 charts, recent activity table
│   ├── upload.py                   # CSV upload, validation, quality summary, analysis trigger
│   ├── reviewer_analysis.py        # Search, filter, sort, paginate, & detail investigation
│   ├── anomaly_page.py             # Isolation Forest & DBSCAN deep-dive + comparison
│   ├── stacking_page.py            # Stacking architecture, metrics, confusion matrix
│   ├── reports_page.py             # CSV/PDF downloads & SQLite run history
│   ├── settings_page.py            # Hyperparameters, Joblib save/load, DB maintenance
│   └── about_page.py               # Methodology & ethical interpretation
└── tests/
    └── test_reviewerguard.py       # Automated pytest verification suite
```

---

## Dataset Preparation Instructions

Prepare a CSV file with the following columns:

- **Required columns:**
  - `reviewer_id` (string/ID)
  - `rating` (numeric, 1 to 5)
  - `review_date` (parseable date, e.g. `2025-02-14`)
  - `review_text` (non-empty review text)
- **Optional columns:**
  - `helpful_votes` (numeric; defaults to `0` if omitted)
  - `label` or `is_outlier` (`0` = Normal, `1` = Potential Outlier; enables supervised Stacking Classifier training and held-out test evaluation)

If no label column is provided, ReviewerGuard runs unsupervised **Isolation Forest** and **DBSCAN** and clearly informs the user instead of fabricating supervised accuracy metrics.

---

## How to Run the Application

1. Create/activate a Python 3.10+ environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Regenerate the sample dataset:
   ```bash
   python data/generate_sample_data.py
   ```
3. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
4. Sign in using the demo credentials (`admin` / `admin123`) or click **Quick Demo Sign In**, then navigate to **Upload Dataset** to upload your CSV or load the sample dataset.

---

## How to Run Tests

Run the automated test suite with `pytest`:

```bash
pytest -v
```
