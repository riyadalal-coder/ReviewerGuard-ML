"""Downloadable CSV and multi-page PDF report generation."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def generate_csv_report(reviewer_df: pd.DataFrame) -> bytes:
    """Export reviewer-level analysis results as UTF-8 CSV bytes."""
    export_cols = [
        "reviewer_id",
        "total_reviews",
        "avg_rating",
        "rating_std",
        "review_frequency_per_day",
        "avg_review_length",
        "avg_helpful_votes",
        "if_anomaly_score",
        "if_result",
        "dbscan_cluster",
        "dbscan_result",
        "anomaly_score_0_100",
        "final_classification",
        "outlier_probability",
        "prediction_source",
        "explanation",
    ]
    available = [c for c in export_cols if c in reviewer_df.columns]
    return reviewer_df[available].to_csv(index=False).encode("utf-8")


def generate_pdf_report(
    dataset_name: str,
    kpis: dict[str, Any],
    reviewer_df: pd.DataFrame,
    model_metrics: dict[str, dict[str, float]] | None = None,
    supervised_trained: bool = False,
) -> bytes:
    """Generate a multi-page PDF summary report using Matplotlib PdfPages."""
    buffer = io.BytesIO()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    with PdfPages(buffer) as pdf:
        # --- Page 1: Executive Summary & KPIs ---
        fig = plt.figure(figsize=(8.5, 11), facecolor="#0F172A")
        ax = fig.add_axes([0.08, 0.08, 0.84, 0.84], facecolor="#0F172A")
        ax.axis("off")

        ax.text(
            0.0, 0.96, "ReviewerGuard — Outlier Reviewer Analysis Report",
            fontsize=18, fontweight="bold", color="#38BDF8", transform=ax.transAxes,
        )
        ax.text(
            0.0, 0.92,
            f"Dataset: {dataset_name}   |   Generated: {now_str}",
            fontsize=10, color="#94A3B8", transform=ax.transAxes,
        )
        ax.plot([0, 1], [0.90, 0.90], color="#1E293B", lw=1.5, transform=ax.transAxes)

        kpi_lines = [
            ("Total Reviews Analysed", f"{kpis.get('total_reviews', 0):,}"),
            ("Total Unique Reviewers", f"{kpis.get('total_reviewers', 0):,}"),
            ("Normal Reviewers", f"{kpis.get('normal_reviewers', 0):,}"),
            ("Potential Outlier Reviewers (Requires Investigation)", f"{kpis.get('potential_outliers', 0):,}"),
            ("Outlier Percentage", f"{kpis.get('outlier_percentage', 0.0):.2f}%"),
            (
                "Stacking Classifier Accuracy",
                f"{kpis['model_accuracy'] * 100:.2f}%"
                if supervised_trained and kpis.get("model_accuracy") is not None
                else "N/A (Unsupervised Mode)",
            ),
        ]

        y_pos = 0.83
        ax.text(
            0.0, y_pos, "Executive Summary",
            fontsize=13, fontweight="bold", color="#F8FAFC", transform=ax.transAxes,
        )
        y_pos -= 0.05
        for label, val in kpi_lines:
            ax.text(0.02, y_pos, label, fontsize=10.5, color="#CBD5E1", transform=ax.transAxes)
            ax.text(0.98, y_pos, val, fontsize=10.5, fontweight="bold", color="#38BDF8", ha="right", transform=ax.transAxes)
            y_pos -= 0.042

        # Model Comparison Section if supervised trained
        y_pos -= 0.04
        ax.text(
            0.0, y_pos, "Model Evaluation Summary (Held-Out Test Set)",
            fontsize=13, fontweight="bold", color="#F8FAFC", transform=ax.transAxes,
        )
        y_pos -= 0.045
        if supervised_trained and model_metrics:
            header = f"{'Model':<24} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}"
            ax.text(0.02, y_pos, header, fontsize=9.5, family="monospace", fontweight="bold", color="#38BDF8", transform=ax.transAxes)
            y_pos -= 0.032
            for name, m in model_metrics.items():
                line = (
                    f"{name:<24} "
                    f"{m['accuracy']*100:>9.2f}% "
                    f"{m['precision']*100:>9.2f}% "
                    f"{m['recall']*100:>9.2f}% "
                    f"{m['f1_score']*100:>9.2f}%"
                )
                ax.text(0.02, y_pos, line, fontsize=9.5, family="monospace", color="#E2E8F0", transform=ax.transAxes)
                y_pos -= 0.030
        else:
            ax.text(
                0.02, y_pos,
                "Supervised Stacking Classifier was not trained because labelled ground-truth data\n"
                "was unavailable or insufficient. Results reflect Isolation Forest & DBSCAN.",
                fontsize=9.5, color="#FBBF24", transform=ax.transAxes,
            )

        ax.text(
            0.0, 0.03,
            "Note: An anomaly score or Potential Outlier flag indicates unusual statistical behaviour "
            "requiring human investigation, not confirmed fraud.",
            fontsize=8.5, style="italic", color="#94A3B8", transform=ax.transAxes,
        )
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        # --- Page 2: Visual Charts ---
        fig2, axes = plt.subplots(1, 2, figsize=(8.5, 4.5), facecolor="#0F172A")
        fig2.subplots_adjust(wspace=0.32, top=0.82, bottom=0.16, left=0.09, right=0.95)

        counts = reviewer_df["final_classification"].value_counts()
        axes[0].set_facecolor("#131C31")
        axes[0].bar(counts.index, counts.values, color=["#10B981" if k == "Normal" else "#EF4444" for k in counts.index])
        axes[0].set_title("Normal vs Potential Outliers", color="#F8FAFC", fontsize=11, fontweight="bold")
        axes[0].tick_params(colors="#CBD5E1", labelsize=9)
        for spine in axes[0].spines.values():
            spine.set_color("#334155")

        axes[1].set_facecolor("#131C31")
        axes[1].hist(reviewer_df["anomaly_score_0_100"], bins=20, color="#3B82F6", edgecolor="#0F172A")
        axes[1].set_title("0-100 Anomaly Score Distribution", color="#F8FAFC", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Behavioural Anomaly Score", color="#CBD5E1", fontsize=9)
        axes[1].tick_params(colors="#CBD5E1", labelsize=9)
        for spine in axes[1].spines.values():
            spine.set_color("#334155")

        fig2.suptitle("ReviewerGuard Visual Analytics", color="#38BDF8", fontsize=13, fontweight="bold")
        pdf.savefig(fig2, facecolor=fig2.get_facecolor())
        plt.close(fig2)

        # --- Page 3: Top Flagged Reviewers ---
        outliers = reviewer_df.sort_values("anomaly_score_0_100", ascending=False).head(15)
        fig3 = plt.figure(figsize=(8.5, 11), facecolor="#0F172A")
        ax3 = fig3.add_axes([0.06, 0.06, 0.88, 0.88], facecolor="#0F172A")
        ax3.axis("off")
        ax3.text(
            0.0, 0.96, "Top 15 Reviewers by Behavioural Anomaly Score",
            fontsize=14, fontweight="bold", color="#38BDF8", transform=ax3.transAxes,
        )
        y = 0.90
        hdr = f"{'Reviewer ID':<16} {'Reviews':>7} {'Avg★':>6} {'Score':>7} {'Status':<18}"
        ax3.text(0.0, y, hdr, fontsize=9, family="monospace", fontweight="bold", color="#38BDF8", transform=ax3.transAxes)
        y -= 0.025
        for _, r in outliers.iterrows():
            rid = str(r["reviewer_id"])[:15]
            line = (
                f"{rid:<16} {int(r['total_reviews']):>7} "
                f"{r['avg_rating']:>6.2f} {r['anomaly_score_0_100']:>7.1f} "
                f"{str(r['final_classification']):<18}"
            )
            ax3.text(0.0, y, line, fontsize=8.5, family="monospace", color="#E2E8F0", transform=ax3.transAxes)
            y -= 0.022
            expl = str(r["explanation"])[:105]
            ax3.text(0.02, y, f"Reason: {expl}", fontsize=7.5, color="#94A3B8", transform=ax3.transAxes)
            y -= 0.028
            if y < 0.06:
                break

        pdf.savefig(fig3, facecolor=fig3.get_facecolor())
        plt.close(fig3)

    buffer.seek(0)
    return buffer.getvalue()
