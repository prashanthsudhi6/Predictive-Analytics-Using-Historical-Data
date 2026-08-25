"""Exploratory charts for historical sales."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def run_exploratory_analysis(data: pd.DataFrame, output_dir: Path) -> None:
    """Create the requested trend, category, product, and correlation charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(data["Date"], data["Revenue"], color="#176b87", alpha=0.7, label="Daily revenue")
    axis.set(title="Historical Revenue Trend", xlabel="Date", ylabel="Revenue")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "trend_analysis.png", dpi=150)
    plt.close(figure)

    monthly = data.set_index("Date")["Revenue"].resample("MS").sum()
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(monthly.index, monthly.values, marker="o", color="#e07a5f", label="Monthly revenue")
    axis.set(title="Monthly Revenue Analysis", xlabel="Month", ylabel="Revenue")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "monthly_revenue.png", dpi=150)
    plt.close(figure)

    category_revenue = data.groupby("Category")["Revenue"].sum().sort_values()
    figure, axis = plt.subplots(figsize=(8, 5))
    category_revenue.plot.barh(ax=axis, color="#3a7d44", label="Revenue")
    axis.set(title="Revenue by Category", xlabel="Revenue", ylabel="Category")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "category_revenue.png", dpi=150)
    plt.close(figure)

    top_products = data.groupby("Product")["Revenue"].sum().nlargest(10).sort_values()
    figure, axis = plt.subplots(figsize=(8, 5))
    top_products.plot.barh(ax=axis, color="#f2cc8f", label="Revenue")
    axis.set(title="Top Product Performance", xlabel="Revenue", ylabel="Product")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "product_performance.png", dpi=150)
    plt.close(figure)

    numeric = data.select_dtypes(include="number")
    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=axis)
    axis.set_title("Correlation Heatmap")
    figure.tight_layout()
    figure.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(figure)