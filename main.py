"""Run the complete predictive analytics workflow."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_preprocessing import clean_data, display_dataset_info, load_data, save_cleaned_data
from src.exploratory_analysis import run_exploratory_analysis
from src.model_training import train_and_evaluate

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "raw" / "historical_data.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "models" / "best_model.pkl"


def generate_sample_data(file_path: Path, records: int = 720) -> None:
    """Create realistic daily sales data only when no input CSV exists."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=records, freq="D")
    products = ["Laptop", "Monitor", "Keyboard", "Headphones", "Webcam", "Tablet"]
    categories = {"Laptop": "Computers", "Monitor": "Computers", "Keyboard": "Accessories",
                  "Headphones": "Accessories", "Webcam": "Accessories", "Tablet": "Mobile"}
    product = rng.choice(products, records)
    quantity = rng.integers(1, 16, records)
    price = np.array([{"Laptop": 950, "Monitor": 280, "Keyboard": 75, "Headphones": 120,
                       "Webcam": 90, "Tablet": 420}[item] for item in product])
    price = price * rng.uniform(0.9, 1.1, records)
    discount = rng.choice([0, 0.05, 0.10, 0.15], records, p=[0.35, 0.35, 0.2, 0.1])
    revenue = quantity * price * (1 - discount)
    result = pd.DataFrame({"Date": dates, "Product": product,
                           "Category": [categories[item] for item in product],
                           "Quantity": quantity, "Price": price.round(2),
                           "Discount": discount, "Revenue": revenue.round(2)})
    file_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(file_path, index=False)


def save_performance_charts(results, predictions, actual, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    best_name = results.iloc[0]["Model"]
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(actual.index, actual.values, label="Actual revenue", color="#264653")
    axis.plot(actual.index, predictions[best_name], label=f"{best_name} prediction", color="#e76f51")
    axis.set(title="Actual vs Predicted Revenue", xlabel="Test observation", ylabel="Revenue")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(results["Model"], results["RMSE"], color=["#2a9d8f", "#e9c46a", "#f4a261"])
    axis.set(title="Model Comparison", ylabel="RMSE")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(figure)


def main():
    print("[1/6] Loading dataset...")
    if not RAW_PATH.exists():
        generate_sample_data(RAW_PATH)
    data = load_data(RAW_PATH)
    display_dataset_info(data)
    print("[2/6] Cleaning data...")
    cleaned = clean_data(data)
    save_cleaned_data(cleaned, PROCESSED_PATH)
    print("[3/6] Performing exploratory analysis...")
    run_exploratory_analysis(cleaned, OUTPUT_DIR)
    print("[4/6] Training models...")
    results, predictions, actual, best_name = train_and_evaluate(cleaned, OUTPUT_DIR, MODEL_PATH)
    print("[5/6] Evaluating models...")
    save_performance_charts(results, predictions, actual, OUTPUT_DIR)
    print("[6/6] Saving best model...")
    best = results.iloc[0]
    print(f"\nBest Model: {best_name}\nRMSE: {best['RMSE']:.2f}\nR2 Score: {best['R2 Score']:.4f}")
    print(f"\nGenerated files are in: {OUTPUT_DIR}")
    print(f"Cleaned data: {PROCESSED_PATH}\nSaved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()