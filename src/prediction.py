"""Load the selected model and predict revenue for a future observation."""

from pathlib import Path

import joblib
import pandas as pd


def predict_revenue(quantity, price, discount, year, month, quarter, day_of_week,
                    model_path=Path("models/best_model.pkl")):
    """Predict revenue from the same features used during model training."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    saved = joblib.load(model_path)
    values = pd.DataFrame([{
        "Quantity": quantity, "Price": price, "Discount": discount,
        "Year": year, "Month_Number": month, "Quarter": quarter,
        "Day_of_Week": day_of_week,
    }])[saved["features"]]
    return float(saved["model"].predict(values)[0])