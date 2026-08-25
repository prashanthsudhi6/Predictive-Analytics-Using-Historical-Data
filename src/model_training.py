"""Time-aware regression training and evaluation."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURE_COLUMNS = ["Quantity", "Price", "Discount", "Year", "Month_Number", "Quarter", "Day_of_Week"]


def train_and_evaluate(data: pd.DataFrame, output_dir: Path, model_path: Path):
    """Train three regressors using earlier rows and test on later rows."""
    features = data[FEATURE_COLUMNS]
    target = data["Revenue"]
    split_index = int(len(data) * 0.8)
    x_train, x_test = features.iloc[:split_index], features.iloc[split_index:]
    y_train, y_test = target.iloc[:split_index], target.iloc[split_index:]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    }
    predictions = {}
    metrics = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        predictions[name] = predicted
        mse = mean_squared_error(y_test, predicted)
        metrics.append({"Model": name, "MAE": mean_absolute_error(y_test, predicted),
                        "MSE": mse, "RMSE": mse ** 0.5, "R2 Score": r2_score(y_test, predicted)})

    results = pd.DataFrame(metrics).sort_values(["RMSE", "R2 Score"], ascending=[True, False])
    best_name = results.iloc[0]["Model"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": models[best_name], "features": FEATURE_COLUMNS}, model_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_string(output_dir / "model_metrics.txt", index=False)

    return results, predictions, y_test, best_name