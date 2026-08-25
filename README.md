# Predictive Analytics Using Historical Data

## Project Overview

This project cleans historical sales records, explores revenue trends, trains regression models, compares their performance, and saves the best model for future revenue prediction.

## Objectives

- Analyze historical data and identify trends
- Clean and preprocess sales data
- Build and compare predictive models
- Forecast future revenue

## Features

- Deterministic 720-row sample dataset generated when no CSV exists
- Validation, missing-value handling, duplicate removal, outlier-safe value clipping, and date features
- Time-ordered 80/20 train/test split with no random shuffling
- Revenue trend, monthly, category, product, heatmap, and model-performance charts
- Joblib model persistence and a simple prediction function

## Technologies Used

Python 3.10+, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, and Jupyter Notebook.

## Project Structure

```text
Predictive-Analytics-Using-Historical-Data/
├── data/raw/historical_data.csv
├── data/processed/cleaned_data.csv
├── notebooks/predictive_analytics.ipynb
├── src/{data_preprocessing,exploratory_analysis,model_training,prediction}.py
├── models/best_model.pkl
├── outputs/
├── main.py
├── requirements.txt
└── README.md
```

## Dataset

`Date` is the sale date; `Product` and `Category` identify the item; `Quantity`, `Price`, and `Discount` describe the sale; and `Revenue` is calculated as `Quantity * Price * (1 - Discount)`. The preprocessing module adds `Year`, `Month`, `Month_Number`, `Quarter`, `Day`, and `Day_of_Week`.

## Machine Learning Models

- **Linear Regression:** an interpretable linear baseline.
- **Random Forest Regression:** an ensemble of decision trees that captures nonlinear relationships.
- **Gradient Boosting Regression:** sequential trees that improve errors from earlier trees.

## Evaluation Metrics

- **MAE:** average absolute prediction error.
- **MSE:** average squared prediction error.
- **RMSE:** square root of MSE, in revenue units.
- **R² Score:** proportion of target variance explained by the model.

## How to Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

To run the notebook:

```powershell
jupyter notebook notebooks/predictive_analytics.ipynb
```

Replace `data/raw/historical_data.csv` with a CSV containing the seven required input columns to use real data.

## Results

The verified sample run selected **Gradient Boosting Regressor**, with RMSE approximately **247.21** and R² approximately **0.9927**. Results are written to `outputs/model_metrics.txt` and will vary with replacement data.

## Future Improvements

Time-series models such as ARIMA or Prophet, hyperparameter tuning, more historical data, a Streamlit dashboard, real-time prediction, and cloud deployment.

## Author

Prashanth

## GitHub Setup

```powershell
git init
git add .
git commit -m "Create predictive analytics project"
git branch -M main
git remote add origin https://github.com/<username>/Predictive-Analytics-Using-Historical-Data.git
git push -u origin main
```