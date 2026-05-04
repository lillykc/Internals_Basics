import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import json
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ✅ FIX: set MLflow tracking to local folder (avoids path issues)
mlflow.set_tracking_uri("file:./mlruns")

# Create folders if not exist
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("ball_speed_kmph", axis=1)
y = df["ball_speed_kmph"]

# Train-test split (as required)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set experiment name
mlflow.set_experiment("ultratrack-ball-speed-kmph")

results = []

def evaluate(model, name):
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
       
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

        # Log params and metrics
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })

        # Tag
        mlflow.set_tag("priority", "high")

        # Log model
        mlflow.sklearn.log_model(model, name)

        results.append({
            "name": name,
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
            "mape": float(mape)
        })

# Train both models
evaluate(LinearRegression(), "LinearRegression")
evaluate(GradientBoostingRegressor(random_state=42), "GradientBoosting")

# Select best model based on MAE
best = min(results, key=lambda x: x["mae"])

# Retrain best model
if best["name"] == "LinearRegression":
    best_model = LinearRegression()
else:
    best_model = GradientBoostingRegressor(random_state=42)

best_model.fit(X_train, y_train)

# Save model
joblib.dump(best_model, "models/best_model.pkl")

# Save JSON output
output = {
    "experiment_name": "ultratrack-ball-speed-kmph",
    "models": results,
    "best_model": best["name"],
    "best_metric_name": "mae",
    "best_metric_value": best["mae"]
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Training completed successfully!")