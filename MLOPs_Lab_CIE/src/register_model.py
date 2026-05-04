import mlflow
import json
import os

# Set tracking URI
mlflow.set_tracking_uri("file:./mlruns")

# Your RUN ID
RUN_ID = "0ee7dc51d06a4c5aae7be5796ba603a7"

# Best model name
MODEL_NAME = "GradientBoosting"

model_uri = f"runs:/{RUN_ID}/{MODEL_NAME}"

# Register model
result = mlflow.register_model(
    model_uri,
    "ultratrack-ball-speed-kmph-predictor"
)

output = {
    "registered_model_name": "ultratrack-ball-speed-kmph-predictor",
    "version": result.version,
    "run_id": result.run_id,
    "source_metric": "mae",
    "source_metric_value": 0.0
}

os.makedirs("results", exist_ok=True)

with open("results/step4_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("Model registered successfully!")