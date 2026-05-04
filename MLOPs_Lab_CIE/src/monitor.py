import pandas as pd
import json
import os

# Load training data
train = pd.read_csv("data/training_data.csv")

# Load logs
logs = []
with open("logs/predictions.jsonl", "r") as f:
    for line in f:
        logs.append(json.loads(line))

# Convert logs to DataFrame
live_df = pd.DataFrame([l["input"] for l in logs])

alerts = []

def check(feature, threshold):
    train_mean = train[feature].mean()
    live_mean = live_df[feature].mean()
    shift = abs(live_mean - train_mean)

    status = "ALERT" if shift > threshold else "OK"

    alerts.append({
        "feature": feature,
        "train_mean": float(train_mean),
        "live_mean": float(live_mean),
        "shift": float(shift),
        "threshold": threshold,
        "status": status
    })

# Thresholds given in question
check("release_angle", 8.34)
check("spin_rate_rpm", 747.8)

# Final output
output = {
    "total_predictions": len(logs),
    "mean_prediction": float(pd.Series([l["prediction"] for l in logs]).mean()),
    "drift_detected": any(a["status"] == "ALERT" for a in alerts),
    "alerts": alerts
}

# Save JSON
os.makedirs("results", exist_ok=True)
with open("results/step3_s5.json", "w") as f:
    json.dump(output, f, indent=4)

print("Monitoring completed!")