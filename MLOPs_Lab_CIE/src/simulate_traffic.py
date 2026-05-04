import requests
import pandas as pd

df = pd.read_csv("data/new_data.csv")

url = "http://127.0.0.1:8500/score"

for i, row in df.iterrows():
    data = {
        "release_angle": float(row["release_angle"]),
        "spin_rate_rpm": int(row["spin_rate_rpm"]),
        "air_density": float(row["air_density"]),
        "pitch_type_index": int(row["pitch_type_index"])
    }
    requests.post(url, json=data)

print("Traffic simulation completed!")