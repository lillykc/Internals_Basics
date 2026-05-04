import requests

data = {
    "release_angle": 21.1,
    "spin_rate_rpm": 1335,
    "air_density": 1.2,
    "pitch_type_index": 3
}

res = requests.post("http://127.0.0.1:8500/score", json=data)
print(res.json())