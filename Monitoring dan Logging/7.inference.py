"""Kirim request prediksi berulang ke exporter. Hentikan dengan Ctrl+C."""
import argparse
import random
import time
from pathlib import Path

import pandas as pd
import requests

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "Membangun_model" / \
    "breast_cancer_preprocessing" / "test.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--count", type=int, default=0, help="0 = tanpa batas")
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    features = pd.read_csv(args.data).drop(columns="target")
    sent = 0
    while args.count == 0 or sent < args.count:
        sample = features.sample(random.randint(1, 5))
        payload = {"dataframe_split": sample.to_dict(orient="split")}
        try:
            response = requests.post(args.url, json=payload, timeout=15)
            print(response.status_code, response.json())
        except requests.RequestException as error:
            print("Request gagal:", error)
        sent += 1
        time.sleep(args.delay)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Dihentikan.")
