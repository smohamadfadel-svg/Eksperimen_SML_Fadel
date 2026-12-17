"""Gateway inference + Prometheus exporter.

Client -> exporter (:8000/predict) -> model server (:5002/invocations)
"""
import os
import time

import psutil
import requests
from flask import Flask, Response, jsonify, request
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)

MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:5002")
app = Flask(__name__)

REQUESTS = Counter("http_requests_total", "Total request prediksi")
SUCCESS = Counter("http_requests_success_total", "Request berhasil")
FAILED = Counter("http_requests_failed_total", "Request gagal")
LATENCY = Histogram("http_request_duration_seconds", "Latensi request prediksi")
IN_PROGRESS = Gauge("http_requests_in_progress", "Request yang sedang diproses")
PAYLOAD = Histogram("request_payload_bytes", "Ukuran payload",
                    buckets=(500, 1000, 5000, 10000, 50000, 100000))
ROWS = Counter("model_input_rows_total", "Jumlah baris data yang diprediksi")
PREDICTIONS = Counter("model_predictions_total", "Jumlah prediksi per kelas", ["label"])
MODEL_UP = Gauge("model_up", "1 jika model server aktif")
CPU = Gauge("system_cpu_usage", "Pemakaian CPU (%)")
RAM = Gauge("system_ram_usage", "Pemakaian RAM (%)")
DISK = Gauge("system_disk_usage", "Pemakaian disk (%)")
NET_SENT = Gauge("system_network_sent_bytes", "Total byte terkirim")
NET_RECV = Gauge("system_network_received_bytes", "Total byte diterima")

for label in ("malignant", "benign"):
    PREDICTIONS.labels(label)


@app.post("/predict")
def predict():
    REQUESTS.inc()
    PAYLOAD.observe(len(request.get_data()))
    start = time.perf_counter()
    with IN_PROGRESS.track_inprogress():
        try:
            response = requests.post(f"{MODEL_URL}/invocations", data=request.get_data(),
                                     headers={"Content-Type": "application/json"}, timeout=10)
            response.raise_for_status()
            predictions = response.json()["predictions"]
        except (requests.RequestException, ValueError, KeyError) as error:
            FAILED.inc()
            return jsonify(error=str(error)), 502
        finally:
            LATENCY.observe(time.perf_counter() - start)

    SUCCESS.inc()
    ROWS.inc(len(predictions))
    for value in predictions:
        PREDICTIONS.labels("benign" if value == 1 else "malignant").inc()
    return jsonify(predictions=predictions)


@app.get("/metrics")
def metrics():
    CPU.set(psutil.cpu_percent(interval=None))
    RAM.set(psutil.virtual_memory().percent)
    DISK.set(psutil.disk_usage(os.path.abspath(os.sep)).percent)
    net = psutil.net_io_counters()
    NET_SENT.set(net.bytes_sent)
    NET_RECV.set(net.bytes_recv)
    try:
        MODEL_UP.set(1 if requests.get(f"{MODEL_URL}/ping", timeout=2).ok else 0)
    except requests.RequestException:
        MODEL_UP.set(0)
    return Response(generate_latest(), content_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, threaded=True)
