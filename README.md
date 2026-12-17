# Proyek Akhir MSML: Breast Cancer

Gunakan Python 3.12. Semua perintah dijalankan dari folder utama proyek.

## 0. Persiapan
    python -m venv .venv
    .venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
    python setup_identitas.py "Nama-Kamu" user_dicoding user_dagshub nama_repo_dagshub user_dockerhub
    pip install -r Membangun_model/requirements.txt -r "Monitoring dan Logging/requirements.txt" jupyter seaborn

## 1. Eksperimen
Cocokkan notebook dengan Template Eksperimen MSML resmi, lalu Run All.
Push ISI folder Eksperimen_SML_* sebagai root repository GitHub (publik).
Aktifkan Settings > Actions > General > Workflow permissions > Read and write.

## 2. Model
Terminal 1:  mlflow ui --port 5000
Terminal 2:
    python Membangun_model/modelling.py
    python Membangun_model/modelling_tuning.py

DagsHub (PowerShell), lalu jalankan modelling_tuning.py lagi:
    $env:MLFLOW_TRACKING_URI="https://dagshub.com/<user>/<repo>.mlflow"
    $env:MLFLOW_TRACKING_USERNAME="<user>"
    $env:MLFLOW_TRACKING_PASSWORD="<token>"

Simpan screenshoot_dashboard.jpg dan screenshoot_artifak.jpg di Membangun_model.

## 3. CI
Push ISI folder Workflow-CI sebagai repository baru. Tambahkan secrets
DOCKERHUB_USERNAME dan DOCKERHUB_TOKEN, aktifkan Read and write permissions,
lalu Actions > CI Retraining Model > Run workflow.

## 4. Monitoring
Terminal A (serving, pilih salah satu):
    docker run -p 5002:8080 <user_dockerhub>/breast-cancer-model:latest
    atau: mlflow run Workflow-CI/MLProject --env-manager=local
          mlflow models serve -m runs:/<RUN_ID>/model --port 5002 --env-manager local
          (hapus dulu env var DagsHub; set MLFLOW_TRACKING_URI ke server yang dipakai)
Terminal B:  python "Monitoring dan Logging/3.prometheus_exporter.py"
Terminal C:  prometheus --config.file="Monitoring dan Logging/2.prometheus.yml"
Terminal D:  python "Monitoring dan Logging/7.inference.py"

Grafana (http://localhost:3000):
1. Connections > Data sources > Prometheus, URL http://localhost:9090
2. Dashboards > New > Import > grafana/dashboard.json (15 panel)

Alert (Alerting > Alert rules > New), evaluasi 10s, pending 0s:
| Nama         | Query                    | Kondisi    | Cara memicu                  |
|--------------|--------------------------|------------|------------------------------|
| Model Down   | model_up                 | IS BELOW 1 | matikan model server         |
| Traffic Aktif| rate(http_requests_total[1m]) | IS ABOVE 0 | jalankan inference.py   |
| RAM Tinggi   | system_ram_usage         | IS ABOVE 50| turunkan batas bila perlu    |

Notifikasi: buat Contact point (mis. Discord/Telegram webhook, atau email jika SMTP
sudah dikonfigurasi), pilih di tiap rule, tekan Test, lalu screenshot pesannya.
