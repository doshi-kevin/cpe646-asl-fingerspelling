#!/usr/bin/env bash
# Reproduce every number and figure in the report. Run from repo root with the venv active (see README.md).
set -e
python experiments/00_download_mnist.py      # needs data/mnist_{train,test}.parquet + data/mnist_samples.json
python experiments/01_extract_landmarks.py   # needs data/asl_photos.parquet + models/hand_landmarker.task (slow: ~10 min)
python experiments/02_mnist.py
python experiments/03_landmarks.py
