# CpE 646 - Real-Time ASL Fingerspelling Recognition

**Team (2 members):**
1. Kevin Doshi
2. Sanjavan Ghodasara

**GitHub repository:** https://github.com/doshi-kevin/cpe646-asl-fingerspelling (private; add the grader as a collaborator or switch to public if required)

Kevin Doshi, Sanjavan Ghodasara. The graded deliverables are `report/report.pdf` (built from `report/report.tex`) and this source code. No data, libraries or executables are included.

## Layout
```
src/pr646/      from-scratch NumPy code: knn.py bayes.py pca.py lda.py (kNN, Gaussian Bayes cases 1-3, PCA, Fisher LDA),
                features.py (invariant landmark features), smoothing.py, landmarks.py (MediaPipe wrapper), eval.py, data.py
experiments/    00-03 scripts that produce every number/figure in the report (results/*.json, results/figs/*.png)
api/main.py     FastAPI backend for the demo
web/            React + Vite + Tailwind + shadcn/ui front end (results explorer, photo upload, live webcam)
report/         report.tex
run_all.sh      runs experiments 00-03
```
sklearn is used **only** for the SVM / MLP baselines. kNN, Gaussian Bayes and PCA+LDA use only NumPy (`eigh`, `eig`, `inv`).

## Setup (Python 3.12 + Node >= 18)
```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt        # Windows; use .venv/bin/pip on Linux/macOS
```

## Data (not included - download yourself into `data/`)
| File | Source |
|---|---|
| `data/mnist_train.parquet`, `data/mnist_test.parquet` | `https://huggingface.co/datasets/Voxel51/American-Sign-Language-MNIST/resolve/refs%2Fconvert%2Fparquet/default/{train,test}/0000.parquet` (mirror of Kaggle Sign Language MNIST) |
| `data/mnist_samples.json` | `.../Voxel51/American-Sign-Language-MNIST/resolve/main/samples.json` (letter labels) |
| `data/asl_photos.parquet` | `https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03/resolve/main/data/train-00000-of-00001.parquet` |
| `models/hand_landmarker.task` | `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` |

## Reproduce the results (seed 646)
```
bash run_all.sh      # 00 build pixel npz, 01 MediaPipe landmarks (~10 min), 02 pixel experiments, 03 landmark experiments
```
Outputs: `results/mnist.json`, `results/landmarks.json`, `results/figs/*.png`, and `models/*.pkl` used by the demo.

## Run the demo
```
cd web && npm install && npm run build && cd ..
.venv/Scripts/python -m uvicorn api.main:app --port 8000      # then open http://localhost:8000
```
For front-end development: `cd web && npm run dev` (proxies `/api` to port 8000). The webcam page needs camera permission.

## Report
`cd report && pdflatex report.tex` (the four figures it uses are in `report/figs`; all figures are in `results/figs`).

## Third-party material
MediaPipe Hand Landmarker (Google, model file above); scikit-learn SVC/MLPClassifier (baselines); shadcn/ui components generated into `web/src/components/ui` by the shadcn CLI. Datasets are public mirrors on Hugging Face (see table).



