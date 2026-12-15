"""FastAPI backend for the demo UI. Serves experiment results and runs the from-scratch classifiers on uploaded images / landmarks.
Run from repo root:  uvicorn api.main:app --port 8000"""
import sys, os, io, json, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image
from pr646.features import invariant_features   # noqa
from pr646 import knn, bayes, pca, lda          # noqa  (needed to unpickle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
app = FastAPI(title="CpE646 ASL fingerspelling")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_cache = {}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

def landmark_bundle():
    if "lm" not in _cache: _cache["lm"] = pickle.load(open(f"{ROOT}/models/landmark_models.pkl", "rb"))
    return _cache["lm"]

def mnist_bundle():
    if "mn" not in _cache: _cache["mn"] = pickle.load(open(f"{ROOT}/models/mnist_models.pkl", "rb"))
    return _cache["mn"]

def detector():
    if "det" not in _cache:
        from pr646.landmarks import HandDetector
        _cache["det"] = HandDetector()
    return _cache["det"]

def classify_landmarks(pts, hand):
    b = landmark_bundle(); pts = np.array(pts, float)
    if hand and hand != b["maj"]: pts = pts.copy(); pts[:, 0] *= -1
    f = (invariant_features(pts) - b["mu"]) / b["sd"]
    out = {}
    for name, m in b["models"].items():
        P = m.predict_proba(f)[0]
        cls = list(getattr(m, "classes", None) if hasattr(m, "classes") else m.classes_); o = np.argsort(P)[::-1][:3]
        out[name] = [dict(letter=str(cls[i]), p=float(P[i])) for i in o]
    return out

class LM(BaseModel):
    landmarks: list[list[float]]
    handedness: str | None = None

@app.get("/api/health")
def health(): return dict(ok=True)

@app.get("/api/results/{name}")
def results(name: str):
    if name not in ("mnist", "landmarks"): raise HTTPException(404)
    p = f"{ROOT}/results/{name}.json"
    if not os.path.exists(p): raise HTTPException(404, "run the experiments first")
    return json.load(open(p))

@app.get("/api/figures")
def figures():
    d = f"{ROOT}/results/figs"
    return sorted(os.listdir(d)) if os.path.isdir(d) else []

@app.post("/api/predict/landmarks")
def predict_landmarks(body: LM):
    if len(body.landmarks) != 21: raise HTTPException(400, "need 21 landmarks")
    return dict(predictions=classify_landmarks(body.landmarks, body.handedness))

@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...), mode: str = "landmarks"):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES: raise HTTPException(413, "image too large (max 8 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS: raise HTTPException(413, "image dimensions too large")
        img.draft("RGB", (1280, 1280))            # cheap JPEG downscale before full decode
        img = img.convert("RGB")
    except HTTPException: raise
    except Exception: raise HTTPException(400, "not a valid image")
    if mode == "pixels":
        b = mnist_bundle(); g = np.array(img.convert("L").resize((28, 28), Image.BILINEAR), float).reshape(1, -1) / 255.0
        z = b["pca"].transform(g); out = {}
        for name, m in (("kNN (PCA-60)", b["knn"]), ("Gaussian Bayes c2 (PCA-60)", b["bayes"]), ("PCA+Fisher LDA", b["lda"])):
            X = g if name == "PCA+Fisher LDA" else z
            P = m.predict_proba(X)[0]; cls = list(getattr(m, "classes", None) if hasattr(m, "classes") else m.classes_); o = np.argsort(P)[::-1][:3]
            out[name] = [dict(letter=str(cls[i]), p=float(P[i])) for i in o]
        return dict(mode=mode, detected=True, predictions=out)
    if max(img.size) > 1280: img.thumbnail((1280, 1280))
    r = detector()(np.array(img))
    if r is None: return dict(mode=mode, detected=False, predictions={})
    pts, hand = r
    return dict(mode=mode, detected=True, handedness=hand, landmarks=(pts / np.array([img.width, img.height, img.width])).tolist(),
                predictions=classify_landmarks(pts, hand))

@app.get("/api/model/hand_landmarker.task")
def task_model(): return FileResponse(f"{ROOT}/models/hand_landmarker.task")

if os.path.isdir(f"{ROOT}/results/figs"): app.mount("/api/figs", StaticFiles(directory=f"{ROOT}/results/figs"), name="figs")
if os.path.isdir(f"{ROOT}/web/dist"): app.mount("/", StaticFiles(directory=f"{ROOT}/web/dist", html=True), name="web")
