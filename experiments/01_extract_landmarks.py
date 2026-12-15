"""Run MediaPipe on the ASL photo set (J,Z removed) -> data/landmarks.npz. Run from repo root."""
import io, sys, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, "src")
from pr646.landmarks import HandDetector
df = pd.read_parquet("data/asl_photos.parquet")
names = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
det = HandDetector()
L, y, idx, hand = [], [], [], []
for i, (im, lab) in enumerate(zip(df.image, df.label)):
    if names[lab] in "JZ": continue
    rgb = np.array(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
    r = det(rgb)
    if r is None: continue
    L.append(r[0]); hand.append(r[1]); y.append(names[lab]); idx.append(i)
    if i % 1000 == 0: print(i, len(L), flush=True)
n_total = sum(names[l] not in "JZ" for l in df.label)
np.savez_compressed("data/landmarks.npz", L=np.stack(L), y=np.array(y), idx=np.array(idx), hand=np.array(hand))
print("detected", len(L), "of", n_total)
