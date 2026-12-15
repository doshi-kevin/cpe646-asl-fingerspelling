"""Tier 2: MediaPipe landmarks -> invariant features. Classifier comparison, feature ablation, rotation robustness."""
import sys, json, pickle; sys.path.insert(0, "experiments")
from suite import *
from pr646.data import load_landmarks, stratified_split, standardize_fit
from pr646.features import invariant_features, raw_features, centered_scaled_features, rotate_inplane
from pr646.knn import KNN
from pr646.bayes import GaussianBayes
from pr646.pca import PCA
from pr646.lda import FisherLDA, PCALDA
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

L, y, hand = load_landmarks()
# Mirror left-hand detections so every sample looks like the same hand (MediaPipe's label is for a mirrored image;
# we only need consistency: flip x of the minority label).
maj = "Left" if (hand == "Left").sum() >= (hand == "Right").sum() else "Right"
flip = hand != maj; L = L.copy(); L[flip, :, 0] *= -1
classes = list(np.unique(y)); print(len(L), "samples,", len(classes), "classes; flipped", int(flip.sum()))
tr, te = stratified_split(y, 0.3, seed=646)
res = dict(n=len(L), n_train=len(tr), n_test=len(te), seed=646, classes=classes, flipped=int(flip.sum()))
res["per_class_count"] = {c: int((y == c).sum()) for c in classes}

FEATS = {"invariant (39-D, ours)": invariant_features, "centred+scaled coords (63-D)": centered_scaled_features, "raw xy coords (42-D)": raw_features}
def build(fn, Ltr, Lte):
    Ftr, Fte = fn(Ltr), fn(Lte); mu, sd = standardize_fit(Ftr); return (Ftr - mu) / sd, (Fte - mu) / sd, (mu, sd)

def make_models(Ftr, ytr):
    d = Ftr.shape[1]; npca = min(30, d)
    return {
      "kNN (k=5)": KNN(5).fit(Ftr, ytr),
      "Gaussian Bayes case 1": GaussianBayes(1).fit(Ftr, ytr),
      "Gaussian Bayes case 2": GaussianBayes(2, 1e-3).fit(Ftr, ytr),
      "Gaussian Bayes case 3": GaussianBayes(3, 1e-2).fit(Ftr, ytr),
      f"PCA({npca})+Fisher LDA": PCALDA(npca).fit(Ftr, ytr),
      "Fisher LDA (no PCA)": FisherLDA().fit(Ftr, ytr),
      "SVM RBF (sklearn)": SVC(C=10, gamma="scale").fit(Ftr, ytr),
      "MLP 128-64 (sklearn)": MLPClassifier((128, 64), max_iter=400, random_state=646).fit(Ftr, ytr),
    }

res["ablation"] = {}; res["test_invariant"] = {}; rot = {}
for fname, fn in FEATS.items():
    Ftr, Fte, _ = build(fn, L[tr], L[te]); ms = make_models(Ftr, y[tr]); res["ablation"][fname] = {}
    store = {}
    for mn, m in ms.items():
        evaluate(f"{fname} | {mn}" if fname[0] != "i" else mn, m, Fte, y[te], classes, store, "lm", plot=fname[0] == "i")
    for k, v in store.items(): res["ablation"][fname][k.split(" | ")[-1]] = dict(accuracy=v["accuracy"], macro_f1=v["macro_f1"])
    if fname[0] == "i": res["test_invariant"] = store
    # rotation robustness (training on upright data, testing rotated in-plane)
    rot[fname] = {}
    for deg in (0, 15, 30, 45, 90):
        Lrot = rotate_inplane(L[te], np.deg2rad(deg))
        mu, sd = standardize_fit(fn(L[tr])); Frot = (fn(Lrot) - mu) / sd
        rot[fname][deg] = {mn: accuracy(y[te], ms[mn].predict(Frot)) for mn in ("kNN (k=5)", "Gaussian Bayes case 2", "SVM RBF (sklearn)")}
    print(fname, "rotation:", {d: round(v["kNN (k=5)"], 3) for d, v in rot[fname].items()}, flush=True)
res["rotation"] = rot
fig, ax = plt.subplots(figsize=(5.8, 3.9))
for fname in FEATS: ax.plot(list(rot[fname]), [rot[fname][d]["kNN (k=5)"] * 100 for d in rot[fname]], "o-", label=fname)
ax.set_xlabel("in-plane rotation of test hands (deg)"); ax.set_ylabel("kNN test accuracy (%)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/lm_rotation.png", dpi=130); plt.close(fig)

# feature ablation bar chart (kNN, Bayes2, PCA+LDA, SVM)
sel = ["kNN (k=5)", "Gaussian Bayes case 2", "PCA(30)+Fisher LDA", "SVM RBF (sklearn)"]
fig, ax = plt.subplots(figsize=(7, 3.8)); w = 0.26
for i, fname in enumerate(FEATS):
    ax.bar(np.arange(len(sel)) + i * w, [res["ablation"][fname].get(s, res["ablation"][fname].get("PCA(30)+Fisher LDA"))["accuracy"] * 100 if s in res["ablation"][fname] else 0 for s in sel], w, label=fname)
ax.set_xticks(np.arange(len(sel)) + w); ax.set_xticklabels(["kNN", "Bayes (c2)", "PCA+LDA", "SVM"]); ax.set_ylabel("test accuracy (%)"); ax.set_ylim(50, 100); ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{FIG}/lm_ablation.png", dpi=130); plt.close(fig)

# feature-importance style: per-feature Fisher ratio for invariant features
Ftr, Fte, (mu, sd) = build(invariant_features, L[tr], L[te])
gm = Ftr.mean(0); num = np.zeros(Ftr.shape[1]); den = np.zeros(Ftr.shape[1])
for c in classes:
    Fc = Ftr[y[tr] == c]; num += len(Fc) * (Fc.mean(0) - gm) ** 2; den += ((Fc - Fc.mean(0)) ** 2).sum(0)
names = [f"tipdist_{a}{b}" for a in "TIMRP" for b in "TIMRP" if a < b]
names = [f"tipdist_{a}-{b}" for i, a in enumerate("TIMRP") for b in "TIMRP"[i + 1:]] + [f"tip-wrist_{a}" for a in "TIMRP"] + [f"curl_{a}" for a in "TIMRP"] + \
        [f"angle_{a}{j}" for a in "TIMRP" for j in (1, 2, 3)] + [f"abduct_{a}{b}" for a, b in zip("TIMR", "IMRP")]
fr = num / np.maximum(den, 1e-12); res["fisher_ratio"] = dict(zip(names, fr.round(3).tolist()))
o = np.argsort(fr)[::-1][:15]
fig, ax = plt.subplots(figsize=(6, 4)); ax.barh([names[i] for i in o][::-1], fr[o][::-1]); ax.set_xlabel("Fisher ratio (between/within class variance)"); fig.tight_layout(); fig.savefig(f"{FIG}/lm_fisher_ratio.png", dpi=130); plt.close(fig)

# temporal-smoothing simulation: sequences of repeated-letter frames with per-frame landmark noise
res_s = {}
from pr646.smoothing import Smoother
m = KNN(5).fit(Ftr, y[tr]); rng = np.random.default_rng(646)
Fall_te = Fte; yte = y[te]
for win in (1, 3, 5, 9, 15):
    sm_err = 0; n = 0
    for c in classes:
        idx = np.where(yte == c)[0]
        for _ in range(30):
            frames = rng.choice(idx, 30)
            sm = Smoother(window=win); outp = []
            for f in frames: outp.append(sm.update(m.predict(Fall_te[f:f + 1])[0], 1.0))
            sm_err += np.mean([o != c for o in outp[win:]]) if len(outp) > win else 0; n += 1
    res_s[win] = 1 - sm_err / n
res["smoothing_frame_accuracy"] = res_s; print("smoothing", res_s)
json.dump(res, open("results/landmarks.json", "w"), indent=1)

# --- final models trained on ALL data for the demo API
Fall = invariant_features(L); mu, sd = standardize_fit(Fall); Fz = (Fall - mu) / sd
pickle.dump(dict(mu=mu, sd=sd, classes=classes, maj=maj,
   models={"kNN": KNN(5).fit(Fz, y), "Gaussian Bayes": GaussianBayes(2, 1e-3).fit(Fz, y), "PCA+Fisher LDA": PCALDA(30).fit(Fz, y),
           "SVM": SVC(C=10, gamma="scale", probability=True).fit(Fz, y), "MLP": MLPClassifier((128, 64), max_iter=400, random_state=646).fit(Fz, y)}),
   open("models/landmark_models.pkl", "wb"))
