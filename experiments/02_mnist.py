"""Tier 1: Sign Language MNIST pixel features. kNN / Gaussian Bayes / PCA+Fisher LDA from scratch + SVM/MLP baselines."""
import sys, json; sys.path.insert(0, "experiments")
from suite import *
from pr646.data import load_mnist, stratified_split
from pr646.knn import KNN
from pr646.bayes import GaussianBayes
from pr646.pca import PCA
from pr646.lda import FisherLDA, PCALDA
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import pickle

X, y, split = load_mnist()
classes = list(np.unique(y)); print("classes", len(classes))
tr, te = np.where(split == "train")[0], np.where(split == "test")[0]
# validation split (seed 646) from the official training set for hyper-parameter selection
a, b = stratified_split(y[tr], 0.2, seed=646); fit_i, val_i = tr[a], tr[b]
res = dict(n_train=len(tr), n_test=len(te), seed=646, classes=classes)

# ---- PCA: spectrum and dimension choice
pca = PCA().fit(X[tr]); cum = np.cumsum(pca.explained)
res["pca_dims_for_var"] = {str(v): int(np.searchsorted(cum, v) + 1) for v in (0.8, 0.9, 0.95, 0.99)}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(cum[:200]); ax[0].set_xlabel("# components"); ax[0].set_ylabel("cumulative variance"); ax[0].grid(alpha=.3); ax[0].set_title("PCA spectrum (pixels)")
for i in range(8):
    pass
ax[1].axis("off")
for i in range(10):
    a_ = fig.add_axes([0.53 + (i % 5) * 0.09, 0.52 - (i // 5) * 0.4, 0.085, 0.36]); a_.imshow(pca.components[:, i].reshape(28, 28), cmap="gray"); a_.axis("off")
fig.suptitle(""); fig.savefig(f"{FIG}/mnist_pca_spectrum.png", dpi=130); plt.close(fig)
Z = pca.transform(X[tr])[:, :2]
fig, ax = plt.subplots(figsize=(6, 5)); sc = ax.scatter(Z[::3, 0], Z[::3, 1], c=np.searchsorted(classes, y[tr][::3]), cmap="tab20", s=3)
ax.set_title("First two principal components (train)"); fig.tight_layout(); fig.savefig(f"{FIG}/mnist_pca_scatter.png", dpi=130); plt.close(fig)

# ---- hyper-parameter selection on validation split
sel = {}
for n in (20, 40, 60, 100, 150):
    p = PCA(n_components=n).fit(X[fit_i]); ztr, zva = p.transform(X[fit_i]), p.transform(X[val_i])
    sel[f"knn_pca{n}"] = accuracy(y[val_i], KNN(5).fit(ztr, y[fit_i]).predict(zva))
    sel[f"bayes2_pca{n}"] = accuracy(y[val_i], GaussianBayes(2, 1e-3).fit(ztr, y[fit_i]).predict(zva))
    sel[f"pcalda_{n}"] = accuracy(y[val_i], PCALDA(n).fit(X[fit_i], y[fit_i]).predict(X[val_i]))
for k in (1, 3, 5, 7, 11, 15):
    sel[f"knn_raw_k{k}"] = accuracy(y[val_i], KNN(k).fit(X[fit_i], y[fit_i]).predict(X[val_i]))
res["validation"] = sel; print(json.dumps(sel, indent=1))
best = lambda pre: max((k for k in sel if k.startswith(pre)), key=lambda k: sel[k])
kbest = int(best("knn_raw_k").split("k")[-1]); nbest_lda = int(best("pcalda_").split("_")[-1])
res["chosen"] = dict(k=kbest, pca_lda=nbest_lda)
res["pca_dim_sweep"] = {n: [sel[f"knn_pca{n}"], sel[f"bayes2_pca{n}"], sel[f"pcalda_{n}"]] for n in (20, 40, 60, 100, 150)}
fig, ax = plt.subplots(figsize=(5.5, 3.8)); ns = [20, 40, 60, 100, 150]
for j, nm in enumerate(["kNN", "Gaussian Bayes (case 2)", "PCA+LDA"]): ax.plot(ns, [res["pca_dim_sweep"][n][j] for n in ns], "o-", label=nm)
ax.set_xlabel("PCA dimension"); ax.set_ylabel("validation accuracy"); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(f"{FIG}/mnist_pca_dim_sweep.png", dpi=130); plt.close(fig)

# ---- final evaluation on the official test set (training on the full train set)
out = {}
pc = PCA(n_components=60).fit(X[tr]); Ztr, Zte = pc.transform(X[tr]), pc.transform(X[te])
models = {}
models[f"kNN raw pixels (k={kbest})"] = (KNN(kbest).fit(X[tr], y[tr]), X[te])
models[f"kNN on PCA-60 (k={kbest})"] = (KNN(kbest).fit(Ztr, y[tr]), Zte)
for c in (1, 2, 3): models[f"Gaussian Bayes case {c} on PCA-60"] = (GaussianBayes(c, 1e-3).fit(Ztr, y[tr]), Zte)
lda = PCALDA(nbest_lda).fit(X[tr], y[tr]); models[f"PCA({nbest_lda})+Fisher LDA"] = (lda, X[te])
Zl = lda.transform(X[tr])
models[f"kNN on PCA+LDA space (k={kbest})"] = (KNN(kbest).fit(Zl, y[tr]), lda.transform(X[te]))
for name, (m, Xe) in models.items(): evaluate(name, m, Xe, y[te], classes, out, "mnist")
# baselines (sklearn, allowed as baselines only)
svm = SVC(kernel="rbf", C=10, gamma="scale").fit(Ztr, y[tr]); evaluate("SVM RBF (sklearn) on PCA-60", svm, Zte, y[te], classes, out, "mnist")
mlp = MLPClassifier((256, 128), max_iter=60, random_state=646, early_stopping=True).fit(Ztr, y[tr]); evaluate("MLP 256-128 (sklearn) on PCA-60", mlp, Zte, y[te], classes, out, "mnist")
res["test"] = out

# LDA scatter
Zs = lda.transform(X[te])[:, :2]
fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(Zs[::2, 0], Zs[::2, 1], c=np.searchsorted(classes, y[te][::2]), cmap="tab20", s=3)
ax.set_title("First two Fisher discriminants (test)"); fig.tight_layout(); fig.savefig(f"{FIG}/mnist_lda_scatter.png", dpi=130); plt.close(fig)
json.dump(res, open("results/mnist.json", "w"), indent=1)
pickle.dump(dict(pca=pc, lda=lda, knn=KNN(kbest).fit(Ztr, y[tr]), bayes=GaussianBayes(2, 1e-3).fit(Ztr, y[tr]), classes=classes), open("models/mnist_models.pkl", "wb"))
