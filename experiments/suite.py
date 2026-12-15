import sys, os, json, time
sys.path.insert(0, "src")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pr646.eval import confusion, accuracy, top_confusions, per_class_recall, macro_f1

FIG = "results/figs"; os.makedirs(FIG, exist_ok=True)

def plot_confusion(M, classes, title, path, normalize=True):
    A = M / np.maximum(M.sum(1, keepdims=True), 1) if normalize else M
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

def evaluate(name, model, Xte, yte, classes, store, fig_prefix, plot=True):
    t = time.time(); pred = model.predict(Xte); dt = time.time() - t
    M = confusion(yte, pred, classes)
    store[name] = dict(accuracy=accuracy(yte, pred), macro_f1=macro_f1(M), predict_seconds=dt,
                       confusion=M.tolist(), per_class_recall=dict(zip(classes, per_class_recall(M).round(4).tolist())),
                       top_confusions=[[int(a), b, c] for a, b, c in top_confusions(M, classes)])
    import re; safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    if plot: plot_confusion(M, classes, f"{fig_prefix}: {name}  (acc {store[name]['accuracy']*100:.2f}%)", f"{FIG}/{fig_prefix}_cm_{safe}.png")
    print(f"{name:40s} acc={store[name]['accuracy']*100:6.2f}%  F1={store[name]['macro_f1']:.3f}  top: {store[name]['top_confusions'][:3]}", flush=True)
    return pred
