import numpy as np

def confusion(y_true, y_pred, classes):
    ci = {c: i for i, c in enumerate(classes)}
    M = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y_true, y_pred): M[ci[t], ci[p]] += 1
    return M

def accuracy(y_true, y_pred): return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

def per_class_recall(M): return np.diag(M) / np.maximum(M.sum(1), 1)

def top_confusions(M, classes, n=8):
    """Unordered pairs with most total mistakes (i->j plus j->i)."""
    pairs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            pairs.append((int(M[i, j] + M[j, i]), classes[i], classes[j]))
    return sorted(pairs, reverse=True)[:n]

def macro_f1(M):
    tp = np.diag(M).astype(float); p = tp / np.maximum(M.sum(0), 1); r = tp / np.maximum(M.sum(1), 1)
    return float(np.mean(2 * p * r / np.maximum(p + r, 1e-12)))
