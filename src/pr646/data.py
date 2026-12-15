import numpy as np

def stratified_split(y, test_frac=0.3, seed=646):
    """Seeded stratified split -> (train_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        ix = rng.permutation(np.where(y == c)[0])
        k = int(round(len(ix) * test_frac))
        te += list(ix[:k]); tr += list(ix[k:])
    return np.array(sorted(tr)), np.array(sorted(te))

def load_mnist(path="data/sign_mnist.npz"):
    d = np.load(path)
    X = d["X"].reshape(len(d["X"]), -1).astype(np.float64) / 255.0
    return X, d["y"], d["split"]

def load_landmarks(path="data/landmarks.npz"):
    d = np.load(path)
    return d["L"], d["y"], d["hand"]

def encode(y, classes=None):
    classes = np.unique(y) if classes is None else np.asarray(classes)
    return np.searchsorted(classes, y), classes

def standardize_fit(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    return mu, sd
