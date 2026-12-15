import numpy as np

class PCA:
    """PCA via the scatter matrix S = sum_k (x_k-m)(x_k-m)^T and numpy eigh (HW2 formulation)."""
    def __init__(self, n_components=None, var=None):
        self.n_components, self.var = n_components, var

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean = X.mean(0); D = X - self.mean
        S = D.T @ D
        w, V = np.linalg.eigh(S)
        o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
        w = np.maximum(w, 0)
        self.eigvals, self.eigvecs = w, V
        self.explained = w / w.sum()
        k = self.n_components
        if k is None:
            k = int(np.searchsorted(np.cumsum(self.explained), self.var) + 1) if self.var else len(w)
        self.k = k; self.components = V[:, :k]
        return self

    def transform(self, X):      # a_k = e^T (x_k - m)
        return (np.asarray(X, float) - self.mean) @ self.components

    def inverse_transform(self, A):
        return A @ self.components.T + self.mean
