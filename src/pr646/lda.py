import numpy as np

class FisherLDA:
    """Multiclass Fisher discriminant: top (c-1) eigenvectors of S_W^{-1} S_B (Duda Sec. 3.8).
    For two classes this reduces to w = S_W^{-1}(m1 - m2). Uses classifier = nearest class mean in the projected space
    (equal-covariance Gaussian => minimum Euclidean distance rule, with log-prior offset)."""
    def __init__(self, n_components=None, reg=1e-6):
        self.n_components, self.reg = n_components, reg

    def fit(self, X, y):
        X = np.asarray(X, float); self.classes = np.unique(y)
        d = X.shape[1]; m = X.mean(0)
        Sw = np.zeros((d, d)); Sb = np.zeros((d, d)); means = []
        for c in self.classes:
            Xc = X[y == c]; mc = Xc.mean(0); means.append(mc)
            D = Xc - mc; Sw += D.T @ D
            v = (mc - m)[:, None]; Sb += len(Xc) * (v @ v.T)
        Sw += self.reg * np.trace(Sw) / d * np.eye(d)
        evals, evecs = np.linalg.eig(np.linalg.inv(Sw) @ Sb)
        o = np.argsort(evals.real)[::-1]
        k = min(self.n_components or (len(self.classes) - 1), d, len(self.classes) - 1)
        self.evals = evals.real[o]; self.W = evecs.real[:, o[:k]]
        self.Sw, self.Sb = Sw, Sb
        Z = X @ self.W
        self.zmeans = np.array([Z[y == c].mean(0) for c in self.classes])
        self.logprior = np.log(np.array([(y == c).mean() for c in self.classes]))
        # pooled within-class variance in projected space -> scale for a Gaussian-with-shared-covariance rule
        R = np.vstack([Z[y == c] - self.zmeans[i] for i, c in enumerate(self.classes)])
        self.zcov_inv = np.linalg.inv(R.T @ R / len(R) + 1e-9 * np.eye(k))
        return self

    def transform(self, X):
        return np.asarray(X, float) @ self.W

    def predict_proba(self, X):
        Z = self.transform(X)
        D = Z[:, None, :] - self.zmeans[None]
        G = -0.5 * np.einsum("ncd,de,nce->nc", D, self.zcov_inv, D) + self.logprior
        G -= G.max(1, keepdims=True); P = np.exp(G); return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes[self.predict_proba(X).argmax(1)]

class PCALDA:
    """PCA (retain k comps) followed by Fisher LDA -- the standard Fisherfaces recipe."""
    def __init__(self, n_pca=60, n_lda=None):
        from .pca import PCA
        self.pca, self.lda, self.n_pca = PCA(n_components=n_pca), FisherLDA(n_lda), n_pca

    def fit(self, X, y):
        self.pca.fit(X); self.lda.fit(self.pca.transform(X), y); self.classes = self.lda.classes; return self
    def transform(self, X): return self.lda.transform(self.pca.transform(X))
    def predict_proba(self, X): return self.lda.predict_proba(self.pca.transform(X))
    def predict(self, X): return self.lda.predict(self.pca.transform(X))
