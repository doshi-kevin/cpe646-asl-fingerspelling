import numpy as np

class KNN:
    """k-nearest-neighbour, Euclidean distance, majority vote (Duda/Hart/Stork Ch.4).
    Ties in the vote are broken in favour of the class with the smallest summed distance."""
    def __init__(self, k=5, batch=512):
        self.k, self.batch = k, batch

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        self.classes = np.unique(self.y)
        self._sq = (self.X ** 2).sum(1)
        return self

    def _neighbours(self, Q):
        d2 = (Q ** 2).sum(1)[:, None] + self._sq[None, :] - 2 * Q @ self.X.T
        part = np.argpartition(d2, self.k - 1, axis=1)[:, :self.k]
        dk = np.take_along_axis(d2, part, 1)
        o = np.argsort(dk, 1)
        return np.take_along_axis(part, o, 1), np.sqrt(np.maximum(np.take_along_axis(dk, o, 1), 0))

    def predict_proba(self, Q):
        Q = np.asarray(Q, float); C = len(self.classes)
        out = np.zeros((len(Q), C))
        ci = np.searchsorted(self.classes, self.y)
        for s in range(0, len(Q), self.batch):
            nb, dist = self._neighbours(Q[s:s + self.batch])
            for j in range(self.k):
                np.add.at(out[s:s + self.batch], (np.arange(len(nb)), ci[nb[:, j]]), 1.0)
            # tiny distance-based tie-break
            for j in range(self.k):
                np.add.at(out[s:s + self.batch], (np.arange(len(nb)), ci[nb[:, j]]), -1e-6 * dist[:, j])
        return out / self.k

    def predict(self, Q):
        return self.classes[self.predict_proba(Q).argmax(1)]

    def density(self, Q):
        """Density estimate p_n(x) = (k/n)/V_n with V_n the volume of the ball reaching the k-th neighbour."""
        from math import lgamma, pi, log
        Q = np.asarray(Q, float); d = Q.shape[1]
        _, dist = self._neighbours(Q)
        r = np.maximum(dist[:, -1], 1e-12)
        logV = (d / 2) * log(pi) - lgamma(d / 2 + 1) + d * np.log(r)
        return np.exp(np.log(self.k / len(self.X)) - logV)
