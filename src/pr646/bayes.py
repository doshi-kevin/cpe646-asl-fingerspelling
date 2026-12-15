import numpy as np

class GaussianBayes:
    """Minimum-error-rate Gaussian classifier, g_i(x) = ln p(x|w_i) + ln P(w_i)  (Duda Sec. 2.6).
    case 1: Sigma_i = sigma^2 I ; case 2: shared Sigma ; case 3: arbitrary Sigma_i (+ eps*I regularisation)."""
    def __init__(self, case=2, eps=1e-3):
        self.case, self.eps = case, eps

    def fit(self, X, y):
        X = np.asarray(X, float); self.classes = np.unique(y)
        C, d = len(self.classes), X.shape[1]
        self.mu = np.zeros((C, d)); self.logprior = np.zeros(C)
        cov = np.zeros((C, d, d))
        for i, c in enumerate(self.classes):
            Xi = X[y == c]
            self.mu[i] = Xi.mean(0); self.logprior[i] = np.log(len(Xi) / len(X))
            D = Xi - self.mu[i]; cov[i] = D.T @ D / max(len(Xi) - 1, 1)
        pri = np.exp(self.logprior)
        I = np.eye(d)
        if self.case == 1:
            s2 = np.mean([np.trace(cov[i]) / d * 1.0 for i in range(C)])
            self.inv = [I / s2] * C; self.logdet = [d * np.log(s2)] * C
        elif self.case == 2:
            S = np.tensordot(pri, cov, 1) + self.eps * I
            Si = np.linalg.inv(S); sign, ld = np.linalg.slogdet(S)
            self.inv = [Si] * C; self.logdet = [ld] * C
        else:
            self.inv, self.logdet = [], []
            for i in range(C):
                S = cov[i] + self.eps * I
                self.inv.append(np.linalg.inv(S)); self.logdet.append(np.linalg.slogdet(S)[1])
        return self

    def discriminants(self, X):
        X = np.asarray(X, float); d = X.shape[1]
        G = np.zeros((len(X), len(self.classes)))
        for i in range(len(self.classes)):
            D = X - self.mu[i]
            G[:, i] = -0.5 * np.einsum("nd,de,ne->n", D, self.inv[i], D) - 0.5 * self.logdet[i] + self.logprior[i]
        return G

    def predict_proba(self, X):
        G = self.discriminants(X); G -= G.max(1, keepdims=True)
        P = np.exp(G); return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes[self.discriminants(X).argmax(1)]
