"""Maps from the language model's J-space into a receiver space.

procrustes : R = U V^T from the thin SVD of Y~^T X~  (paper Eq. 8). A partial
             isometry: a pure rotation (reflections allowed) on the matched
             subspace, no stretch, no shear. Rank <= min(dA, dB, |F|-1).
ridge      : W = Y~^T (X~ X~^T + lam I)^-1 X~  (Eq. S8 kernel form), with
             lam = lam0 * tr(X~ X~^T)/|F|. As lam -> inf it collapses onto the
             cross-covariance whose polar factor is the Procrustes rotation.
shuffled   : Procrustes fitted on randomly re-paired words - the null.

All maps act on CENTERED vectors; the fit means are stored with the map.
"""

import numpy as np


def center(X, mu=None):
    mu = X.mean(0) if mu is None else mu
    return X - mu, mu


def fit_procrustes(X, Y):
    """X: [F, dA] centered, Y: [F, dB] centered -> R: [dB, dA]."""
    M = Y.T @ X
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    r = min(X.shape[1], Y.shape[1], X.shape[0] - 1)
    return U[:, :r] @ Vt[:r]


def fit_ridge(X, Y, lam0=1.0):
    G = X @ X.T
    lam = lam0 * np.trace(G) / len(X)
    A = np.linalg.solve(G + lam * np.eye(len(X)), X)       # (G + lam I)^-1 X
    return Y.T @ A                                          # [dB, dA]


def fit(kind, X, Y, lam0=1.0, seed=0):
    if kind == "procrustes":
        return fit_procrustes(X, Y)
    if kind == "ridge":
        return fit_ridge(X, Y, lam0)
    if kind == "shuffled":
        perm = np.random.default_rng(seed).permutation(len(Y))
        return fit_procrustes(X, Y[perm])
    raise ValueError(kind)


def evaluate(Rm, Xte, Yte):
    """Held-out: mean cosine(R x, y) and retrieval rank of the true word among held-out words."""
    P = Xte @ Rm.T
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    Yn = Yte / (np.linalg.norm(Yte, axis=1, keepdims=True) + 1e-12)
    S = Pn @ Yn.T
    cos = float(np.mean(np.diag(S)))
    ranks = (S > np.diag(S)[:, None]).sum(1)
    return dict(cos=cos, top1=float(np.mean(ranks == 0)), top5=float(np.mean(ranks < 5)),
                n=len(Xte), chance_top1=1.0 / len(Xte))
