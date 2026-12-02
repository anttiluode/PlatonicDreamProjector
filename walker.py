"""A wordless walker on the LM's J-space.

State: a unit direction x in (centered, normalized) J-space - the "thought".
Each step it picks the next word w by

    score(w) = cos(x, v_w)  -  f * F(w)  +  beta * cos(g, v_w)

and moves  x <- normalize(mu * x + (1 - mu) * v_w).

Two kinds of fatigue F (same strength f, same decay gamma):

  word    : F(w) = sum_k gamma^age_k * [w == s_k]
            tires the WORD. Synonyms stay fresh, so the walk can circle one
            thought in different words.
  thought : F(w) = sum_k gamma^age_k * (v_w . v_{s_k})^2  =  v_w^T Phi v_w,
            Phi = sum_k gamma^age_k v_{s_k} v_{s_k}^T
            tires the DIRECTION (Sol's "tire the thought, not the word").
            Every word pointing the way of a recent pick is tired with it.

The current word and the last `taboo` words are always excluded, so neither
walker can simply stand still.

The continuous x is the part no word names: dream.py can render x itself
(mode "thought") instead of snapping to the picked words.
"""

import numpy as np


def normalize_rows(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


class Walker:
    def __init__(self, V, words, fatigue="thought", f=1.0, gamma=0.85, tau=0.05, mu=0.5,
                 taboo=6, goal=None, beta=0.0, seed=0):
        Vc = V - V.mean(0)
        self.Vn = normalize_rows(Vc)
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.fatigue, self.f, self.gamma, self.tau, self.mu = fatigue, f, gamma, tau, mu
        self.taboo, self.beta = taboo, beta
        self.g = None if goal is None else self.Vn[self.index[goal]]
        self.rng = np.random.default_rng(seed)

    def fatigue_of(self, history):
        F = np.zeros(len(self.words))
        for age, k in enumerate(reversed(history)):
            w = self.gamma ** age
            if self.fatigue == "word":
                F[k] += w
            elif self.fatigue == "thought":
                F += w * (self.Vn @ self.Vn[k]) ** 2
        return F

    def walk(self, start, steps):
        k = self.index[start]
        x = self.Vn[k].copy()
        hist, xs = [k], [x.copy()]
        for _ in range(steps):
            score = self.Vn @ x
            if self.fatigue != "none":
                score = score - self.f * self.fatigue_of(hist)
            if self.g is not None:
                score = score + self.beta * (self.Vn @ self.g)
            score[hist[-(self.taboo + 1):]] = -np.inf
            p = np.exp((score - score.max()) / self.tau)
            p /= p.sum()
            k = int(self.rng.choice(len(p), p=p))
            x = self.mu * x + (1 - self.mu) * self.Vn[k]
            x /= np.linalg.norm(x)
            hist.append(k)
            xs.append(x.copy())
        return dict(path=[self.words[i] for i in hist], idx=hist, x=np.array(xs))

    def nearest(self, x, k=1):
        s = self.Vn @ (x / (np.linalg.norm(x) + 1e-12))
        top = np.argsort(-s)[:k]
        return [(self.words[i], float(s[i])) for i in top]


def repetition(Y, idx):
    """Mean over steps of the max cosine to any EARLIER step, in space Y (rows = words)."""
    Yn = normalize_rows(Y - Y.mean(0))
    Z = Yn[idx]
    S = Z @ Z.T
    return float(np.mean([S[k, :k].max() for k in range(1, len(idx))]))


def coherence(Y, idx):
    """Mean cosine between consecutive steps in space Y."""
    Yn = normalize_rows(Y - Y.mean(0))
    Z = Yn[idx]
    return float(np.mean(np.sum(Z[1:] * Z[:-1], axis=1)))


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser(description="Print a walk through a run's J-space")
    ap.add_argument("--run", default="runs/qwen17")
    ap.add_argument("--start", default="dog")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--fatigue", default="thought", choices=["none", "word", "thought"])
    ap.add_argument("--goal", default=None)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    js = np.load(os.path.join(a.run, "jspace.npz"))
    W = Walker(js["V"], [str(w) for w in js["words"]], fatigue=a.fatigue, goal=a.goal,
               beta=a.beta, seed=a.seed)
    r = W.walk(a.start, a.steps)
    for i, (w, x) in enumerate(zip(r["path"], r["x"])):
        near = ", ".join(f"{n} {c:.2f}" for n, c in W.nearest(x, 3))
        print(f"{i:2d}  {w:14s}  thought ~ {near}")
