"""Sol's test: does tiring the THOUGHT (J-space direction) beat tiring the WORD?

Walkers, same starts and seeds:
  word    : word fatigue (f=1), temperature tau swept upwards - "just add noise"
  thought : thought fatigue at tau=0.05, strength f swept
  random  : uniform random words (the end of every road)

Two catches, both handled:

1. Thought-fatigue penalises J-space cosine to past picks, so repetition
   measured in J-space is circular. It is printed but marked. The honest
   readout is SDXL's OWN geometry (enc2 word-token block from sdxl_blocks.npz):
   a different model that never saw the walker.

2. Any fatigue trades repetition against coherence - a random walk has the
   lowest repetition of all. So one setting proves nothing. We compare
   (coherence, repetition) curves. The word walker's curve is built by raising
   its temperature, the cheapest way to repeat less. Thought-fatigue is better
   only if, at the SAME coherence, it repeats less than that noise curve: it
   bends the curve instead of sliding along it towards randomness.

    repetition : mean_k max_{j<k} cos(step k, step j)   (lower = less circling)
    coherence  : mean cos(step k, step k-1)             (higher = more associative)

CPU only. Needs jspace.npz (jlens.py); sdxl_blocks.npz (fit_maps.py) for the
independent readout.

    python compare_fatigue.py --run runs/qwen17
"""

import argparse
import json
import os

import numpy as np

from walker import Walker, coherence, repetition


def interp_rep_at(coh_curve, rep_curve, coh):
    """Repetition of a curve linearly interpolated at a given coherence (None if outside)."""
    c, r = np.array(coh_curve), np.array(rep_curve)
    o = np.argsort(c)
    c, r = c[o], r[o]
    if coh < c[0] or coh > c[-1]:
        return None
    return float(np.interp(coh, c, r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/qwen17")
    ap.add_argument("--starts", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--fs", default="0.25,0.5,1,2,4", help="thought-fatigue strengths to sweep")
    ap.add_argument("--taus", default="0.05,0.1,0.2,0.4,0.8", help="word-walker temperatures to sweep")
    ap.add_argument("--gamma", type=float, default=0.85)
    a = ap.parse_args()
    fs = [float(x) for x in a.fs.split(",")]
    taus = [float(x) for x in a.taus.split(",")]

    js = np.load(os.path.join(a.run, "jspace.npz"))
    V, words = js["V"], [str(w) for w in js["words"]]
    spaces = {"J-space (circular)": V, "unembedding U": js["U"]}
    bpath = os.path.join(a.run, "sdxl_blocks.npz")
    if os.path.exists(bpath):
        spaces["SDXL CLIP (independent)"] = np.load(bpath)["enc2_word"]
    else:
        print("[note] no sdxl_blocks.npz yet - run fit_maps.py for the independent readout")

    rng = np.random.default_rng(0)
    starts = [words[i] for i in rng.choice(len(words), size=min(a.starts, len(words)), replace=False)]
    # (kind, f, tau)
    walkers = ([("word", 1.0, t) for t in taus] + [("thought", f, 0.05) for f in fs]
               + [("random", 0.0, 0.0)])
    res = {}
    for kind, f, tau in walkers:
        acc = {s: {"rep": [], "coh": []} for s in spaces}
        for seed in range(a.seeds):
            for st in starts:
                if kind == "random":
                    r = np.random.default_rng(seed * 1000 + words.index(st))
                    idx = [words.index(st)] + list(r.choice(len(words), size=a.steps, replace=False))
                else:
                    W = Walker(V, words, fatigue=kind, f=f, gamma=a.gamma, tau=tau, seed=seed)
                    idx = W.walk(st, a.steps)["idx"]
                for s, Y in spaces.items():
                    acc[s]["rep"].append(repetition(Y, idx))
                    acc[s]["coh"].append(coherence(Y, idx))
        res[(kind, f, tau)] = {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in acc.items()}

    n = len(starts) * a.seeds
    print(f"\n{n} walks of {a.steps} steps per walker (gamma={a.gamma})\n")
    summary = {}
    for s in spaces:
        print(f"-- measured in {s}")
        print(f"   {'walker':8s} {'f':>5s} {'tau':>5s} {'repetition':>11s} {'coherence':>10s}")
        for kind, f, tau in walkers:
            r = res[(kind, f, tau)][s]
            print(f"   {kind:8s} {f:5.2f} {tau:5.2f} {r['rep']:11.3f} {r['coh']:10.3f}")
        noise = [("word", 1.0, t) for t in taus] + [("random", 0.0, 0.0)]
        wc = [res[k][s]["coh"] for k in noise]
        wr = [res[k][s]["rep"] for k in noise]
        diffs = []
        for f in fs:
            r = res[("thought", f, 0.05)][s]
            w = interp_rep_at(wc, wr, r["coh"])
            if w is not None:
                diffs.append(dict(f=f, coh=r["coh"], thought_rep=r["rep"], noise_rep_same_coh=w,
                                  gain=w - r["rep"]))
        if diffs:
            print("   matched coherence (gain > 0: tiring the thought repeats less than adding noise):")
            for d in diffs:
                print(f"     coh {d['coh']:.3f}: thought {d['thought_rep']:.3f} vs word+noise "
                      f"{d['noise_rep_same_coh']:.3f}  gain {d['gain']:+.3f}")
        else:
            print("   no overlap in coherence; widen --taus or --fs")
        summary[s] = dict(points={f"{k}@f{f}@tau{t}": v[s] for (k, f, t), v in res.items()},
                          matched=diffs)
        print()
    with open(os.path.join(a.run, "fatigue_compare.json"), "w") as fh:
        json.dump(dict(args=vars(a), summary=summary), fh, indent=2)
    print(f"[saved] {a.run}/fatigue_compare.json")


if __name__ == "__main__":
    main()
