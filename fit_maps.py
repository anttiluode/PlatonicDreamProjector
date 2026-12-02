"""Stage 2 - encode the word bank with SDXL's text encoders and fit the maps.

For every word w: SDXL's five block vectors of "a photo of a w" (sdxl_blocks.py).
Then, per block, maps from the LM's centered J-lens vectors to SDXL's centered
block vectors: Procrustes rotation, ridge (best linear map), shuffled null.

Before anything is rendered, a held-out check: fit on ~85% of the words
(split by 5-letter stem, so "flower"/"flowers"-type pairs never straddle the
split), and on the held-out words ask whether R v_w lands nearest to SDXL's own
vector for w (top-1 / top-5 among held-out words) and its mean cosine. The
shuffled map is the floor. Then every map is refitted on all words for the film.

Only the text encoders are loaded (about 1.6 GB in fp16), not the UNet.

    python fit_maps.py --run runs/qwen17
"""

import argparse
import json
import os

import numpy as np
import torch

from maps import center, evaluate, fit
from sdxl_blocks import BLOCKS, SDXLText, median_pair_distance


def stem_split(words, frac_test=0.15, seed=0):
    groups = {}
    for i, w in enumerate(words):
        groups.setdefault(w[:5], []).append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    test, n_target = [], int(len(words) * frac_test)
    for k in keys:
        if len(test) >= n_target:
            break
        test += groups[k]
    test = sorted(test)
    train = sorted(set(range(len(words))) - set(test))
    return np.array(train), np.array(test)


def choose_lam0(X, Y, grid=(1e-3, 1e-2, 1e-1, 1, 10)):
    tr, va = stem_split([str(i) for i in range(len(X))], 0.2, seed=1)   # plain random 80/20
    Xtr, mu = center(X[tr]); Ytr, muy = center(Y[tr])
    best = None
    for lam0 in grid:
        W = fit("ridge", Xtr, Ytr, lam0)
        c = evaluate(W, X[va] - mu, Y[va] - muy)["cos"]
        if best is None or c > best[1]:
            best = (lam0, c)
    return best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/qwen17", help="folder with jspace.npz from jlens.py")
    ap.add_argument("--reuse", action="store_true", help="reuse sdxl_blocks.npz if present")
    args = ap.parse_args()

    js = np.load(os.path.join(args.run, "jspace.npz"))
    words = [str(w) for w in js["words"]]
    V = js["V"].astype(np.float64)

    bpath = os.path.join(args.run, "sdxl_blocks.npz")
    if args.reuse and os.path.exists(bpath):
        B = dict(np.load(bpath))
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[sdxl] encoding {len(words)} prompts with SDXL's text encoders on {device}")
        text = SDXLText.load(device)
        B = text.blocks(words)
        np.savez(bpath, **B)
        del text
    m = {b: median_pair_distance(B[b]) for b in BLOCKS}

    # ---------- held-out check ----------
    tr, te = stem_split(words)
    Xtr, mux = center(V[tr]); Xte = V[te] - mux
    report = {"n_train": int(len(tr)), "n_test": int(len(te)), "blocks": {}}
    print(f"\n[held-out] fit on {len(tr)} words, test on {len(te)} stem-disjoint words "
          f"(chance top-1 = {1 / len(te):.3f})")
    print(f"{'block':10s} {'map':11s} {'cos':>6s} {'top1':>6s} {'top5':>6s}")
    lam0s = {}
    for b in BLOCKS:
        Y = B[b].astype(np.float64)
        Ytr, muy = center(Y[tr]); Yte = Y[te] - muy
        lam0s[b] = choose_lam0(V[tr], Y[tr])
        report["blocks"][b] = {}
        for kind in ("procrustes", "ridge", "shuffled"):
            R = fit(kind, Xtr, Ytr, lam0s[b])
            r = evaluate(R, Xte, Yte)
            report["blocks"][b][kind] = r
            print(f"{b:10s} {kind:11s} {r['cos']:6.3f} {r['top1']:6.3f} {r['top5']:6.3f}")
    with open(os.path.join(args.run, "maps_heldout.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ---------- refit on everything, for the film ----------
    Xall, mux = center(V)
    out = {"mu_X": mux, "words": np.array(words)}
    for b in BLOCKS:
        Y = B[b].astype(np.float64)
        Yall, muy = center(Y)
        out[f"mu_{b}"] = muy
        out[f"m_{b}"] = np.array(m[b])
        for kind in ("procrustes", "ridge", "shuffled"):
            out[f"{kind}_{b}"] = fit(kind, Xall, Yall, lam0s[b]).astype(np.float32)
    np.savez(os.path.join(args.run, "maps.npz"), **out)
    print(f"\n[saved] {args.run}/maps.npz, maps_heldout.json, sdxl_blocks.npz")


if __name__ == "__main__":
    main()
