"""End-to-end on CPU without downloads.

A tiny random Qwen3 gives a real J-lens. A fake "SDXL" receiver is built as a
HIDDEN rotation of that J-space (different widths per block) plus noise, so
fit_maps.py should recover the map on held-out words and the shuffled null
should not. Then compare_fatigue.py and dream.py --dry run on the same folder.
Also checks steer() edits only the right SDXL positions.
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from jlens import Taps, compute_J, effective_readout, steer_check
from sdxl_blocks import BLOCKS, steer


def build_run(tmp, K=160, d=48):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=400, hidden_size=d, intermediate_size=96, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=12,
                      max_position_embeddings=128, tie_word_embeddings=True,
                      attn_implementation="eager")
    model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    ctx = torch.randint(0, 400, (8, 40))
    taps = Taps(model, 4)
    J = compute_J(model, taps, ctx, batch=4, chunk=16)
    ids = list(range(10, 10 + K))
    U = effective_readout(model, ids)
    V = (U @ J).numpy()
    words = [f"w{i:03d}x" for i in range(K)]          # alpha-only names are not needed here
    np.savez(os.path.join(tmp, "jspace.npz"), V=V, U=U.numpy(), J=J.numpy(),
             token_ids=np.array(ids), words=np.array(words))
    rate = steer_check(model, taps, torch.tensor(V), ids, words, ctx, n_words=20)
    taps.remove()

    rng = np.random.default_rng(1)
    Vc = V - V.mean(0)
    B = {}
    for b, dB in zip(BLOCKS, (32, 32, 64, 64, 64)):
        Q, _ = np.linalg.qr(rng.normal(size=(max(dB, d), max(dB, d))))
        R = Q[:dB, :d]                                   # partial isometry dB x d
        Y = Vc @ R.T * 3.0 + rng.normal(size=(K, dB)) * 0.3 * Vc.std() * 3.0 + rng.normal(size=dB) * 5
        B[b] = Y.astype(np.float32)
    np.savez(os.path.join(tmp, "sdxl_blocks.npz"), **B)
    return rate


def run(args):
    r = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode:
        print(r.stderr[-3000:])
    assert r.returncode == 0
    return r.stdout


def test_steer_positions():
    E = torch.zeros(77, 2048); P = torch.zeros(1280)
    wpos, eot = [5, 6], 7
    deltas = {b: np.ones(768 if b.startswith("enc1") else 1280) for b in BLOCKS}
    steps = {b: 1.0 for b in BLOCKS}
    E2, P2 = steer(E, P, wpos, eot, deltas, steps)
    assert E2[:5].abs().sum() == 0                              # prefix untouched
    assert torch.allclose(E2[5, :768].norm(), torch.tensor(1.0))  # unit step in enc1 word block
    assert torch.allclose(E2[5, 768:].norm(), torch.tensor(1.0))
    assert torch.allclose(E2[76, :768].norm(), torch.tensor(1.0))  # padding gets the eot block
    assert torch.allclose(P2.norm(), torch.tensor(1.0))
    assert E.abs().sum() == 0                                    # input not modified


def test_pipeline():
    tmp = tempfile.mkdtemp(prefix="pdp_")
    rate = build_run(tmp)
    print(f"steer check hit rate on the tiny random model: {rate:.2f}")
    out = run(["fit_maps.py", "--run", tmp, "--reuse"])
    import json
    rep = json.load(open(os.path.join(tmp, "maps_heldout.json")))
    for b in BLOCKS:
        p, s = rep["blocks"][b]["procrustes"], rep["blocks"][b]["shuffled"]
        assert p["top1"] > 0.5 and p["top1"] > s["top1"] + 0.3, (b, p, s)
    run(["compare_fatigue.py", "--run", tmp, "--starts", "10", "--seeds", "2", "--steps", "8"])
    run(["dream.py", "--run", tmp, "--start", "w000x", "--steps", "4", "--inbetween", "2", "--dry"])
    run(["dream.py", "--run", tmp, "--start", "w000x", "--steps", "4", "--mode", "thought", "--dry"])
    run(["walker.py", "--run", tmp, "--start", "w005x", "--steps", "5"])


if __name__ == "__main__":
    test_steer_positions()
    test_pipeline()
    print("ALL OK")


def test_scene_slots():
    """slot_positions with a whitespace tokenizer (CLIP pre-splits on spaces too)."""
    from scene import plan, slot_positions

    class Tok:
        def __call__(self, text, add_special_tokens=True):
            ids = [hash(w) % 1000 for w in text.split()]
            # pretend 'woman' is two BPE pieces
            ids = [x for w in text.split() for x in ([1, 2] if w == "woman" else [hash(w) % 1000])]
            if add_special_tokens:
                ids = [0] + ids + [9]
            return type("R", (), {"input_ids": ids})()

    t = "a photo of a {0} and a {1} on a {2}"
    pos = slot_positions(Tok(), t, ["horse", "woman", "farm"])
    # <bos> a photo of a horse and a wo man on a farm
    #  0    1   2    3  4   5    6  7  8  9   10 11  12
    assert pos == [[5], [8, 9], [12]], pos
    states, final = plan(["horse", "woman", "farm"], [(0, "cow"), (2, "beach")], 2)
    assert final == ["cow", "woman", "beach"]
    assert states[2][0] == ("horse", "cow", 1.0) and states[3][0] == ("cow", "cow", 0.0)
    assert states[4][2] == ("farm", "beach", 1.0)


if __name__ == "__main__":
    test_scene_slots()
    print("scene OK")


def test_scene_condition():
    """Only the changed slot's tokens (and, with glob, EOT/pooled) move; others untouched."""
    import numpy as np, torch
    from scene import condition
    K, d = 4, 8
    rng = np.random.default_rng(0)
    Vc = rng.normal(size=(K, d)); I = {"horse": 0, "woman": 1, "farm": 2, "cow": 3}
    maps = {f"m_{b}": np.array(1.0) for b in BLOCKS}
    dims = {"enc1_word": 768, "enc2_word": 1280, "enc1_eot": 768, "enc2_eot": 1280, "pooled": 1280}
    R = {b: rng.normal(size=(dims[b], d)) for b in BLOCKS}
    lm = lambda f, t, s: (1 - s) * Vc[I[f]] + s * Vc[I[t]]
    push = lambda bl, w0, f, t, s: R[bl] @ (lm(f, t, s) - Vc[I[w0]])
    E0, P0 = torch.zeros(77, 2048), torch.zeros(1280)
    slots, eot = [[5], [8, 9], [12]], 13
    st = [("horse", "cow", 1.0), ("woman", "woman", 0.0), ("farm", "farm", 0.0)]
    for glob in (True, False):
        E, P = condition(E0, P0, st, ["horse", "woman", "farm"], slots, eot, lm, push, Vc, I, maps, 1.5, 1e-9, glob)
        moved = set(int(r) for r in torch.nonzero(E.abs().sum(1)).flatten())
        assert {5} <= moved and not (moved & {8, 9, 12}) and not (moved & set(range(0, 5))), moved
        assert (13 in moved) == glob and (P.abs().sum() > 0) == glob
        assert abs(E[5, :768].norm().item() - 1.5) < 1e-4
    # two changed slots: "sum" gives one single-size global push, "each" stacks two
    st2 = [("horse", "cow", 1.0), ("woman", "woman", 0.0), ("farm", "cow", 1.0)]
    n = {}
    for mix in ("sum", "each"):
        E, P = condition(E0, P0, st2, ["horse", "woman", "farm"], slots, eot, lm, push, Vc, I, maps, 1.5, 1e-9, True, mix)
        n[mix] = P.norm().item()
    assert abs(n["sum"] - 1.5) < 1e-4 and n["each"] > 1.6, n


if __name__ == "__main__":
    test_scene_condition()
    print("scene condition OK")
