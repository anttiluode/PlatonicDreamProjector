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
