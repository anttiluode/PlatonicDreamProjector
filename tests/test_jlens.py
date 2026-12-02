"""Tiny random Qwen3: the explicit J from jlens.py must match finite differences
of the same quantity, and batched / looped backward must agree."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from jlens import Taps, compute_J


def tiny():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=128, tie_word_embeddings=True,
                      attn_implementation="eager")
    return Qwen3ForCausalLM(cfg).double().eval().requires_grad_(False)


def fd_J(model, li, ctx, skip, eps=1e-4):
    """Finite differences (eps=1e-4: Qwen3 RMSNorm computes in float32 even for a double model). Perturb h_l at all positions p>=skip by delta*e_j (one at a time per p),
    sum readouts over p', average over p and contexts."""
    d = model.config.hidden_size
    J = torch.zeros(d, d, dtype=torch.float64)
    taps = Taps(model, li)
    base = None
    with torch.no_grad():
        model.model(input_ids=ctx, use_cache=False); base = taps.h_L.sum(1)  # [B,d]
        T = ctx.shape[1]
        for p in range(skip, T):
            for j in range(d):
                add = torch.zeros(T, d, dtype=torch.float64); add[p, j] = eps
                taps.add = add; taps.add_from = 0
                model.model(input_ids=ctx, use_cache=False)
                J[:, j] += ((taps.h_L.sum(1) - base) / eps).mean(0)
                taps.add = None
    taps.remove()
    return J / (T - skip)


def test():
    model = tiny(); li = 1; skip = 2
    ctx = torch.randint(0, 300, (2, 12))
    taps = Taps(model, li)
    J_b = compute_J(model, taps, ctx, batch=2, skip=skip, chunk=8)
    J_l = compute_J(model, taps, ctx, batch=2, skip=skip, chunk=1)
    taps.remove()
    J_fd = fd_J(model, li, ctx, skip)
    eb = ((J_b.double() - J_fd).norm() / J_fd.norm()).item()
    el = ((J_l.double() - J_fd).norm() / J_fd.norm()).item()
    print(f"relative error batched={eb:.2e} loop={el:.2e}  |J|={J_fd.norm():.3f}")
    assert eb < 1e-3 and el < 1e-3  # RMSNorm runs in fp32 internally, so FD is the noisy side


if __name__ == "__main__":
    test(); print("OK")
