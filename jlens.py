"""Stage 1 - the Jacobian lens of a language model (Murphy & Brostow 2026, Eqs. 1-2).

    J_l = E_{x,p} [ sum_{p' >= p} dh_{L,p'} / dh_{l,p} ]        (d x d)
    v_t = J_l^T u_t,   u_t = g (.) w_t   (final RMSNorm gain folded into row t)

h_L is the residual stream just BEFORE the final norm. We build J explicitly,
one row at a time: row i is the gradient of e_i . sum_p' h_{L,p'} with respect
to the layer-l states, averaged over source positions p and contexts. Because
h_l is cut out as a leaf, each backward pass only runs through the blocks
ABOVE layer l, so this is cheap even on a 3060.

With the full J in hand, every token in the vocabulary has a J-lens vector
(V = U J). We keep the word bank's rows plus J itself.

Usage (Windows, from the repo folder):
    python jlens.py --model Qwen/Qwen3-1.7B --out runs/qwen17
    python jlens.py --model Qwen/Qwen3-1.7B --out runs/qwen17 --check   (also steer-test)
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from words import load_bank, single_token_words

FALLBACK_TEXT = """
The harbor was quiet in the early morning, and the fishing boats rocked against
their ropes while gulls argued over scraps on the pier. A man in a gray coat
walked slowly along the water, stopping now and then to look at the nets drying
on the wooden posts. Further inland the market was opening, and the smell of
bread and coffee drifted down the narrow streets.

In the mountains the snow arrived earlier than usual that year. The villagers
brought their sheep down from the high pastures, and the children built a small
fort of ice behind the school. At night the wind howled through the valley and
the old church bell rang once, though nobody had touched the rope.

The engine of the car had been making a strange noise for several weeks. When
the mechanic finally opened the hood, he found a bird's nest wedged between the
battery and the radiator, with three small blue eggs still inside it. He called
his daughter over to look before carefully lifting it onto a shelf.

Scientists studying the deep ocean have found animals that glow in the dark,
fish with transparent heads, and worms that live beside volcanic vents where the
water is hot enough to melt lead. Every expedition returns with creatures that
no one has seen before, and many of them still have no names.

She opened the old wardrobe and found a box of letters tied with red string, a
pair of leather gloves, and a map of a city that did not seem to exist on any
modern atlas. The streets on the map had names like Lantern Way and Clock Hill,
and in one corner someone had drawn a tiny elephant in pencil.

The library had a reading room with tall windows and green lamps on every desk.
Students came in the afternoons to study for their exams, and an elderly man sat
by the fireplace every day reading the same book about birds, turning the pages
so slowly that it seemed he was memorizing every feather.

During the war the castle was used as a hospital, and the great hall was filled
with beds. After the soldiers left, the owners turned it into a museum with
armor, swords, paintings of kings and queens, and a long table set for a feast
that would never be eaten.

The recipe called for flour, butter, two eggs, a spoonful of honey and a pinch
of salt. He mixed everything in a large bowl, poured it into a pan, and waited
by the oven while the kitchen filled with the warm smell of cake.

At the edge of the desert there was a small town with a single gas station, a
diner, and a motel with a broken sign. Travelers stopped there to rest before
crossing the dunes, and the owner of the diner told each of them the same story
about a camel that once walked in through the front door.

The forest after rain was full of mushrooms, moss and the sound of dripping
leaves. A fox crossed the path ahead of them, paused to look back, and vanished
between the ferns. Somewhere above, an owl called twice and was silent.
"""


def get_contexts(tokenizer, n_ctx, seq_len, seed=0):
    """Token windows from WikiText-103 (as in the paper), or a built-in fallback."""
    text = None
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
        paras = [t for t in ds["text"] if len(t) > 400 and not t.strip().startswith("=")]
        rng = np.random.default_rng(seed)
        rng.shuffle(paras)
        text = "\n".join(paras[: n_ctx * 4])
        print(f"[contexts] WikiText-103 validation, {len(paras)} paragraphs available")
    except Exception as e:  # noqa: BLE001
        print(f"[contexts] WikiText not available ({type(e).__name__}); using built-in text."
              " Install 'datasets' for a better lens.")
        text = FALLBACK_TEXT * 8
    ids = tokenizer.encode(text, add_special_tokens=False)
    windows = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(windows))[:n_ctx]
    return torch.tensor([windows[i] for i in order], dtype=torch.long)


def layer_for_depth(n_layers, depth):
    """Paper's convention: 0% = first block, 100% = penultimate block (J_L = I after it)."""
    return int(round(depth * (n_layers - 2)))


class Taps:
    """Hooks: cut layer-l output out as a grad leaf, and read h_L before the final norm."""

    def __init__(self, model, layer_idx):
        self.h_l = None
        self.h_L = None
        self.add = None          # optional steering vector added at layer l
        self.add_from = 16
        inner = model.model
        self.handles = [
            inner.layers[layer_idx].register_forward_hook(self._layer_hook),
            inner.norm.register_forward_pre_hook(self._norm_hook),
        ]

    def _layer_hook(self, mod, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if self.add is not None:
            h = h.clone()
            h[:, self.add_from:, :] += self.add.to(h.dtype)
        else:
            h = h.detach().requires_grad_(torch.is_grad_enabled())
        self.h_l = h
        return (h,) + tuple(out[1:]) if is_tuple else h

    def _norm_hook(self, mod, inp):
        self.h_L = inp[0]

    def remove(self):
        for h in self.handles:
            h.remove()


def compute_J(model, taps, contexts, batch=4, skip=4, chunk=32, device="cpu"):
    d = model.config.hidden_size
    J = torch.zeros(d, d, dtype=torch.float64)
    n_batches = math.ceil(len(contexts) / batch)
    eye = torch.eye(d, device=device)
    t0 = time.time()
    use_batched = chunk > 1
    for bi in range(n_batches):
        ids = contexts[bi * batch:(bi + 1) * batch].to(device)
        with torch.enable_grad():
            model.model(input_ids=ids, use_cache=False)
            h_l, h_L = taps.h_l, taps.h_L
            S = h_L.float().sum(dim=1)            # [B, d] : sum over readout positions p'
            Jb = torch.zeros(d, d, dtype=torch.float64)
            i = 0
            while i < d:
                c = chunk if use_batched else 1
                rows = list(range(i, min(i + c, d)))
                try:
                    if use_batched:
                        G = eye[rows].unsqueeze(1).expand(len(rows), S.shape[0], d)
                        (g,) = torch.autograd.grad(S, h_l, grad_outputs=G.to(S.dtype),
                                                   is_grads_batched=True, retain_graph=True)
                        # g: [c, B, T, d]  -> mean over contexts and source positions p >= skip
                        Jb[rows] = g[:, :, skip:, :].float().mean(dim=(1, 2)).double().cpu()
                    else:
                        (g,) = torch.autograd.grad(S[:, rows[0]].sum(), h_l, retain_graph=True)
                        Jb[rows[0]] = g[:, skip:, :].float().mean(dim=(0, 1)).double().cpu()
                except RuntimeError as e:
                    if use_batched:
                        print(f"[J] batched grads failed ({str(e)[:80]}...); falling back to row loop")
                        use_batched = False
                        continue
                    raise
                i += len(rows)
            J += Jb
            del S, h_l, h_L
        taps.h_l = taps.h_L = None
        el = time.time() - t0
        print(f"[J] batch {bi + 1}/{n_batches}  {el:.0f}s elapsed, "
              f"~{el / (bi + 1) * (n_batches - bi - 1):.0f}s left", flush=True)
    return (J / n_batches).float()


def effective_readout(model, token_ids):
    W = model.lm_head.weight.detach().float().cpu()
    g = model.model.norm.weight.detach().float().cpu()
    return W[token_ids] * g[None, :]          # u_t = g (.) w_t  (RMSNorm: P = I)


@torch.no_grad()
def steer_check(model, taps, V, token_ids, words, contexts, n_words=40, alpha=1.0,
                device="cpu", seed=0):
    """Paper Sec. B: does adding alpha * r * v_hat_s at layer l make s the top-1
    among the bank's words? Returns the hit rate. Unsteered rate is printed too."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(words), size=min(n_words, len(words)), replace=False)
    ctx = contexts[: min(8, len(contexts))].to(device)
    cand = torch.tensor(token_ids, device=device)
    # median norm of layer-l states (r_l)
    taps.add = None
    model.model(input_ids=ctx, use_cache=False)
    r = taps.h_l[:, taps.add_from:, :].float().norm(dim=-1).median().item()
    base_logits = model(input_ids=ctx, use_cache=False).logits[:, taps.add_from:, :].float()
    hits, base_hits = 0, 0
    for k in pick:
        v = V[k] / V[k].norm()
        taps.add = (alpha * r * v).to(device)
        lg = model(input_ids=ctx, use_cache=False).logits[:, taps.add_from:, :].float()
        top = cand[lg[..., cand].mean(dim=(0, 1)).argmax()].item()
        hits += int(top == token_ids[k])
        btop = cand[base_logits[..., cand].mean(dim=(0, 1)).argmax()].item()
        base_hits += int(btop == token_ids[k])
    taps.add = None
    print(f"[check] steering alpha={alpha}: target is top-1 among {len(words)} bank words for "
          f"{hits}/{len(pick)} words (unsteered: {base_hits}/{len(pick)})")
    return hits / len(pick)


def load_lm(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    kw = dict(attn_implementation="eager")
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)
    model.to(device).eval().requires_grad_(False)
    return tok, model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", default="runs/qwen17")
    ap.add_argument("--depth", type=float, default=13 / 15, help="relative depth (paper: 13/15 = 87%%)")
    ap.add_argument("--contexts", type=int, default=64, help="number of 128-token passages")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=32, help="rows of J per batched backward (1 = plain loop)")
    ap.add_argument("--words", default=None, help="optional word list file")
    ap.add_argument("--check", action="store_true", help="run the within-model steering check")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    tok, model = load_lm(args.model, device)
    n_layers = model.config.num_hidden_layers
    li = layer_for_depth(n_layers, args.depth)
    print(f"[model] {args.model}: {n_layers} layers, d={model.config.hidden_size}; lens at layer {li}")

    words, token_ids = single_token_words(load_bank(args.words), tok)
    print(f"[words] {len(words)} single-token words")

    contexts = get_contexts(tok, args.contexts, args.seq)
    taps = Taps(model, li)
    J = compute_J(model, taps, contexts, batch=args.batch, chunk=args.chunk, device=device)
    U = effective_readout(model, token_ids)
    V = U @ J                                  # rows: v_t^T = u_t^T J

    np.savez(os.path.join(args.out, "jspace.npz"), V=V.numpy(), U=U.numpy(), J=J.numpy(),
             token_ids=np.array(token_ids), words=np.array(words))
    meta = dict(model=args.model, layer=li, depth=args.depth, n_layers=n_layers,
                contexts=int(len(contexts)), seq=args.seq, n_words=len(words))
    with open(os.path.join(args.out, "jspace.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[saved] {args.out}/jspace.npz  V {tuple(V.shape)}")

    if args.check:
        steer_check(model, taps, V, token_ids, words, contexts, device=device)
    taps.remove()


if __name__ == "__main__":
    main()
