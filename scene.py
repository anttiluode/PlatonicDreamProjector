"""Scene mode - several addressed slots instead of one (the "mixing matrix" test).

dream.py has a rank-1 bus: "a photo of a ___" carries ONE noun, so an ensemble
of four animals can only arrive as their centroid, and SDXL draws one prototype.
Here the prompt has several noun slots, e.g.

    "a photo of a {0} and a {1} on a {2}"   with   horse, woman, farm

and each slot gets its OWN rotated Qwen J-space push, written only into that
slot's token positions in SDXL's two text encoders. Changes are applied one
after another (--change), each over a few frames, and kept:

    --change 0:cow     the horse becomes a cow     (does the woman stay?)
    --change 1:man     the woman becomes a man     (does the cow, the farm stay?)
    --change 2:beach   the farm becomes a beach    (do both individuals stay?)

That is binding and selective transformation: one addressed entity changes
while the others and the context hold.

Global blocks. CLIP's end-of-text/padding states and the pooled vector summarise
the WHOLE sentence - they are where SDXL decides "what is this picture". The
word-only run in dream.py showed that pushing word tokens alone barely changes
identity. So by default each slot's push is ALSO added to the global blocks
(--global on). With --global off, only the slot's own tokens move, which tests
how much an addressed slot can do by itself. When several slots have changed,
--global-mix sum (default) gives the global blocks ONE push along the combined
change, sized like a single-noun push; --global-mix each stacks one full push per
slot (what the first version did - it over-drives the global summary).

All default scene words are among the words the film maps were fitted on, so
this tests binding, not generalization to unseen words (that is
maps_heldout.json). --map own (SDXL's own vectors) separates SDXL's binding from
the cross-model translation error.

At the end, two NATIVE reference frames are rendered on the same seed: the
start prompt and the final prompt typed as plain text ("a photo of a cow and a
man on a beach"). They show what SDXL itself does with those words.

    python scene.py --run runs/qwen17
    python scene.py --run runs/qwen17 --words dog,cat,garden --change 0:fox --change 1:owl
    python scene.py --run runs/qwen17 --global off
    python scene.py --run runs/qwen17 --dry
"""

import os

import dream  # noqa: F401  (sets USE_TF=0 and faulthandler before torch loads)

import argparse
import json
import time

import numpy as np
import torch

from dream import caption, contact_sheet, load_pipe, save_video
from sdxl_blocks import BLOCKS, SDXLText

WORD_BLOCKS = {"enc1_word": slice(0, 768), "enc2_word": slice(768, 2048)}
GLOBAL_BLOCKS = {"enc1_eot": slice(0, 768), "enc2_eot": slice(768, 2048), "pooled": None}


def fill(template, words):
    return template.format(*words)


def slot_positions(tok, template, words):
    """Token positions (in the 77-token window, after <bos>) of each slot word."""
    pos = []
    for k in range(len(words)):
        marker = "{" + str(k) + "}"
        head = template.split(marker)[0]
        head_text = head.format(*words) if "{" in head else head
        n_before = len(tok(head_text.strip(), add_special_tokens=False).input_ids) if head_text.strip() else 0
        n_with = len(tok((head_text + words[k]).strip(), add_special_tokens=False).input_ids)
        pos.append(list(range(1 + n_before, 1 + n_with)))
    return pos


def plan(words, changes, frames_per_change):
    """States: list of per-slot (word_from, word_to, s). Changes accumulate."""
    cur = list(words)
    states = [[(w, w, 0.0) for w in cur]]
    for slot, target in changes:
        for i in range(1, frames_per_change + 1):
            s = i / frames_per_change
            st = [(w, w, 0.0) for w in cur]
            st[slot] = (cur[slot], target, s)
            states.append(st)
        cur[slot] = target
    return states, cur


def condition(E0, P0, st, words0, slots, eot, lm, push, Vc, I, maps, alpha, ref, glob, mix="sum"):
    """Conditioning for one frame: each changed slot pushes its own token positions,
    and (glob) the sentence-level EOT/padding and pooled blocks.

    mix="sum"  : the global blocks get ONE push along the summed change of all
                 slots, sized like a single-noun push (no piling up).
    mix="each" : every changed slot adds its own full push to the global blocks."""
    E, P = E0.clone(), P0.clone()
    g_total = {bl: None for bl in GLOBAL_BLOCKS}
    dLM_total = None
    for k, (w0, (f, t, s)) in enumerate(zip(words0, st)):
        if f == t == w0:
            continue
        dLM = lm(f, t, s) - Vc[I[w0]]
        ramp = float(min(1.0, np.linalg.norm(dLM) / ref))
        for bl, sl in WORD_BLOCKS.items():
            d = torch.as_tensor(push(bl, w0, f, t, s), dtype=E.dtype, device=E.device)
            if d.norm() > 1e-9:
                E[slots[k], sl] += alpha * float(maps[f"m_{bl}"]) * ramp * d / d.norm()
        if not glob:
            continue
        dLM_total = dLM if dLM_total is None else dLM_total + dLM
        for bl, sl in GLOBAL_BLOCKS.items():
            d = torch.as_tensor(push(bl, w0, f, t, s), dtype=E.dtype, device=E.device)
            if mix == "sum":
                g_total[bl] = d if g_total[bl] is None else g_total[bl] + d
                continue
            if d.norm() > 1e-9:
                _add_global(E, P, eot, bl, sl, alpha * float(maps[f"m_{bl}"]) * ramp * d / d.norm())
    if glob and mix == "sum" and dLM_total is not None:
        ramp = float(min(1.0, np.linalg.norm(dLM_total) / ref))
        for bl, sl in GLOBAL_BLOCKS.items():
            d = g_total[bl]
            if d is not None and d.norm() > 1e-9:
                _add_global(E, P, eot, bl, sl, alpha * float(maps[f"m_{bl}"]) * ramp * d / d.norm())
    return E, P


def _add_global(E, P, eot, bl, sl, u):
    if bl == "pooled":
        P += u.to(P.dtype)
    else:
        E[eot:, sl] += u


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/qwen17")
    ap.add_argument("--template", default="a photo of a {0} and a {1} on a {2}")
    ap.add_argument("--words", default="horse,woman,farm")
    ap.add_argument("--change", action="append", default=None,
                    help="slot:word, applied in order (default: 0:cow 1:man 2:beach)")
    ap.add_argument("--frames", type=int, default=3, help="frames per change")
    ap.add_argument("--map", default="ridge", choices=["procrustes", "ridge", "shuffled", "own"])
    ap.add_argument("--global", dest="glob", default="on", choices=["on", "off"])
    ap.add_argument("--global-mix", dest="gmix", default="sum", choices=["sum", "each"],
                    help="sum: one combined push on the sentence-level blocks; each: one per changed slot")
    ap.add_argument("--alpha", type=float, default=None, help="default 1.5 (maps) / 2.0 (own)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--nsteps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    alpha = a.alpha if a.alpha is not None else (2.0 if a.map == "own" else 1.5)
    words0 = [w.strip() for w in a.words.split(",")]
    changes = [(int(c.split(":")[0]), c.split(":")[1].strip()) for c in (a.change or ["0:cow", "1:man", "2:beach"])]

    js = np.load(os.path.join(a.run, "jspace.npz"))
    bank = [str(w) for w in js["words"]]
    I = {w: i for i, w in enumerate(bank)}
    need = set(words0) | {t for _, t in changes}
    missing = sorted(w for w in need if w not in I)
    if missing:
        ap.error(f"not in the word bank: {missing}")
    maps = dict(np.load(os.path.join(a.run, "maps.npz")))
    Vc = js["V"].astype(np.float64) - maps["mu_X"]
    rng = np.random.default_rng(0)
    pr = rng.integers(0, len(Vc), size=(500, 2))
    ref = float(np.median(np.linalg.norm(Vc[pr[:, 0]] - Vc[pr[:, 1]], axis=1)))
    Yc = None
    if a.map == "own":
        B = np.load(os.path.join(a.run, "sdxl_blocks.npz"))
        Yc = {bl: B[bl] - B[bl].mean(0) for bl in BLOCKS}

    def lm(w_from, w_to, s):
        return (1 - s) * Vc[I[w_from]] + s * Vc[I[w_to]]

    def push(bl, w0, w_from, w_to, s):
        """Block-bl push for a slot that started as w0 and is now (w_from -> w_to, s)."""
        if a.map == "own":
            return (1 - s) * Yc[bl][I[w_from]] + s * Yc[bl][I[w_to]] - Yc[bl][I[w0]]
        return maps[f"{a.map}_{bl}"] @ (lm(w_from, w_to, s) - Vc[I[w0]])

    states, final_words = plan(words0, changes, a.frames)
    prompt0, prompt1 = fill(a.template, words0), fill(a.template, final_words)
    print(f"[scene] start: {prompt0!r}\n        end:   {prompt1!r}  (end rendered natively as reference)")
    for i, st in enumerate(states):
        desc = " | ".join(f if f == t else f"{f}>{t} {s:.2f}" for f, t, s in st)
        print(f"  frame {i:2d}  {desc}")
    if a.dry:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(a.run, "scenes", f"{'_'.join(words0)}_{a.map}_g{a.glob}-{a.gmix}_s{a.seed}_{time.strftime('%H%M%S')}")
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    pipe = load_pipe(device, a.offload)
    text = SDXLText.from_pipe(pipe, device)
    E0, P0 = text.encode([prompt0])
    E0, P0 = E0[0], P0[0]
    slots = slot_positions(text.tok1, a.template, words0)
    eot = len(text.tok1(prompt0).input_ids) - 1
    print(f"[scene] slot token positions {slots}, end token at {eot}")
    g = torch.Generator("cpu").manual_seed(a.seed)
    latents = torch.randn((1, 4, a.size // 8, a.size // 8), generator=g).to(device, torch.float16)

    def render(E, P):
        return pipe(prompt_embeds=E[None].half(), pooled_prompt_embeds=P[None].half(),
                    latents=latents.clone(), num_inference_steps=a.nsteps,
                    guidance_scale=a.guidance, height=a.size, width=a.size).images[0]

    shots, log = [], []
    t0 = time.time()
    for i, st in enumerate(states):
        E, P = condition(E0, P0, st, words0, slots, eot, lm, push, Vc, I, maps, alpha, ref, a.glob == "on", a.gmix)
        img = render(E, P)
        img.save(os.path.join(out, "frames", f"{i:04d}.png"))
        cap = f"{i:02d}  " + " | ".join(f if f == t else f"{f}>{t} {s:.2f}" for f, t, s in st)
        shots.append(caption(img, cap))
        log.append(dict(frame=i, state=[list(x) for x in st]))
        print(f"[frame {i + 1}/{len(states)}] {cap}   {(time.time() - t0) / (i + 1):.1f}s/frame", flush=True)

    for name, prompt in (("native start", prompt0), ("native end", prompt1)):
        E, P = text.encode([prompt])
        img = render(E[0], P[0])
        img.save(os.path.join(out, "frames", f"{name.replace(' ', '_')}.png"))
        shots.append(caption(img, f"{name}: {prompt}"))
        print(f"[reference] {name}: {prompt}", flush=True)

    vid = save_video(shots, os.path.join(out, "scene.mp4"), a.fps)
    contact_sheet(shots, cols=5).save(os.path.join(out, "contact_sheet.jpg"), quality=90)
    with open(os.path.join(out, "scene.json"), "w") as fh:
        json.dump(dict(args=vars(a), alpha=alpha, start=prompt0, end=prompt1, slots=slots,
                       frames=log), fh, indent=2)
    print(f"[saved] {vid}\n        {out}/contact_sheet.jpg, frames/, scene.json")


if __name__ == "__main__":
    main()
