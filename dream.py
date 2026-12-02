"""Stage 4 - the dream film.

A walker moves through Qwen's J-space. Every frame is SDXL drawing
"a photo of a <start>" on ONE fixed noise seed, with its text conditioning
pushed along the walk's current direction, rotated into SDXL's five blocks:

    delta_LM = t - t_start                     (centered J-space)
    delta_j  = R_j delta_LM                    (one map per SDXL block)
    e_j     <- e_j + alpha * m_j * ramp * delta_j / |delta_j|

ramp = min(1, |delta_LM| / typical word-to-word distance), so the first frame
is the plain prompt and the push fades in.

Modes
  words   : t moves word to word along the walk; --inbetween frames interpolate
            between consecutive words (directions no single word names).
  thought : t is the walker's continuous state x_k - the thought itself,
            rendered without snapping to a word.

Maps (from fit_maps.py): procrustes (the paper's rotation), ridge (best linear
map), shuffled (null: should draw noise-ish variations of the start object),
own (SDXL's own block vectors, words mode only - the upper bound).

Each frame is captioned with the bank word nearest to t in J-space and its
cosine, so in-between frames show how far the thought is from any word.

    python dream.py --run runs/qwen17 --start dog --steps 10
    python dream.py --run runs/qwen17 --start dog --mode thought --inbetween 4
    python dream.py --run runs/qwen17 --path dog,wolf,moon,lighthouse,ship
    python dream.py --run runs/qwen17 --start dog --dry        (plan only, no GPU)
"""

import os

# Keep TensorFlow out of this process (transformers imports it if installed; on
# Windows its DLLs and memory grab sit badly next to torch + a 5 GB UNet), and
# make a native crash print a stack instead of silently dropping to the prompt.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import faulthandler  # noqa: E402

faulthandler.enable()

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sdxl_blocks import BLOCKS, SDXL, SDXLText, prompt_for, steer
from walker import Walker, normalize_rows


def plan_frames(idx, xs, Vc, mode, inbetween):
    """List of frames: target vector t (centered J-space) + bookkeeping."""
    scale = float(np.median(np.linalg.norm(Vc, axis=1)))
    frames = []
    ss = np.linspace(0, 1, inbetween + 1)[:-1]
    for k in range(len(idx) - 1):
        a, b = idx[k], idx[k + 1]
        for s in ss:
            if mode == "words":
                t = (1 - s) * Vc[a] + s * Vc[b]
            else:
                x = (1 - s) * xs[k] + s * xs[k + 1]
                t = x / np.linalg.norm(x) * scale
            frames.append(dict(t=t, a=a, b=b, s=float(s), step=k))
    last = idx[-1]
    t = Vc[last] if mode == "words" else xs[-1] / np.linalg.norm(xs[-1]) * scale
    frames.append(dict(t=t, a=last, b=last, s=0.0, step=len(idx) - 1))
    return frames


def block_deltas(frame, start, dLM, maps, kind, Yc):
    if kind == "own":
        a, b, s = frame["a"], frame["b"], frame["s"]
        return {bl: (1 - s) * Yc[bl][a] + s * Yc[bl][b] - Yc[bl][start] for bl in BLOCKS}
    return {bl: maps[f"{kind}_{bl}"] @ dLM for bl in BLOCKS}


def caption(img, text):
    from PIL import Image, ImageDraw, ImageFont
    w, h = img.size
    bar = 34
    out = Image.new("RGB", (w, h + bar), (12, 12, 14))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    d.text((10, h + 6), text, fill=(230, 230, 230), font=font)
    return out


def contact_sheet(imgs, cols=6, thumb=256):
    from PIL import Image
    rows = (len(imgs) + cols - 1) // cols
    tw = thumb
    th = int(thumb * imgs[0].size[1] / imgs[0].size[0])
    sheet = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
    for i, im in enumerate(imgs):
        sheet.paste(im.resize((tw, th)), ((i % cols) * tw, (i // cols) * th))
    return sheet


def save_video(imgs, path, fps):
    try:
        import imageio.v2 as imageio
        imageio.mimsave(path, [np.asarray(i) for i in imgs], fps=fps, macro_block_size=1)
        return path
    except Exception as e:  # noqa: BLE001
        gif = os.path.splitext(path)[0] + ".gif"
        print(f"[video] mp4 failed ({type(e).__name__}: install imageio[ffmpeg]); writing {gif}")
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
        return gif


def _ram():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"RAM free {vm.available / 2**30:.1f} of {vm.total / 2**30:.1f} GB"
    except ImportError:
        return ""


def _vram():
    if not torch.cuda.is_available():
        return ""
    free, total = torch.cuda.mem_get_info()
    return f"VRAM free {free / 2**30:.1f} of {total / 2**30:.1f} GB"


def stage(msg):
    print(f"[load] {msg}   {_ram()}  {_vram()}", flush=True)


def load_pipe(device, offload):
    """Load SDXL one heavy part at a time, each straight to the GPU, so CPU RAM
    never has to hold the whole pipeline at once (the 5 GB UNet is the peak)."""
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline, UNet2DConditionModel
    common = dict(torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
                  low_cpu_mem_usage=True)
    stage("UNet (5.1 GB)")
    unet = UNet2DConditionModel.from_pretrained(SDXL, subfolder="unet", **common)
    if not offload:
        unet.to(device)
    gc.collect()
    stage("VAE")
    vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae", **common)
    if not offload:
        vae.to(device)
    gc.collect()
    stage("text encoders + scheduler")
    pipe = StableDiffusionXLPipeline.from_pretrained(SDXL, unet=unet, vae=vae, **common)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    gc.collect()
    stage("pipeline ready")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/qwen17")
    ap.add_argument("--start", default="dog")
    ap.add_argument("--path", default=None, help="comma-separated words instead of a walk")
    ap.add_argument("--steps", type=int, default=10, help="walk steps")
    ap.add_argument("--fatigue", default="thought", choices=["none", "word", "thought"])
    ap.add_argument("--goal", default=None)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--walk-seed", type=int, default=0)
    ap.add_argument("--mode", default="words", choices=["words", "thought"])
    ap.add_argument("--inbetween", type=int, default=3)
    ap.add_argument("--map", default="procrustes", choices=["procrustes", "ridge", "shuffled", "own"])
    ap.add_argument("--alpha", type=float, default=None, help="default 1.5 (maps) / 2.0 (own), as in the paper")
    ap.add_argument("--seed", type=int, default=7, help="the fixed image noise")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--nsteps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--offload", action="store_true", help="CPU-offload SDXL parts (slower, less VRAM)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true", help="print the plan, render nothing")
    ap.add_argument("--max-frames", type=int, default=None, help="render only the first N frames (quick test)")
    ap.add_argument("--blocks", default="all", choices=["all", "word", "word+pooled"],
                    help="which SDXL conditioning blocks to push (paper: all five)")
    a = ap.parse_args()
    if a.map == "own" and a.mode == "thought":
        ap.error("--map own has no vector for a wordless state; use --mode words")
    alpha = a.alpha if a.alpha is not None else (2.0 if a.map == "own" else 1.5)
    use_blocks = {"all": BLOCKS, "word": ["enc1_word", "enc2_word"],
                  "word+pooled": ["enc1_word", "enc2_word", "pooled"]}[a.blocks]

    js = np.load(os.path.join(a.run, "jspace.npz"))
    words = [str(w) for w in js["words"]]
    V = js["V"].astype(np.float64)
    maps = dict(np.load(os.path.join(a.run, "maps.npz")))
    Vc = V - maps["mu_X"]
    Vn = normalize_rows(Vc)
    Yc = None
    if a.map == "own":
        B = np.load(os.path.join(a.run, "sdxl_blocks.npz"))
        Yc = {bl: B[bl] - B[bl].mean(0) for bl in BLOCKS}

    W = Walker(V, words, fatigue=a.fatigue, goal=a.goal, beta=a.beta, seed=a.walk_seed)
    if a.path:
        # A waypoint can be one word or an ensemble "dog+horse+goat": the centroid of
        # those words' vectors (in Qwen's J-space, and in SDXL's own space for --map own).
        path = [w.strip() for w in a.path.split(",")]
        if "+" in path[0]:
            ap.error("the first waypoint is the prompt's object, so it must be a single word")
        missing = [p for w in path for p in w.split("+") if p not in W.index]
        if missing:
            ap.error(f"not in the word bank: {missing}")
        idx = []
        for w in path:
            if "+" not in w:
                idx.append(W.index[w])
                continue
            ids = [W.index[p] for p in w.split("+")]
            words.append(w)
            Vc = np.vstack([Vc, Vc[ids].mean(0)])
            if Yc is not None:
                Yc = {bl: np.vstack([Y, Y[ids].mean(0)]) for bl, Y in Yc.items()}
            idx.append(len(words) - 1)
        xs = normalize_rows(Vc[idx])
    else:
        r = W.walk(a.start, a.steps)
        idx, xs, path = r["idx"], r["x"], r["path"]
    start = idx[0]
    print("[walk] " + " -> ".join(path))

    frames = plan_frames(idx, xs, Vc, a.mode, a.inbetween)
    rng = np.random.default_rng(0)
    pairs = rng.integers(0, len(Vn), size=(500, 2))           # bank words only
    ref = float(np.median(np.linalg.norm(Vc[pairs[:, 0]] - Vc[pairs[:, 1]], axis=1)))
    t_start = frames[0]["t"]          # Vc[start] in words mode, the scaled start state in thought mode
    for f in frames:
        f["dLM"] = f["t"] - t_start
        f["ramp"] = float(min(1.0, np.linalg.norm(f["dLM"]) / ref))
        s = Vn @ (f["t"] / (np.linalg.norm(f["t"]) + 1e-12))   # nearest among bank words only
        j = int(np.argmax(s))
        f["near"], f["near_cos"] = words[j], float(s[j])
    for i, f in enumerate(frames):
        tag = words[f["a"]] if f["s"] == 0 else f"{words[f['a']]}->{words[f['b']]} {f['s']:.2f}"
        print(f"  frame {i:3d}  {tag:24s} ramp {f['ramp']:.2f}  nearest word: {f['near']} ({f['near_cos']:.2f})")
    if a.dry:
        return
    if a.max_frames:
        frames = frames[: a.max_frames]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warn] no CUDA - SDXL on CPU will take a very long time")
    out = a.out or os.path.join(a.run, "dreams",
                                f"{path[0]}_{a.mode}_{a.map}_{a.blocks}_{a.fatigue}_s{a.seed}_{time.strftime('%H%M%S')}")
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)

    pipe = load_pipe(device, a.offload)
    text = SDXLText.from_pipe(pipe, device)
    prompt = prompt_for(words[start])
    E0, P0 = text.encode([prompt])
    wpos, eot = text.positions(prompt)
    g = torch.Generator("cpu").manual_seed(a.seed)
    latents = torch.randn((1, 4, a.size // 8, a.size // 8), generator=g).to(device, torch.float16)

    shots, raw, log = [], [], []
    t0 = time.time()
    for i, f in enumerate(frames):
        deltas = block_deltas(f, start, f["dLM"], maps, a.map, Yc)
        steps = {bl: alpha * float(maps[f"m_{bl}"]) * f["ramp"] if bl in use_blocks else 0.0
                 for bl in BLOCKS}
        E, P = steer(E0[0], P0[0], wpos, eot, deltas, steps)
        img = pipe(prompt_embeds=E[None].half(), pooled_prompt_embeds=P[None].half(),
                   latents=latents.clone(), num_inference_steps=a.nsteps,
                   guidance_scale=a.guidance, height=a.size, width=a.size).images[0]
        img.save(os.path.join(out, "frames", f"{i:04d}.png"))
        label = (words[f["a"]] if f["s"] == 0 else f"{words[f['a']]} > {words[f['b']]}")
        cap = f"{i:03d}  {label}   ~{f['near']} ({f['near_cos']:.2f})"
        raw.append(img)
        shots.append(caption(img, cap))
        log.append(dict(frame=i, a=words[f["a"]], b=words[f["b"]], s=f["s"], ramp=f["ramp"],
                        nearest=f["near"], nearest_cos=f["near_cos"]))
        el = time.time() - t0
        print(f"[frame {i + 1}/{len(frames)}] {cap}   {el / (i + 1):.1f}s/frame", flush=True)

    vid = save_video(shots, os.path.join(out, "dream.mp4"), a.fps)
    contact_sheet(shots).save(os.path.join(out, "contact_sheet.jpg"), quality=90)
    with open(os.path.join(out, "dream.json"), "w") as fh:
        json.dump(dict(args=vars(a), alpha=alpha, prompt=prompt, path=path, frames=log), fh, indent=2)
    print(f"[saved] {vid}\n        {out}/contact_sheet.jpg, frames/, dream.json")


if __name__ == "__main__":
    main()
