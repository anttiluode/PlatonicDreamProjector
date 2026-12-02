# Platonic Dream Projector

A wordless walk through a language model's **J-space**, rotated into an image
generator and rendered as a film.

Built off Murphy & Brostow, *The Platonic Representation Hypothesis in
Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation*
(arXiv 2611.33304, Nov 2026). Their finding: the directions that *move* a
model's outputs (J-lens vectors) have nearly the same geometry across models
and modalities, so one rotation fitted on some words carries steering vectors
from a text-only LM into SDXL, Qwen3-VL or a text-free ViT.

If that geometry is shared, a thinker walking it doesn't belong to one model.
Here a walker moves through **Qwen3's** J-space, and **SDXL** draws where it is,
on one fixed noise seed, frame by frame.

The walker uses Sol's suggestion from the same morning: **tire the thought, not
the word** - fatigue on J-space directions instead of on tokens.

## The maths in five lines

```
J_l   = E_{x,p} [ sum_{p'>=p} dh_{L,p'}/dh_{l,p} ]     context-averaged Jacobian, layer l -> pre-norm output
v_t   = J_l^T u_t,   u_t = g (.) w_t                    J-lens vector of token t (RMSNorm gain folded in)
dz_st ~ (a r / s) v_t^T v_s_hat                         push towards s moves every t by one row of the Gram matrix
R     = U V^T,  U S V^T = svd(Y~^T X~)                  Procrustes: rotation on the matched subspace
e_j  <- e_j + alpha m_j R_j(dv)/|R_j(dv)|               push each of SDXL's 5 conditioning blocks
```

Two J-spaces differ by a rotation exactly when their centered Gram matrices are
proportional, i.e. when steering one word moves all the others the same way in
both models (paper Sec. 6 / E). RMSNorm is why angles mean anything: the only
basis changes it lets through are scaled rotations.

## Pipeline

| stage | script | what | where it runs |
|---|---|---|---|
| 1 | `jlens.py` | full `J` at 87% depth by backward passes; `V = U J` for the word bank | GPU, ~3.5 GB (Qwen3-1.7B bf16) |
| 2 | `fit_maps.py` | SDXL text-encoder block vectors for "a photo of a *w*"; Procrustes / ridge / shuffled maps; held-out check | GPU, text encoders only |
| 3 | `compare_fatigue.py` | Sol's test: thought-fatigue vs word-fatigue-plus-noise, measured in SDXL's own geometry | CPU |
| 4 | `dream.py` | the film | GPU, SDXL fp16 (~8-10 GB at 768 px; `--offload` if tight) |

Each stage is its own process, so Qwen and SDXL are never in VRAM together.

### Run it (Windows, from the repo folder)

```
pip install -r requirements.txt
python jlens.py --model Qwen/Qwen3-1.7B --out runs/qwen17 --check
python fit_maps.py --run runs/qwen17
python compare_fatigue.py --run runs/qwen17
python dream.py --run runs/qwen17 --start dog --steps 10
```

or just `run_all.bat`. First run downloads Qwen3-1.7B (~3.4 GB) and SDXL base
(~7 GB fp16).

### What to look at, stage by stage

**`jlens.py --check`** - the paper's Sec. B sanity check: steering Qwen with
its own v_s at layer l, is s the top-1 among the bank words? If this is low,
the lens is broken and nothing downstream means anything. (Paper: 92-100% at
53% depth; at 87% it may be lower - try `--depth 0.53`.)

**`fit_maps.py`** prints, per SDXL block, held-out cosine and top-1/top-5
retrieval: does `R v_w` land nearest SDXL's own vector for a word *not used in
the fit*? Shuffled is the floor. This tells you whether the rotation is real
for this pair of models before you spend GPU minutes rendering.

**`compare_fatigue.py`** - "tire the thought" made testable. Fatigue trades
repetition for coherence (a random walk repeats least), so it sweeps both:
the word walker gets noisier via temperature, the thought walker gets stronger
fatigue. At matched coherence, a positive `gain` means tiring the J-space
direction repeats less than just adding noise. It's measured in **SDXL's CLIP
space**, a model the walker never saw; J-space numbers are printed too but
they are circular (that's the space being fatigued).

**`dream.py`** writes `dream.mp4`, `contact_sheet.jpg`, `frames/` and
`dream.json` under `runs/qwen17/dreams/...`. Each frame is captioned with the
bank word nearest the current J-space direction and its cosine - in-between
frames and `--mode thought` frames show directions no single word names.

### dream.py options worth knowing

```
--mode words | thought     snap to the walk's words, or render the walker's continuous state x
--inbetween 3              frames interpolated between consecutive words
--map procrustes | ridge | shuffled | own
                           own = SDXL's own vectors (upper bound); shuffled = null (should NOT follow the walk)
--path dog,wolf,moon,...   render a hand-made path instead of a walk
--goal ocean --beta 0.3    pull the walk towards a word
--fatigue word | thought | none
--seed 7                   the fixed image noise (same seed = comparable films)
--alpha 1.5                push size in "typical class distances" (paper's value)
--dry                      print the frame plan, render nothing
```

Rendering the same path with `--map procrustes` and `--map shuffled` is the
quickest honest look: if the shuffled film follows the path too, the effect is
coming from somewhere other than the rotation.

## Status

- Not yet run on the real models. Everything is tested on CPU on **tiny random
  Qwen3 models** (`tests/`):
  - explicit J matches finite differences (rel. error 1.8e-4, limited by the
    float32 RMSNorm, not the Jacobian), batched and looped backward agree;
  - the tiny model passes its own steering check;
  - `fit_maps.py` recovers a hidden rotation on held-out words while the
    shuffled map doesn't;
  - `steer()` edits exactly the word, EOT/padding and pooled slots, never the
    prompt prefix.
- From the paper: rotations into SDXL drew the new object in ~55% of images
  (own vector 89%, ridge 66%). Expect frames where neither object is clear.
- The paper only tested base models and single-token words; Qwen3-1.7B here is
  the base checkpoint.

## Next (not built)

The Qwen3-VL narrator: inject the walk into one region of a real photo's
visual patches and let the model say what it sees there. Needs the visual
J-lens (decoder answer readout pulled back through the patch merger into the
last vision block) - the heaviest part of the paper.

Built by Claude (Opus 5.5) for Antti Luode / PerceptionLab, with Sol (ChatGPT)
in the loop.
