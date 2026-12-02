# Platonic Dream Projector

**Write-up of the first day's results: [WRITEUP.md](WRITEUP.md)**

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
--path dog,dog+horse+goat+cow,farm
                           a waypoint "a+b+c" is an ensemble: the centroid of those words
                           (J-space and SDXL's own space). The first waypoint must be one word.
--goal ocean --beta 0.3    pull the walk towards a word
--fatigue word | thought | none
--seed 7                   the fixed image noise (same seed = comparable films)
--alpha 1.5                push size in "typical class distances" (paper's value)
--dry                      print the frame plan, render nothing
```

Rendering the same path with `--map procrustes` and `--map shuffled` is the
quickest honest look: if the shuffled film follows the path too, the effect is
coming from somewhere other than the rotation.

## Scene mode: several addressed slots (`scene.py`)

`dream.py` carries one noun, so an ensemble can only arrive as a centroid.
`scene.py` uses a prompt with several noun slots,
`"a photo of a {0} and a {1} on a {2}"` (horse, woman, farm). Each slot gets its
own rotated Qwen push in its own token positions, and changes are applied one
after another and kept: horse -> cow, woman -> man, farm -> beach. Binding test:
does one addressed thing change while the others and the context hold? It ends
with two native renders on the same seed (start and end prompt as plain text).

```
python scene.py --run runs/qwen17                  # defaults: ridge, global on
python scene.py --run runs/qwen17 --global off     # slot tokens only, no sentence-level push
```

With several slots changed, the sentence-level blocks get one combined push
(`--global-mix sum`, default) rather than one full push per slot stacked up
(`each`). The default scene words are all in the fitted set, so this tests
binding, not generalization (that's `maps_heldout.json`); `--map own` gives
SDXL's own vectors for comparison.

## Results so far (Qwen3-1.7B, RTX 3060, Dec 2 2026)

- **J-lens works.** 387 bank words are single Qwen tokens. Lens at layer 23
  (87% depth) took 8.5 min for 64 WikiText passages. Steering check: the
  target became top-1 among the 387 words for **40/40** words (unsteered 0/40).
- **The rotation into SDXL is real on held-out words.** Fit on 329 words,
  tested on 58 stem-disjoint ones (chance top-1 = 1.7%): rotating Qwen's
  J-lens vector lands nearest SDXL's own vector for the same word top-1 in
  **93-100%** of cases across all five conditioning blocks (top-5: 100%).
  The shuffled rotation gets 0-2%. Ridge has higher cosine (0.41-0.61 vs
  0.34-0.48) but the plain rotation is as good or better at retrieval (ridge
  drops to 74% on the enc2 EOT block). That's the paper's claim reproduced on a
  new pair: Qwen3-1.7B -> SDXL's CLIP encoders. (`runs/qwen17/maps_heldout.json`)
- **Tire the thought, first real numbers** (120 walks x 16 steps, measured in
  SDXL's own CLIP space). At matched coherence, thought-fatigue repeats less
  than word-fatigue-plus-noise by +0.005 to +0.015, except at the weakest
  setting (-0.009). The same shape shows in J-space and in the static
  unembedding. That is a small, consistent bend of the curve, about the size
  of walk-to-walk noise, not a clear win yet.
- Walks are jumpy (dog -> coffee -> beetle -> goat -> horse -> museum ...):
  with 387 nouns, centered J-space neighbours are far apart (consecutive-step
  cosine ~0.15). A bigger bank would give the walker nearer neighbours.

- **First film frames (dog -> coffee -> beetle, procrustes, all blocks, seed 7).**
  The pictures follow the walk's meaning: coffee *beans* appear exactly at the
  "coffee" frame, beetles at the three "beetle" frames, and the nearest-word
  caption matches what SDXL drew at frames 0, 1, 3, 5, 6 and 7. But after the
  first push the "photo" is lost. Frames become flat wallpaper / tiled
  patterns, and two transition frames (2, 4) show neither object, only
  texture or a tiled collage.
  Why, numerically: on held-out pairs the rotated push R(v_new - v_old) has
  cosine only 0.34-0.47 with SDXL's own (y_new - y_old), so at alpha = 1.5 about
  0.6 class distances go where they should and ~1.3 go off-axis. Retrieval is
  near-perfect (the push points nearest the right word) while most of its length
  is sideways, and the sideways part seems to read as "pattern, not photo".
  Ridge raises that cosine by 0.04-0.12; projecting onto SDXL's own PCA subspace
  does not help; soft-snapping onto SDXL's own word vectors helps about as much
  as ridge. Next runs: `--map ridge`, and `--blocks word` (leave the EOT/padding
  and pooled blocks - which carry global style - alone).

- **Same 8 frames, two variants.**
  - `--blocks word` (push only the word tokens): the dog never leaves. It
    sticks its tongue out at the coffee frames, then turns into a scruffy,
    goat-kid-looking dog on straw at the beetle frames. The object's identity
    lives in the EOT/padding and pooled blocks; the word tokens only bend
    attributes and setting. Also, the "goatness" shows up while the walk still
    says *beetle*; goat isn't reached until frame 9.
  - `--map ridge` (all blocks): clearly the best so far. Coffee is a café shelf
    of cups and jars, the next frame is beans scattered on earth from above,
    and the beetle frames are real photos: a green beetle on a hand in a
    garden. Transition frames (2, 4) are still striped texture. This matches
    the numbers: ridge has the higher cosine with SDXL's own directions.

- **Things vs stuff (hand-made paths, ridge, seed 7).**
  - `dog,horse,goat,eagle`: every frame is one animal, photographic, including
    all midpoints. No stripes anywhere. Identity *flips* between the 1/3 and 2/3
    frames (dog -> horse, horse -> goat, goat -> eagle), while colour and setting
    carry over continuously: the cream dog becomes a palomino horse and a white
    goat, and the fence and paddock persist.
  - `dog,sand,snow,honey`: no objects after the dog, but no broken stripes
    either. Sand fills the frame as ripples, snow becomes slopes and snowfall,
    honey becomes a honeycomb grid.
  - Reading: what SDXL draws follows the size of one unit of the concept against
    the frame - a frame-sized unit (animal) gives one object, a sub-pixel unit
    (sand, snow) a smooth field, a few-percent unit (bean, cup, honeycomb cell)
    many repeats. The broken stripes appeared only when blending concepts of very
    different unit size (dog <-> coffee, coffee <-> beetle).

- **Ensembles of identities (`dog,dog+horse+goat+cow,horse+cow+sheep+pig+goat,farm`, ridge).**
  The average of several animals is drawn as ONE animal, never a herd: a
  dog-pony chimera on the way, then a single prototype "farm animal" - cow body,
  horse-like forelock, and a pale sheep-like face exactly where Qwen's nearest
  word to the centroid switches from cow (0.66) to sheep (0.67). Only "farm"
  becomes a place: farmland seen from above. So averaging *identities* gives one
  exemplar of the kind; averaging over *space* (farm, sand) gives a field. This
  is also the first run with real hybrids: the animal film flipped identity
  between 1/3 and 2/3, while a centroid with no dominant member is drawn as a
  blend.

## If dream.py drops back to the prompt while loading

A silent exit during "Loading pipeline components" is a native crash or
running out of RAM. dream.py now loads the UNet and VAE one at a time straight
onto the GPU, keeps TensorFlow out of the process, and prints RAM/VRAM free at
each stage (`pip install psutil` to see RAM). If it still dies:

- `echo $LASTEXITCODE` in PowerShell right after (e.g. -1073741819 = access violation),
- check `ollama ps` - a loaded Ollama model holds RAM/VRAM,
- try `--offload`,
- quick test without the full film: `python dream.py --run runs/qwen17 --start dog --max-frames 2`.

## Status

- Stages 1-3 have run on the real models (above); the film has not rendered yet.
  The code is also tested on CPU on **tiny random Qwen3 models** (`tests/`):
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
