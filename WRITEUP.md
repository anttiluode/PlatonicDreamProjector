# Platonic Dream Projector — write-up, Dec 2 2026

One morning's run of experiments, from a paper to a binding test.
Antti Luode (PerceptionLab) with Claude (Opus 5.5) and Sol (ChatGPT).
Hardware: one RTX 3060 (12 GB), Windows.

## 1. Starting point

Murphy & Brostow (arXiv 2611.33304, Nov 2026) show that the **J-lens vectors**
of different models — the direction at a hidden layer that most raises a given
output, `v_t = J_l^T u_t` — have nearly the same geometry across language,
vision and video models, so one rotation fitted on some words carries steering
vectors from a text-only LM into SDXL, Qwen3-VL or a text-free ViT.

Our question: if that geometry is shared, can a walk through one model's J-space
be *watched* in another model? A walker moves through **Qwen3-1.7B**'s J-space;
**SDXL** draws where it is, frame by frame, on one fixed noise seed.

## 2. The bridge works (and replicates the paper on a new pair)

| check | result |
|---|---|
| Qwen J-lens at layer 23 (87% depth), 387 single-token nouns | steering with its own vector makes the target top-1 for **40/40** words (unsteered 0/40) |
| map Qwen J-space → SDXL's 5 conditioning blocks, tested on 58 held-out words | rotated vector lands nearest SDXL's own vector for the same word **93–100%** top-1 (chance 1.7%, shuffled map 0–2%) |
| rotation vs ridge (best linear map) | ridge has higher cosine (0.41–0.61 vs 0.34–0.48); the rotation is as good or better at retrieval |

## 3. "Tire the thought, not the word" (Sol's idea)

A walker with fatigue on J-space *directions* vs fatigue on *words*. Measured in
SDXL's own CLIP space (a model the walker never saw), against word fatigue made
noisier by temperature, at matched coherence: thought-fatigue repeats less by
+0.005 to +0.015 (one setting −0.009). Small and consistent, about the size of
walk-to-walk noise. Not a clear win yet.

## 4. What SDXL draws along a walk

![dog to beetle, ridge](runs/qwen17/dog_words_ridge_all_thought_s7_095000/contact_sheet.jpg)

* The meaning transfers: coffee beans appear at the "coffee" frame, beetles at
  the "beetle" frames; with ridge the beetle is a real photo on a hand.
* Some frames lose the "photo" and become stripes or tiling.

Hand-made paths sorted out when that happens:

![dog horse goat eagle](runs/qwen17/dog_words_ridge_all_thought_s7_101226/contact_sheet.jpg)

**Things** (dog → horse → goat → eagle): one animal in every frame. Identity
**flips** between the 1/3 and 2/3 frames, while colour and setting **flow**
(the cream dog becomes a palomino horse and a white goat; the paddock stays).

![dog sand snow honey](runs/qwen17/dog_words_ridge_all_thought_s7_101849/contact_sheet.jpg)

**Stuff** (sand, snow, honey): no objects, no broken stripes — the frame is
filled by the material (ripples, slopes, honeycomb).

Reading: what gets drawn follows the size of one unit of the concept against the
frame — frame-sized unit → one object; sub-pixel unit → a field; a few-percent
unit (bean, cup, comb cell) → repeats. Broken stripes appeared only when
blending concepts of very different unit size (dog ↔ coffee).

## 5. Ensembles: averaging identities gives one prototype, not a herd

![ensemble](runs/qwen17/dog_words_ridge_all_thought_s7_104122/contact_sheet.jpg)

`dog → dog+horse+goat+cow → horse+cow+sheep+pig+goat → farm` (a `+` waypoint is
the centroid). In Qwen's J-space a sibling centroid shrinks to ~0.63 of a word's
length and points at the shared kind. SDXL draws it as **one** animal: a
dog–pony chimera on the way, then a single "farm animal" (cow body, horse-like
forelock), whose face turns sheep-like exactly at the frame where Qwen's nearest
word to the centroid switches from *cow* to *sheep*. Only "farm" becomes a place.

This lined up with Wutz, Zazio & Weisz (J Neurosci 2020): parietal alpha bursts
mark **object individuation** (up to ~4 items) versus **ensemble** coding, and
individuation breaks down above capacity. A one-noun prompt is a one-slot bus,
so an ensemble can only arrive as a centroid.

## 6. Scene mode: several addressed slots — the binding test

`scene.py`: prompt `"a photo of a horse and a woman on a farm"`. Each noun slot
gets its own rotated Qwen push in its own token positions. Changes are applied
one after another and kept: horse → cow, woman → man, farm → beach. Optionally
the same change is also pushed into the **sentence-level summary** (CLIP's
end-of-text/padding states and pooled vector, which see the whole sentence).
Each film ends with the start and end prompts rendered natively on the same seed.

### Run A — ridge, global summary pushed (combined)

![scene ridge global on](runs/qwen17/scenes/horse_woman_farm_ridge_gon-sum_s7_111611/contact_sheet.jpg)

* horse → cow: clean. The horse becomes a cow at 2/3; the woman stays the same
  woman, same pose and smile. **Binding holds for the first change.**
* woman → man: **the man goes to the wrong thing.** In frames 5–6 the woman turns her back to
  the camera (her face is hidden — the identity is left ambiguous rather than
  changed), and the **cow grows horns**: the "male" part of the push is bound to
  the cow — a bull. Antti's reading, "cow + man = male cow", is exactly this.
* farm → beach: the setting moves to a lakeshore, then a beach; the person
  disappears.

### Run B — ridge, slot tokens only (no global push)

![scene ridge global off](runs/qwen17/scenes/horse_woman_farm_ridge_goff-sum_s7_112136/contact_sheet.jpg)

* horse → cow still happens, at the same frame — **an addressed slot alone can
  change an object's identity** in a multi-object sentence.
* The cow **never grows horns**: with no shared summary, nothing leaks.
* woman → man **does not transform the woman**. She stays, the whole way. In
  frame 8 a blurry **man appears in the background, walking away** — a *second*
  person. The slot says "man", the untouched summary still says "woman", and
  SDXL resolves the conflict by drawing **both**: it individuates a new entity
  instead of changing the existing one. The earlier contents were carried.
* farm → beach barely moves until the last frame — the setting lives mostly in
  the sentence-level summary, not in the "farm" token.

### Run C — SDXL's own vectors (upper bound), global pushed

![scene own](runs/qwen17/scenes/horse_woman_farm_own_gon-sum_s7_112502/contact_sheet.jpg)

* The woman **does become a man**: androgynous at 2/3, then a bearded man, who
  stays through the move to the beach.
* So the transformation is possible in SDXL; with Qwen's translated vector it
  failed. Not because the translation is poor overall — ridge(v_man − v_woman)
  points along SDXL's own (y_man − y_woman) at cos 0.77–0.90 per block, about
  as well as horse → cow (0.81–0.89), and both changes have the same push
  length. The remaining ~10–20% matters for a narrow attribute like gender,
  and in Run A the part that did arrive was bound to the cow.

### Native references

* Start prompt: the same horse-and-woman scene as frame 0.
* End prompt, *"a photo of a cow and a man on a beach"*, typed as plain text:
  **only a cow** — SDXL drops the man on this seed by itself. So the person
  vanishing at the beach in Runs A and C is SDXL's own behaviour, not the steering.

## 7. What the scene runs show

| | sentence-level summary pushed | addressed slot only |
|---|---|---|
| object identity (horse → cow) | changes | changes |
| attribute of a person (woman → man), translated | leaks to the wrong object (horned cow) | does not change; a second person appears |
| attribute, SDXL's own vector | changes correctly | — |
| context (farm → beach) | changes | barely |

Two mixing routes inside one receiver behave differently:

* The **shared summary** carries context and global identity — and is where
  **binding errors** happen: an attribute pushed through it attaches to
  whichever entity SDXL finds most compatible.
* The **addressed slot** keeps changes local — no leakage — but it is weak
  against a summary that still says the old thing, and the conflict was resolved
  by **individuation**: a new entity next to the old one.

That is a small, concrete version of the "mixing matrix" picture from the
morning's discussion: persistent context, addressed entities, and a mixer that
can either change a thing, bind its change to a neighbour, or make a new thing.

## 8. Honest limits

* One seed (7), one scene, one run per condition. These are observations, not
  statistics.
* All scene words were in the set the maps were fitted on; this tests binding,
  not generalization (that is the held-out check in §2).
* "Unit size" and "individuation" are readings of a handful of films.
* The first scene run (`ridge_gon_s7_105902`) stacked one full global push per
  changed slot; it was fixed to one combined push. Both runs look nearly the
  same until the second change, where the fixed version grows the horns one
  frame earlier.

## 9. Next

* Several seeds per condition, and a cheap automatic scorer (does the frame
  contain a man / a cow / horns?) so the binding table gets numbers.
* Push a person attribute into the person's slot **and** a small, matched amount
  into the summary — find the mix where the woman changes without the cow
  catching it.
* Counting: 1, 2, 4, 8 addressed animal slots, to see whether SDXL has its own
  individuation capacity knee.

Files: `jlens.py`, `fit_maps.py`, `walker.py`, `compare_fatigue.py`,
`dream.py`, `scene.py`; all runs under `runs/qwen17/`.
