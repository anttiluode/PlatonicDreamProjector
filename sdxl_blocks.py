"""SDXL text conditioning split into the paper's five blocks (Sec. J).

SDXL conditions its UNet on the penultimate hidden states of two CLIP text
encoders (768 + 1280 dims, concatenated) plus the pooled embedding of the
second encoder. For the prompt "a photo of a <word>" the paper splits this into

    0  enc1 word tokens      (768)   mean over the word's token positions
    1  enc1 EOT + padding    (768)   mean over positions from the end token on
    2  enc2 word tokens      (1280)
    3  enc2 EOT + padding    (1280)
    4  enc2 pooled           (1280)

and fits one map per block. Steering adds each block's mapped direction to
every position of that block (the 5 prefix tokens "<bos> a photo of a" are
never touched):

    e_j <- e_j + alpha * m_j * delta_j / |delta_j|                  (Eq. S14)

m_j is the median distance between two words' block-j vectors, so alpha counts
"typical class distances" (paper: alpha = 1.5 for maps, 2 for SDXL's own vector).
"""

import numpy as np
import torch

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
BLOCKS = ["enc1_word", "enc1_eot", "enc2_word", "enc2_eot", "pooled"]
PREFIX = "a photo of a"


def prompt_for(word):
    return f"{PREFIX} {word}"


class SDXLText:
    """The two SDXL text encoders, computing conditioning exactly as diffusers does."""

    def __init__(self, tok1, tok2, enc1, enc2, device):
        self.tok1, self.tok2, self.enc1, self.enc2, self.device = tok1, tok2, enc1, enc2, device
        self.n_prefix = len(tok1(PREFIX, add_special_tokens=False).input_ids)

    @classmethod
    def load(cls, device, dtype=None, repo=SDXL):
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
        kw = {"dtype": dtype}
        try:
            enc1 = CLIPTextModel.from_pretrained(repo, subfolder="text_encoder", **kw)
            enc2 = CLIPTextModelWithProjection.from_pretrained(repo, subfolder="text_encoder_2", **kw)
        except TypeError:
            enc1 = CLIPTextModel.from_pretrained(repo, subfolder="text_encoder", torch_dtype=dtype)
            enc2 = CLIPTextModelWithProjection.from_pretrained(repo, subfolder="text_encoder_2", torch_dtype=dtype)
        tok1 = CLIPTokenizer.from_pretrained(repo, subfolder="tokenizer")
        tok2 = CLIPTokenizer.from_pretrained(repo, subfolder="tokenizer_2")
        return cls(tok1, tok2, enc1.to(device).eval(), enc2.to(device).eval(), device)

    @classmethod
    def from_pipe(cls, pipe, device):
        return cls(pipe.tokenizer, pipe.tokenizer_2, pipe.text_encoder, pipe.text_encoder_2, device)

    def positions(self, prompt):
        """(word positions, first EOT position) for this prompt in the 77-token window."""
        n_all = len(self.tok1(prompt).input_ids)          # with <bos> and <eos>
        word = list(range(1 + self.n_prefix, n_all - 1))
        return word, n_all - 1

    @torch.no_grad()
    def encode(self, prompts):
        """Return prompt_embeds [B,77,2048] and pooled [B,1280] (float32, on device)."""
        embeds, pooled = [], None
        for tok, enc in ((self.tok1, self.enc1), (self.tok2, self.enc2)):
            ids = tok(prompts, padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.to(self.device)
            out = enc(ids, output_hidden_states=True)
            if pooled is None and out[0].ndim == 2:
                pooled = out[0]
            embeds.append(out.hidden_states[-2])
        return torch.cat(embeds, dim=-1).float(), pooled.float()

    @torch.no_grad()
    def blocks(self, words, batch=64):
        """Block vectors for "a photo of a <word>", shape {block: [K, d_j]}."""
        out = {b: [] for b in BLOCKS}
        for i in range(0, len(words), batch):
            chunk = words[i:i + batch]
            prompts = [prompt_for(w) for w in chunk]
            E, P = self.encode(prompts)
            for k, p in enumerate(prompts):
                wpos, eot = self.positions(p)
                e1, e2 = E[k, :, :768], E[k, :, 768:]
                out["enc1_word"].append(e1[wpos].mean(0))
                out["enc1_eot"].append(e1[eot:].mean(0))
                out["enc2_word"].append(e2[wpos].mean(0))
                out["enc2_eot"].append(e2[eot:].mean(0))
                out["pooled"].append(P[k])
        return {b: torch.stack(v).cpu().numpy() for b, v in out.items()}


def median_pair_distance(Y, n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Y), size=min(n, len(Y)), replace=False)
    Z = Y[idx]
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    return float(np.median(D[np.triu_indices(len(Z), 1)]))


def steer(E, P, wpos, eot, deltas, steps):
    """Add steps[j] * deltas[j]/|deltas[j]| to block j. E: [77,2048], P: [1280] (cloned)."""
    E, P = E.clone(), P.clone()
    slots = {
        "enc1_word": (E, wpos, slice(0, 768)),
        "enc1_eot": (E, list(range(eot, E.shape[0])), slice(0, 768)),
        "enc2_word": (E, wpos, slice(768, 2048)),
        "enc2_eot": (E, list(range(eot, E.shape[0])), slice(768, 2048)),
    }
    for b in BLOCKS:
        d = torch.as_tensor(deltas[b], dtype=E.dtype, device=E.device)
        n = d.norm()
        if n < 1e-12 or steps[b] == 0:
            continue
        u = steps[b] * d / n
        if b == "pooled":
            P += u.to(P.dtype)
        else:
            T, pos, sl = slots[b]
            T[pos, sl] += u
    return E, P
