# Training data format

SEGUE trains from a **sample list**: one JSONL file whose rows name, for every training pair, the
five pre-encoded tensors the trainer reads (`data.sample_list` in the configs). The trainer's
`SampleListDataset` loads exactly the files the rows name and fails closed on any missing file; the
`StratifiedEpochSampler` realises the stratum mix (`data.stratum_weights_pct`) without duplicating
files. Nothing is globbed.

SEGUE-Benchmark will be released in this form (link in the README once public).

## One row

```json
{"id": "S2a/op_0123/s2_0023_c00__ref_s2_0023_c07",
 "stratum": "S2a", "group": "op_0123",
 "target": "s2_0023_c00", "reference": "s2_0023_c07",
 "sided": "two", "caption_key": "866e93fca30437fe", "shape": [16, 20, 15],
 "paths": {"latents":            "encodes/S2a/latents/s2_0023_c00.pt",
           "reference_latents":  "encodes/S2a/latents/s2_0023_c07.pt",
           "cond_clean_latents": "encodes/S2a/cond_clean/s2_0023_c00.pt",
           "conditions":         "conditions/by_caption/866e93fca30437fe.pt",
           "masks":              "masks/f16_h20_w15_p2_twosided.pt"}}
```

| field | meaning |
|---|---|
| `stratum` | sampler stratum; the weights in the config are keyed by it |
| `group` | the transition class; target and reference are two videos of the same class on different endpoints |
| `sided` | `two` (start + end given), `one` (start given, end absent) |
| `shape` | latent grid (F, H, W) of the target; the mask must have F·H·W elements |
| `paths.*` | relative to the directory holding `samples.jsonl`; the keys match `*_dir` in the config |

## The five tensors

| key | what | how |
|---|---|---|
| `latents` | full-video VAE encode of the target `{latents, num_frames, height, width, fps}` | `packages/ltx-trainer/scripts/process_videos.py` |
| `reference_latents` | the same for the reference clip | same |
| `cond_clean_latents` | copy of `latents` whose **last latent frame** is replaced by a standalone encode of the target's last 9 pixel frames (two-sided) — a bitwise copy for one-sided samples | the window rule in `segue/windows.py`; see the causal-VAE note below |
| `conditions` | Gemma text embedding of the caption | `scripts/process_captions.py` |
| `masks` | float32 vector of F·H·W, 1 on conditioned tokens: the first P latent frames (P = 2 for a 9-frame start window, 1 for a frame-0 anchor) and the last latent frame when two-sided | generated per (shape, sidedness) |

**Causal-VAE note.** The LTX-2 video VAE is temporally causal: the last latent frame of a full-clip
encode depends on the clip's middle. If the end anchor were sliced from the full encode, training
would condition on middle content the model never receives at generation time (measured
rel-L2 0.28 vs the standalone encode). `cond_clean_latents` is that standalone encode; inference
cuts the same 9-frame window (`segue/windows.py`). The start anchor is clean by causality.

## Captions

Every caption describes the endpoint scenes only and puts the neutral token `sksz` in the
transition slot: `"{start scene}. sksz."` (one-sided) or `"{start scene}. sksz. {end scene}."`
(two-sided). No caption names or describes the effect; the model must read it from the reference.
