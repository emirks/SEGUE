### SEGUE: Visual Signal as Exclusive Guidance for One-Shot Transition Effect Generation - Official Repo

[Emir Kisa](https://emirkisa.com)<sup>1</sup>, [Victor Escorcia](https://escorciav.github.io)<sup>2</sup>, [Junho Kim](https://jhkim0911.github.io)<sup>1</sup>, [Alexander Schwing](https://www.alexander-schwing.de)<sup>1</sup>, [Ozgur Kara](https://karaozgur.com/)<sup>1†</sup>, [James Matthew Rehg](https://rehg.org)<sup>1†</sup>

<sup>1</sup>University of Illinois Urbana-Champaign &nbsp; <sup>2</sup>MacondoLabs &nbsp;&nbsp; <sup>†</sup>Joint last authors

<a href='https://segue-video.github.io/'><img src='https://img.shields.io/badge/Project-Page-green'></a>
<a href='#'><img src='https://img.shields.io/badge/ArXiv-coming%20soon-red'></a>
<a href='https://huggingface.co/emirkisa/SEGUE'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow'></a>
<a href='https://segue-video.github.io/supp/'><img src='https://img.shields.io/badge/Results-Gallery-orange'></a>
[![GitHub](https://img.shields.io/github/stars/emirks/SEGUE?style=social)](https://github.com/emirks/SEGUE)

![Visitors](https://api.visitorbadge.io/api/visitors?path=https%3A%2F%2Fgithub.com%2Femirks%2FSEGUE&label=visitors&countColor=%23263759)

![teaser](assets/teaser.gif)
(Note that the videos on GitHub are heavily compressed. The full videos are available on the [project page](https://segue-video.github.io/).)

## Abstract
<b>TL;DR:</b> Show SEGUE a transition effect in one reference clip, and it generates that effect between any two video clips. It reads the effect strictly from the visual reference, with no effect description in the prompt, and one model covers both two-sided transitions and single-sided visual effect transfer.

<details><summary>Click for the full abstract</summary>

> One-Shot Transition Effect Generation (TEG) aims to bridge two video clips using a transition effect provided in a reference clip. However, existing methods learn a text shortcut: they rely heavily on prompts with detailed effect descriptions, and the visual transition signal loses its weight. We present SEGUE, a framework designed to read the transition strictly from the visual demonstration via two key mechanisms: i) **Visual reference isolation** during training, pairing inputs with effect-free neutral prompts and applying a one-way attention mask that keeps the reference independent of the target; and ii) **Null-reference guidance** at inference, which defines the unconditional path as a dissolve of the reference endpoints—adding no motion or material of its own—to isolate and amplify the visual transition effect. SEGUE flexibly supports endpoints that are video clips, static images, or absent, unifying two-sided TEG and single-sided visual effect transfer within a single model. We also introduce the SEGUE-Benchmark, a cross-paired dataset of 1,692 transition classes and 56,368 training pairs spanning creative presets, parametric procedural transitions, and visual effects. On held-out effects, SEGUE outperforms baselines adapted to TEG and previous visual effect transfer methods even without a detailed effect description in the prompt, serving as the first open-source framework for one-shot TEG.
</details>

<br>

**Features**:
- *One-shot: a single reference clip specifies the effect, with no per-effect training*
- *No effect description in the prompt: the prompt only captions the two scenes*
- *Endpoints can be video clips, static images, or absent (two-sided TEG and single-sided visual effect transfer in one model)*
- *Null-reference guidance amplifies the effect without leaking the reference's own scenes*
- *Built on [LTX-2](https://github.com/Lightricks/LTX-2) 19B as a rank-128 IC-LoRA*

## Updates
- [10/2026] Project page, code, and adapter weights are released.

### TODO
- [ ] Release the paper on arXiv
- [ ] Release SEGUE-Benchmark
- [X] Release inference and training code
- [X] Release the SEGUE adapter weights

## Installation and Inference

### Setup Environment
```shell
git clone https://github.com/emirks/SEGUE.git
cd SEGUE
uv sync --frozen            # the LTX-2 environment (see README_LTX2.md for GPU/attention notes)
source .venv/bin/activate
```

Weights (each under its own license, see `THIRD_PARTY_NOTICES.md`):

| what | where |
|---|---|
| LTX-2 19B dev checkpoint `ltx-2-19b-dev.safetensors` | [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) |
| Gemma text encoder `gemma-3-12b-it-qat-q4_0-unquantized` | [google](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) (accept the Gemma terms) |
| SEGUE adapter `segue_iclora_r128.safetensors` (1.3 GB) | [emirkisa/SEGUE](https://huggingface.co/emirkisa/SEGUE), downloaded automatically by `segue.infer` |

```shell
export LTX_MODEL=/path/to/ltx-2-19b-dev.safetensors
export LTX_GEMMA=/path/to/gemma-3-12b-it-qat-q4_0-unquantized
```

### Inference
```shell
python -m segue.infer \
  --reference demo.mp4 \
  --start start.mp4 --start-caption "A hiker in a purple shirt walks across a rocky mountain slope" \
  --end   end.mp4   --end-caption   "A woman in a red jacket poses against a blue studio backdrop" \
  --out out.mp4
```

- `--reference`: the clip that shows the effect (the paper's clips are 121 frames, 480×640, 24 fps; other sizes are resized and center-cropped).
- `--start` / `--end`: video clips or images. The model gets the first 9 frames of the start clip and the last 9 of the end clip (`segue/windows.py`); an image contributes one frame. Omit `--end` for single-sided transfer.
- Captions describe the scenes, **not the effect**; the prompt becomes `"{start}. sksz. {end}."`, where `sksz` is the neutral token that marks the transition slot in training.
- Null-reference guidance: `--w 6` (paper), `--null-kind endpoint_only` (paper). `--w 1` turns it off. The other null kinds are the paper's ablations.
- Other knobs: `--steps 30 --guidance 4 --stg 1 --seed 42 --width 480 --height 640 --frames 121`. Null-reference guidance runs the model twice per step; one 121-frame clip takes about a minute on an H100 and needs ~60 GB of GPU memory with the 19B backbone in bf16.

### Training
Training follows the LTX-2 trainer with a **sample list** instead of a directory of latents: `segue/DATA.md` documents the row format and the five tensors per sample (latents, reference latents, isolation-encoded endpoint anchors, text embeddings, endpoint masks). SEGUE-Benchmark will be released in that form.

```shell
# stage 1: 10,000 steps, 8 GPUs x 1 sample (paper run)
accelerate launch --num_processes 8 packages/ltx-trainer/scripts/train.py segue/configs/train_stage1.yaml
# stage 2: +1,000 steps from stage-1 step 10,000 with the WSD schedule (the released adapter)
accelerate launch --num_processes 4 packages/ltx-trainer/scripts/train.py segue/configs/train_stage2.yaml
```

Edit the `/path/to/...` placeholders and the validation samples in the configs. Key settings: rank 128 / alpha 128 on q, k, v, out of self- and cross-attention and both FFN projections of every block; `attention: one_way` on the reference condition; lr 1e-4 (linear decay to 1e-5, no warmup); bf16; effective batch 8; `shifted_logit_normal` timesteps. The trainer asserts the stratum mix at start and fails closed on any missing file.

## Dataset

SEGUE-Benchmark will be released soon.

## Examples
Each example shows the reference clip, the given start (and end) clip, and SEGUE's output, all time-aligned: the output opens on the start clip, carries the effect of the reference, and closes on the end clip when one is given. The prompt never describes the effect.

<table>
<tr>
  <td><img src="assets/teg_shadow_smoke.gif"></td>
  <td><img src="assets/teg_fire_lava.gif"></td>
</tr>
<tr>
  <td width=50% style="text-align:center;">Shadow smoke</td>
  <td width=50% style="text-align:center;">Fire lava</td>
</tr>
<tr>
  <td><img src="assets/teg_flying_camera.gif"></td>
  <td><img src="assets/teg_water_bending.gif"></td>
</tr>
<tr>
  <td width=50% style="text-align:center;">Flying camera</td>
  <td width=50% style="text-align:center;">Water bending</td>
</tr>
<tr>
  <td><img src="assets/teg_flame.gif"></td>
  <td><img src="assets/teg_earth_wave.gif"></td>
</tr>
<tr>
  <td width=50% style="text-align:center;">Flame</td>
  <td width=50% style="text-align:center;">Earth wave</td>
</tr>
<tr>
  <td><img src="assets/vfx_portal.gif"></td>
  <td><img src="assets/vfx_animalization.gif"></td>
</tr>
<tr>
  <td width=50% style="text-align:center;">Portal</td>
  <td width=50% style="text-align:center;">Animalization</td>
</tr>
<tr>
  <td><img src="assets/vfx_train_rush.gif"></td>
  <td><img src="assets/vfx_earth_element.gif"></td>
</tr>
<tr>
  <td width=50% style="text-align:center;">Train rush</td>
  <td width=50% style="text-align:center;">Earth element</td>
</tr>
<tr>
  <td><img src="assets/vfx_super_fast_run.gif"></td>
  <td><img src="assets/vfx_chest_erupting_shield.gif"></td>
</tr>
<tr>
  <td width=50% style="text-align:center;">Super fast run</td>
  <td width=50% style="text-align:center;">Chest erupting shield</td>
</tr>
</table>

Many more results, including comparisons with previous work, are in the [results gallery](https://segue-video.github.io/supp/).

## What is where
```
packages/ltx-core, packages/ltx-trainer   LTX-2 (fork) + the SEGUE modifications (LTX-2 Community License)
segue/infer.py                            inference CLI (one sample: reference + endpoints -> clip)
segue/windows.py                          the endpoint window rule (9 start frames, last 9 end frames, 1 for images)
segue/configs/                            the paper's two training configs
segue/DATA.md                             training-data format
MODIFICATIONS.md                          every changed/added file vs upstream LTX-2
THIRD_PARTY_NOTICES.md                    licenses of what this builds on
README_LTX2.md                            the upstream LTX-2 README (environment, GPUs, attention backends)
```

## License
- `packages/` (LTX-2 and our modifications to it): [LTX-2 Community License Agreement](LICENSE).
- `segue/` (our tools): [Apache-2.0](segue/LICENSE).
- The adapter weights: LTX-2 Community License, **non-commercial research use** because of the training data's terms; see the [model card](https://huggingface.co/emirkisa/SEGUE).

## Citation
```
@article{kisa2026segue,
  title={SEGUE: Visual Signal as Exclusive Guidance for One-Shot Transition Effect Generation},
  author={Kisa, Emir and Escorcia, Victor and Kim, Junho and Schwing, Alexander and Kara, Ozgur and Rehg, James Matthew},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements
Built on [LTX-2](https://github.com/Lightricks/LTX-2) by Lightricks. The one-way reference attention follows the reference attention of [VFXMaster](https://github.com/libaolu312/VFXMaster).
