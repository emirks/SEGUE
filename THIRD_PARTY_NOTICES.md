# Third-party notices

| component | use | license / terms |
|---|---|---|
| [LTX-2](https://github.com/Lightricks/LTX-2) (Lightricks) — `packages/`, and the `ltx-2-19b-dev` weights the adapter is applied to | base model, trainer and inference stack; this repository is a fork | [LTX-2 Community License Agreement](LICENSE) |
| [Gemma 3](https://ai.google.dev/gemma) (Google) | LTX-2's text encoder, downloaded separately by the user | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) |
| [PEFT](https://github.com/huggingface/peft), [safetensors](https://github.com/huggingface/safetensors), [huggingface_hub](https://github.com/huggingface/huggingface_hub) | LoRA application, weight files, adapter download | Apache-2.0 |
| [PyTorch](https://pytorch.org), [PyAV](https://github.com/PyAV-Org/PyAV), [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | runtime, video I/O | BSD-3 / BSD-3 / BSD-2 (bundles FFmpeg, LGPL/GPL) |
| [VFXMaster](https://github.com/libaolu312/VFXMaster) (Li et al., 2025) | the one-way reference attention rule is adapted from its reference attention; no code is used | — |

The SEGUE adapter weights are published separately at
[huggingface.co/emirkisa/SEGUE](https://huggingface.co/emirkisa/SEGUE) under the LTX-2 Community
License, for non-commercial research use; the model card lists the training-data sources and
their terms.

Files under `segue/` are © 2026 the SEGUE authors, Apache-2.0 (`segue/LICENSE`). Everything under
`packages/` is LTX-2 and the SEGUE authors' modifications to it, under the LTX-2 Community License.
