#!/usr/bin/env python3
"""SEGUE inference — one-shot transition effect generation with null-reference guidance.

    python -m segue.infer \
        --reference demo.mp4 \
        --start start.mp4 --start-caption "A hiker walks across a rocky slope" \
        --end end.mp4     --end-caption   "A woman poses against a blue studio backdrop" \
        --out out.mp4

The reference clip shows the transition effect. The start and end endpoints are video clips,
static images, or (for the end) absent. The model reads the effect from the reference alone:
captions describe the endpoint scenes only, never the effect.

Weights: the LTX-2 19B dev checkpoint and the Gemma text encoder (both from Lightricks/LTX-2 on
Hugging Face, under their own licenses) and the SEGUE adapter (downloaded from emirkisa/SEGUE
when --adapter is not given).

Paper setting (default here): 30 steps, text guidance 4, STG 1 on block 29, null-reference
guidance w = 6 with the `endpoint_only` null, 480x640 portrait, 121 frames at 24 fps.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

from ltx_trainer.config import (
    PrefixConditionConfig,
    ReferenceConditionConfig,
    SuffixConditionConfig,
    ValidationConfig,
    ValidationSample,
)
from ltx_trainer.model_loader import load_transformer
from ltx_trainer.progress import TrainingProgress
from ltx_trainer.validation_runner import ValidationRunner

from segue.windows import (
    IMAGE_PREFIX_FRAMES,
    PX_PREFIX,
    SUFFIX_GEN_FRAMES,
    cut_end_window,
    cut_start_window,
    is_image,
    still_clip,
)

HF_ADAPTER_REPO = "emirkisa/SEGUE"
HF_ADAPTER_FILE = "segue_iclora_r128.safetensors"

#: the neutral token that marks the transition slot in every training caption
TOKEN = "sksz"

#: LoRA placement of the released adapter (every transformer block)
TARGET_MODULES = [
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
    "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
    "ff.net.0.proj", "ff.net.2",
]

NULL_KINDS = ["endpoint_only", "crossfade", "vae_lerp", "identity", "target_x0", "hold_swap", "hold_start"]


def build_prompt(start_caption: str, end_caption: str | None) -> str:
    """`{start}. sksz.` for one-sided, `{start}. sksz. {end}.` for two-sided — the training grammar."""
    prompt = f"{start_caption.strip().rstrip('.')}. {TOKEN}."
    if end_caption:
        prompt += f" {end_caption.strip().rstrip('.')}."
    return prompt


def resolve_adapter(path: str | None) -> Path:
    if path:
        return Path(path)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    return Path(hf_hub_download(HF_ADAPTER_REPO, HF_ADAPTER_FILE))


def load_segue(model_path: Path, adapter_path: Path, rank: int, alpha: int, device: torch.device):
    transformer = load_transformer(model_path, device="cpu", dtype=torch.bfloat16)
    transformer = get_peft_model(
        transformer,
        LoraConfig(r=rank, lora_alpha=alpha, target_modules=TARGET_MODULES, lora_dropout=0.0, init_lora_weights=True),
    )
    state = {k.replace("diffusion_model.", "", 1): v for k, v in load_file(str(adapter_path)).items()}
    set_peft_model_state_dict(transformer.get_base_model(), state)
    return transformer.to(device).eval()


def make_sample(args: argparse.Namespace, work: Path) -> ValidationSample:
    conds = []
    # start endpoint: first 9 frames of a clip, or one frame of a static image
    if is_image(args.start):
        start_clip = still_clip(args.start, work / "start_window.mp4")
        prefix_frames = args.prefix_frames or IMAGE_PREFIX_FRAMES
    else:
        start_clip = cut_start_window(args.start, work / "start_window.mp4")
        prefix_frames = args.prefix_frames or PX_PREFIX
    conds.append(PrefixConditionConfig(video=str(start_clip), num_frames=prefix_frames))
    # end endpoint (optional): last 9 frames of a clip (8 consumed), or a static image
    if args.end:
        if is_image(args.end):
            end_clip = still_clip(args.end, work / "end_window.mp4")
        else:
            end_clip = cut_end_window(args.end, work / "end_window.mp4")
        conds.append(SuffixConditionConfig(video=str(end_clip), num_frames=SUFFIX_GEN_FRAMES))
    # the reference: the whole demonstration clip, one-way attention, never in the output
    conds.append(ReferenceConditionConfig(
        video=str(args.reference), downscale_factor=1, temporal_scale_factor=1,
        attention="one_way", include_in_output=False, dcg_null_video=None,
    ))
    prompt = args.prompt or build_prompt(args.start_caption, args.end_caption if args.end else None)
    return ValidationSample(prompt=prompt, conditions=conds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, help="reference clip showing the transition effect")
    ap.add_argument("--start", required=True, help="start endpoint: video clip or image")
    ap.add_argument("--end", default=None, help="end endpoint: video clip or image; omit for single-sided")
    ap.add_argument("--start-caption", default=None, help="plain description of the start scene (no effect)")
    ap.add_argument("--end-caption", default=None, help="plain description of the end scene (no effect)")
    ap.add_argument("--prompt", default=None, help="full prompt override (normally built from the captions)")
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--model", default=os.environ.get("LTX_MODEL"), help="ltx-2-19b-dev.safetensors")
    ap.add_argument("--text-encoder", default=os.environ.get("LTX_GEMMA"), help="Gemma text-encoder directory")
    ap.add_argument("--adapter", default=os.environ.get("SEGUE_ADAPTER"), help="SEGUE adapter .safetensors (default: download)")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--w", type=float, default=6.0, help="null-reference guidance weight (1 = off)")
    ap.add_argument("--null-kind", default="endpoint_only", choices=NULL_KINDS)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=4.0, help="text guidance scale")
    ap.add_argument("--stg", type=float, default=1.0, help="spatio-temporal guidance scale")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--frames", type=int, default=121, help="output frames, 8k+1")
    ap.add_argument("--prefix-frames", type=int, default=None, help="override the start window (9 for clips, 1 for images)")
    ap.add_argument("--workdir", default=None, help="keep intermediate files here (default: temporary)")
    args = ap.parse_args()

    if not args.prompt and not args.start_caption:
        ap.error("give --start-caption (and --end-caption for two-sided) or --prompt")
    if not args.model or not args.text_encoder:
        ap.error("--model and --text-encoder (or LTX_MODEL / LTX_GEMMA) are required")

    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="segue_"))
    work.mkdir(parents=True, exist_ok=True)
    sample = make_sample(args, work)
    print(f"[segue] prompt: {sample.prompt}")
    print(f"[segue] conditions: {[c.type for c in sample.conditions]}  w={args.w} null={args.null_kind} seed={args.seed}")

    cfg = ValidationConfig(
        samples=[sample], video_dims=(args.width, args.height, args.frames), frame_rate=24.0, seed=args.seed,
        inference_steps=args.steps, guidance_scale=args.guidance, stg_scale=args.stg, stg_blocks=[29], stg_mode="stg_v",
        generate_audio=False,
        dcg_scale=None if args.w == 1.0 else args.w, dcg_null_kind=args.null_kind,
    )
    cfg.dcg_use_null_as_reference = False
    cfg.dcg_rescale = 0.0

    device = torch.device("cuda")
    runner = ValidationRunner(config=cfg, model_path=Path(args.model), text_encoder_path=Path(args.text_encoder))
    transformer = load_segue(Path(args.model), resolve_adapter(args.adapter), args.rank, args.alpha, device)

    saved = runner.run(transformer=transformer, step=0, output_dir=work / "run", device=device,
                       progress=TrainingProgress(enabled=True, total_steps=1), work_items=[(0, True)])
    assert saved, "no output produced"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(saved[0][1]), str(out))
    if not args.workdir:
        shutil.rmtree(work, ignore_errors=True)
    print(f"[segue] wrote {out}")


if __name__ == "__main__":
    main()
