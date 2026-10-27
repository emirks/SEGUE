# Modified by the SEGUE authors (2026). Changes are described in MODIFICATIONS.md at the repository root.
"""Self-contained validation runner for LTX-2 training.
Encapsulates all validation concerns: model loading, embedding caching,
conditioning media encoding, sample generation (denoising + decoding),
output saving, and W&B logging.
The trainer only needs to call ``run()`` with the current transformer state.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from einops import rearrange
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF  # noqa: N812
from torchvision.transforms.functional import to_tensor

from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.guiders import CFGGuider, STGGuider
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
from ltx_core.conditioning.types.mask_cond import VideoConditionByMask
from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
from ltx_core.guidance.perturbations import (
    BatchedPerturbationConfig,
    Perturbation,
    PerturbationConfig,
    PerturbationType,
)
from ltx_core.model.audio_vae.audio_vae import encode_audio as ltx_encode_audio
from ltx_core.model.transformer.modality import Modality
from ltx_core.model.transformer.model import X0Model
from ltx_core.model.video_vae import SpatialTilingConfig, TemporalTilingConfig, TilingConfig
from ltx_core.tools import AudioLatentTools, VideoLatentTools
from ltx_core.types import (
    Audio,
    AudioLatentShape,
    LatentState,
    SpatioTemporalScaleFactors,
    VideoLatentShape,
    VideoPixelShape,
)
from ltx_trainer import logger
from ltx_trainer.config import ValidationConfig, ValidationSample
from ltx_trainer.gpu_utils import free_gpu_memory_context
from ltx_trainer.model_loader import (
    load_audio_vae_decoder,
    load_audio_vae_encoder,
    load_embeddings_processor,
    load_text_encoder,
    load_video_vae_decoder,
    load_video_vae_encoder,
    load_vocoder,
)
from ltx_trainer.progress import SamplingContext, TrainingProgress
from ltx_trainer.utils import open_image_as_srgb, save_image
from ltx_trainer.video_utils import read_video, save_video

if TYPE_CHECKING:
    from ltx_core.model.transformer import LTXModel

VIDEO_SCALE_FACTORS = SpatioTemporalScaleFactors.default()
_DEFAULT_TILING = TilingConfig(
    spatial_config=SpatialTilingConfig(tile_size_in_pixels=192, tile_overlap_in_pixels=64),
    temporal_config=TemporalTilingConfig(tile_size_in_frames=48, tile_overlap_in_frames=24),
)


def _local_rank_device() -> torch.device:
    """Per-rank CUDA device for early init (before Accelerator exists).
    DDP-safe: ``LOCAL_RANK`` is set by accelerate before trainer init; loading on bare
    ``"cuda"`` would resolve to ``cuda:0`` on every rank and crash with a device mismatch.
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return torch.device(f"cuda:{local_rank}")


# =============================================================================
# Data classes
# =============================================================================


@dataclass
class CachedPromptEmbeddings:
    """Pre-computed text embeddings for a validation prompt."""

    video_context_positive: Tensor
    audio_context_positive: Tensor
    video_context_negative: Tensor | None = None
    audio_context_negative: Tensor | None = None


@dataclass
class CachedConditionMedia:
    """Pre-encoded media for a single validation condition."""

    latent: Tensor
    pixels: Tensor | None = None
    mask: Tensor | None = None
    # DCG: pre-encoded null-reference latent N_R (content-matched crossfade of the reference's
    # own endpoints), encoded through the SAME VAE path as `latent`. Present only when DCG is
    # requested for this run; None otherwise (byte-identical default).
    null_latent: Tensor | None = None


@dataclass
class CachedSampleMedia:
    """Pre-encoded conditioning media for one validation sample.
    Keyed by condition index (position in the sample's conditions list).
    """

    conditions: dict[int, CachedConditionMedia] = field(default_factory=dict)
    # DCG flavor-b (target_x0): pre-encoded pixel-dissolve of the TARGET's own endpoints
    # (prefix|crossfade|suffix), same VAE path. Present only when dcg_null_kind=='target_x0'.
    target_null_latent: Tensor | None = None


# =============================================================================
# ValidationRunner
# =============================================================================


class ValidationRunner:
    """Self-contained validation: loads models, caches media, generates samples.
    Lifecycle:
        1. ``__init__``: loads text encoder + embeddings processor, caches prompt
           embeddings, unloads both.  Loads VAE encoder, encodes conditioning media,
           unloads.  Loads VAE decoder / audio decoder / vocoder and keeps them on CPU.
        2. ``run()``: called at each validation step with the current transformer.
           Generates all samples, saves outputs, returns file paths.
    """

    def __init__(
        self,
        config: ValidationConfig,
        model_path: str | Path,
        text_encoder_path: str | Path | None,
        load_text_encoder_in_8bit: bool = False,
    ):
        self._config = config
        self._model_path = Path(model_path)

        self._video_patchifier = VideoLatentPatchifier(patch_size=1)
        self._audio_patchifier = AudioPatchifier(patch_size=1)

        self._cached_embeddings = self._cache_prompt_embeddings(text_encoder_path, load_text_encoder_in_8bit)
        self._cached_media = self._encode_conditioning_media()
        self._load_decoder_components()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    @free_gpu_memory_context(after=True)
    def run(
        self,
        transformer: "LTXModel",
        step: int,
        output_dir: Path,
        device: torch.device,
        progress: TrainingProgress,
        wandb_run: object | None = None,
        work_items: list[tuple[int, bool]] | None = None,
    ) -> list[tuple[int, Path]]:
        """Generate validation samples, save outputs, and optionally log to W&B.
        Args:
            work_items: Optional list of ``(sample_index, save_output)`` tuples for distributed
                validation. Each rank passes its assigned indices so prompts are split across
                ranks. ``save_output=False`` runs the generation but skips writing to disk; this
                is used for FSDP padding so every rank executes the same number of forwards and
                collective ops stay aligned. When ``None``, all samples are generated and saved.
        Returns:
            List of ``(sample_index, path)`` tuples for samples that were saved. Callers can
            ``gather_object`` and sort by index to reconstruct the global ordering.
        """
        samples = self._config.samples
        if not samples:
            return []

        if work_items is None:
            work_items = [(i, True) for i in range(len(samples))]
        if not work_items:
            return []

        inference_steps = self._config.inference_steps
        sampling_ctx = progress.start_sampling(num_prompts=len(work_items), num_steps=inference_steps)

        samples_dir = output_dir / "samples"
        samples_dir.mkdir(exist_ok=True, parents=True)

        results: list[tuple[int, Path]] = []

        for local_i, (sample_idx, save_output) in enumerate(work_items):
            sample = samples[sample_idx]
            sampling_ctx.start_video(local_i)

            cached_embeddings = self._cached_embeddings[sample_idx] if self._cached_embeddings else None
            cached_media = self._cached_media[sample_idx] if self._cached_media else CachedSampleMedia()

            video, audio = self._generate_sample(
                sample=sample,
                cached_embeddings=cached_embeddings,
                cached_media=cached_media,
                transformer=transformer,
                device=device,
                sampling_ctx=sampling_ctx,
            )

            if not save_output:
                continue

            dims = sample.video_dims or self._config.video_dims
            num_frames = dims[2]
            ext = "png" if num_frames == 1 else "mp4"
            out_path = samples_dir / f"step_{step:06d}_{sample_idx + 1}.{ext}"

            if video is not None:
                if num_frames == 1:
                    save_image(video, out_path)
                else:
                    save_video(
                        video_tensor=video,
                        output_path=out_path,
                        fps=self._config.frame_rate,
                        audio=audio,
                        audio_sample_rate=self._vocoder.output_sampling_rate if audio is not None else None,
                        video_format="CFHW",
                    )
                results.append((sample_idx, out_path))
            elif audio is not None:
                out_path = out_path.with_suffix(".wav")
                self._save_audio(audio, out_path)
                results.append((sample_idx, out_path))

        sampling_ctx.cleanup()

        rel_path = samples_dir.relative_to(output_dir)
        logger.info(f"🎥 Validation samples for step {step} saved in {rel_path}")

        if wandb_run is not None and results:
            self.log_to_wandb(wandb_run, [p for _, p in results], step)

        return results

    # --- Initialization: caching ---

    @torch.no_grad()
    @free_gpu_memory_context(after=True)
    def _cache_prompt_embeddings(
        self,
        text_encoder_path: str | Path | None,
        load_in_8bit: bool,
    ) -> list[CachedPromptEmbeddings]:
        """Load text encoder, encode all validation prompts, cache on CPU, then unload."""
        prompts = [s.prompt for s in self._config.samples]
        if not prompts:
            return []

        init_device = _local_rank_device()

        logger.debug("Loading text encoder for validation embedding caching...")
        text_encoder = load_text_encoder(
            gemma_model_path=text_encoder_path, device=init_device, dtype=torch.bfloat16, load_in_8bit=load_in_8bit
        )

        logger.debug("Loading embeddings processor for validation embedding caching...")
        embeddings_processor = load_embeddings_processor(
            checkpoint_path=self._model_path, device=init_device, dtype=torch.bfloat16
        )

        logger.info(f"Pre-computing embeddings for {len(prompts)} validation prompts...")
        cached: list[CachedPromptEmbeddings] = []
        neg_hs, neg_mask = text_encoder.encode([self._config.negative_prompt])[0]
        neg_out = embeddings_processor.process_hidden_states(neg_hs, neg_mask)

        for prompt in prompts:
            pos_hs, pos_mask = text_encoder.encode([prompt])[0]
            pos_out = embeddings_processor.process_hidden_states(pos_hs, pos_mask)

            cached.append(
                CachedPromptEmbeddings(
                    video_context_positive=pos_out.video_encoding.cpu(),
                    audio_context_positive=pos_out.audio_encoding.cpu(),
                    video_context_negative=neg_out.video_encoding.cpu(),
                    audio_context_negative=(
                        neg_out.audio_encoding.cpu() if neg_out.audio_encoding is not None else None
                    ),
                )
            )

        del text_encoder, embeddings_processor
        logger.debug("Validation prompt embeddings cached. Text encoder unloaded.")
        return cached

    @torch.no_grad()
    @free_gpu_memory_context(after=True)
    def _encode_conditioning_media(self) -> list[CachedSampleMedia]:
        """Load VAE encoders, encode all conditioning media, cache on CPU, then unload."""
        samples = self._config.samples
        if not samples:
            return []

        def _cond_needs_video_encoder(cond: object) -> bool:
            if getattr(cond, "type", None) in ("first_frame", "video_to_audio", "spatial_crop"):
                return True
            return getattr(cond, "video", None) is not None

        def _cond_needs_audio_encoder(cond: object) -> bool:
            if getattr(cond, "type", None) == "audio_to_video":
                return True
            return getattr(cond, "type", None) in ("prefix", "suffix", "mask", "reference") and (
                getattr(cond, "audio", None) is not None
            )

        needs_video_encoder = any(_cond_needs_video_encoder(c) for s in samples for c in s.conditions)
        needs_audio_encoder = any(_cond_needs_audio_encoder(c) for s in samples for c in s.conditions)

        if not needs_video_encoder and not needs_audio_encoder:
            return [CachedSampleMedia() for _ in samples]

        device = _local_rank_device()
        vae_encoder = None
        audio_encoder = None

        if needs_video_encoder:
            logger.debug("Loading VAE encoder for validation media encoding...")
            vae_encoder = load_video_vae_encoder(self._model_path, device="cpu", dtype=torch.bfloat16)
        if needs_audio_encoder:
            logger.debug("Loading audio VAE encoder for validation media encoding...")
            audio_encoder = load_audio_vae_encoder(self._model_path, device="cpu", dtype=torch.bfloat16)

        logger.info(f"Pre-encoding conditioning media for {len(samples)} validation samples...")
        cached: list[CachedSampleMedia] = []

        for sample in samples:
            sample_dims = sample.video_dims or self._config.video_dims
            cached.append(self._encode_sample_conditions(sample, sample_dims, vae_encoder, audio_encoder, device))

        del vae_encoder, audio_encoder
        logger.info("Validation conditioning media cached on CPU.")
        return cached

    def _encode_sample_conditions(
        self,
        sample: ValidationSample,
        dims: tuple[int, int, int],
        vae_encoder: torch.nn.Module | None,
        audio_encoder: torch.nn.Module | None,
        device: torch.device,
    ) -> CachedSampleMedia:
        """Encode all conditioning media for a single validation sample."""
        s_width, s_height, s_num_frames = dims
        sample_media = CachedSampleMedia()

        for cond_idx, cond in enumerate(sample.conditions):
            if cond.type == "first_frame":
                image = self._load_first_frame(Path(cond.image_or_video))
                latent = self._encode_image(image, s_height, s_width, vae_encoder, device)
                sample_media.conditions[cond_idx] = CachedConditionMedia(latent=latent)

            elif cond.type == "reference" and cond.video is not None:
                ref_video, _ = read_video(cond.video, max_frames=s_num_frames)
                preprocessed, pixels = self._preprocess_reference(
                    ref_video, s_height, s_width, cond.downscale_factor, cond.temporal_scale_factor
                )
                latent = self._encode_video(preprocessed, vae_encoder, device)
                # DCG: build + encode the content-matched null reference N_R through the SAME VAE
                # path, while the encoder is still resident. N_R = pixel-space crossfade of the
                # (optionally different, for the swapped arm) clip's own endpoints.
                null_latent = None
                if self._dcg_null_needed():
                    if getattr(self._config, "dcg_null_kind", "crossfade") == "vae_lerp":
                        # VAE-latent dissolve: interpolate the reference's OWN encoded latent
                        # temporal endpoints (no pixel crossfade, no re-encode). Latent-space
                        # analogue of _build_crossfade_null; distinct because the VAE is nonlinear.
                        null_latent = self._build_vae_lerp_null(latent)
                    else:
                        null_src = getattr(cond, "dcg_null_video", None) or cond.video
                        if null_src == cond.video:
                            null_pixels = pixels
                        else:
                            null_video, _ = read_video(null_src, max_frames=s_num_frames)
                            _, null_pixels = self._preprocess_reference(
                                null_video, s_height, s_width, cond.downscale_factor, cond.temporal_scale_factor
                            )
                        kind = getattr(self._config, "dcg_null_kind", "crossfade")
                        if kind == "hold_swap":
                            # HOLD-then-swap: hold the start, a short centered crossfade, hold the
                            # end. Same encode / null-slice path as crossfade below.
                            null_render = self._build_holdswap_null(
                                null_pixels, getattr(self._config, "dcg_holdswap_window", 8)
                            )  # [C, F, H, W] in [0, 1]
                        elif kind == "hold_start":
                            # START-HOLD: the reference's first frame held for every frame (static
                            # start scene, no transition, no end look). Same encode / slice path.
                            null_render = self._build_holdstart_null(null_pixels)  # [C, F, H, W] in [0, 1]
                        else:
                            null_render = self._build_crossfade_null(null_pixels)  # [C, F, H, W] in [0, 1]
                        null_latent = self._encode_video(
                            (null_render * 2.0 - 1.0).unsqueeze(0), vae_encoder, device
                        )
                sample_media.conditions[cond_idx] = CachedConditionMedia(
                    latent=latent,
                    pixels=pixels if cond.include_in_output else None,
                    null_latent=null_latent,
                )

            elif cond.type == "reference" and getattr(cond, "audio", None) is not None:
                video_duration = s_num_frames / self._config.frame_rate
                latent = self._encode_audio(cond.audio, audio_encoder, device, max_duration=video_duration)
                sample_media.conditions[cond_idx] = CachedConditionMedia(latent=latent)

            elif cond.type in ("prefix", "suffix", "mask", "spatial_crop", "video_to_audio"):
                latent = self._encode_temporal_condition_media(
                    cond=cond,
                    target_width=s_width,
                    target_height=s_height,
                    max_frames=s_num_frames,
                    vae_encoder=vae_encoder,
                    audio_encoder=audio_encoder,
                    device=device,
                )
                mask_tensor = None
                if latent is not None and cond.type == "mask" and hasattr(cond, "mask") and cond.mask is not None:
                    if getattr(cond, "audio", None) is not None:
                        mask_tensor = self._load_audio_mask(cond.mask, s_num_frames, self._config.frame_rate)
                    else:
                        mask_tensor = self._load_and_downsample_mask(cond.mask, s_width, s_height, s_num_frames)
                if latent is not None:
                    sample_media.conditions[cond_idx] = CachedConditionMedia(latent=latent, mask=mask_tensor)

            elif cond.type == "audio_to_video":
                video_duration = s_num_frames / self._config.frame_rate
                latent = self._encode_audio(cond.audio, audio_encoder, device, max_duration=video_duration)
                sample_media.conditions[cond_idx] = CachedConditionMedia(latent=latent)

        # DCG flavor-b (target_x0): build the TARGET-endpoint pixel dissolve once, same VAE path.
        if self._dcg_target_null_needed():
            sample_media.target_null_latent = self._build_target_dissolve_latent(
                sample, s_width, s_height, s_num_frames, vae_encoder, device)
        return sample_media

    def _load_decoder_components(self) -> None:
        """Load VAE decoder, audio decoder, and vocoder. Kept on CPU until generation."""
        self._vae_decoder = None
        needs_video_decoder = self._config.generate_video or any(
            c.type == "video_to_audio" for s in self._config.samples for c in s.conditions
        )
        if needs_video_decoder:
            logger.debug("Loading video VAE decoder for validation...")
            self._vae_decoder = load_video_vae_decoder(self._model_path, device="cpu", dtype=torch.bfloat16)
            if self._vae_decoder is not None:
                self._vae_decoder.requires_grad_(False)

        self._audio_decoder = None
        self._vocoder = None
        needs_audio_decoder = self._config.generate_audio or any(
            c.type == "audio_to_video" for s in self._config.samples for c in s.conditions
        )
        if needs_audio_decoder:
            logger.debug("Loading audio decoder and vocoder for validation...")
            self._audio_decoder = load_audio_vae_decoder(self._model_path, device="cpu", dtype=torch.bfloat16)
            if self._audio_decoder is not None:
                self._audio_decoder.requires_grad_(False)
            self._vocoder = load_vocoder(self._model_path, device="cpu", dtype=torch.bfloat16)
            if self._vocoder is not None:
                self._vocoder.requires_grad_(False)

    def _encode_temporal_condition_media(
        self,
        cond: object,
        *,
        target_width: int,
        target_height: int,
        max_frames: int,
        vae_encoder: torch.nn.Module | None,
        audio_encoder: torch.nn.Module | None,
        device: torch.device,
    ) -> Tensor | None:
        """Encode media for prefix/suffix/mask/spatial_crop/frozen-video conditions."""
        video_path = getattr(cond, "video", None)
        audio_path = getattr(cond, "audio", None)
        if video_path is None and audio_path is not None:
            max_dur = getattr(cond, "duration", None)
            if max_dur is None and cond.type == "mask":
                max_dur = max_frames / self._config.frame_rate
            return self._encode_audio(
                audio_path,
                audio_encoder,
                device,
                max_duration=max_dur,
                from_end=cond.type == "suffix",
            )
        if video_path is None:
            return None

        video, _ = read_video(video_path, max_frames=max_frames)
        video = self._resize_and_center_crop(video, target_height, target_width)
        requested_frames = getattr(cond, "num_frames", None)

        if cond.type == "suffix" and requested_frames is not None:
            # The VAE encoder has temporal receptive fields, so encoding a short
            # suffix clip independently produces different latents than encoding the
            # full video. Encode the full clip and extract the last N latent frames.
            video = rearrange(video, "f c h w -> 1 c f h w")
            valid_frames = (video.shape[2] - 1) // 8 * 8 + 1
            video = video[:, :, :valid_frames]
            latent = self._encode_video(video * 2.0 - 1.0, vae_encoder, device)
            num_suffix_latent_frames = requested_frames // 8
            return latent[:, :, -num_suffix_latent_frames:]

        if requested_frames is not None:
            requested_frames = min(requested_frames, video.shape[0])
            video = video[:requested_frames]
        video = rearrange(video, "f c h w -> 1 c f h w")
        valid_frames = (video.shape[2] - 1) // 8 * 8 + 1
        video = video[:, :, :valid_frames]
        return self._encode_video(video * 2.0 - 1.0, vae_encoder, device)

    # ------------------------------------------------------------------
    # Unified generation pipeline
    # ------------------------------------------------------------------

    def _generate_sample(
        self,
        sample: ValidationSample,
        cached_embeddings: CachedPromptEmbeddings | None,
        cached_media: CachedSampleMedia,
        transformer: "LTXModel",
        device: torch.device,
        sampling_ctx: SamplingContext,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Generate one sample: build conditioned states, denoise, decode."""
        dims = sample.video_dims or self._config.video_dims
        width, height, num_frames = dims
        seed = sample.seed or self._config.seed
        generate_audio = self._config.generate_audio
        generate_video = self._config.generate_video

        # Determine frozen modalities from conditions
        video_frozen = any(c.type == "video_to_audio" for c in sample.conditions)
        audio_frozen = any(c.type == "audio_to_video" for c in sample.conditions)

        # 1. Prompt embeddings
        v_ctx_pos, a_ctx_pos, v_ctx_neg, a_ctx_neg = self._get_prompt_embeddings(cached_embeddings, device)

        # 2. Build video state
        generator = torch.Generator(device=device).manual_seed(seed)
        noiser = GaussianNoiser(generator=generator)

        video_state: LatentState | None = None
        video_clean: LatentState | None = None
        video_tools: VideoLatentTools | None = None

        if generate_video or video_frozen:
            video_tools = self._create_video_tools(width, height, num_frames)

            if video_frozen:
                frozen_media = self._find_condition_media(sample, cached_media, "video_to_audio")
                video_state = video_tools.create_initial_state(
                    device=device, dtype=torch.bfloat16, initial_latent=frozen_media.latent.to(device)
                )
                video_state = replace(video_state, denoise_mask=torch.zeros_like(video_state.denoise_mask))
                video_clean = video_state
            else:
                video_state = video_tools.create_initial_state(device=device, dtype=torch.bfloat16)
                video_state = self._apply_video_conditionings(video_state, video_tools, sample, cached_media, device)
                video_clean = video_state
                video_state = noiser(video_state, noise_scale=1.0)

        # 3. Build audio state
        audio_state: LatentState | None = None
        audio_clean: LatentState | None = None
        audio_tools: AudioLatentTools | None = None

        if generate_audio or audio_frozen:
            if audio_frozen:
                frozen_media = self._find_condition_media(sample, cached_media, "audio_to_video")
                frozen_latent = frozen_media.latent.to(device)
                audio_tools = AudioLatentTools(
                    patchifier=self._audio_patchifier,
                    target_shape=AudioLatentShape.from_torch_shape(frozen_latent.shape),
                )
                audio_state = audio_tools.create_initial_state(
                    device=device, dtype=torch.bfloat16, initial_latent=frozen_latent
                )
                audio_state = replace(audio_state, denoise_mask=torch.zeros_like(audio_state.denoise_mask))
                audio_clean = audio_state
            else:
                audio_tools = self._create_audio_tools(num_frames, self._config.frame_rate)
                audio_state = audio_tools.create_initial_state(device=device, dtype=torch.bfloat16)
                audio_state = self._apply_audio_conditionings(audio_state, audio_tools, sample, cached_media, device)
                audio_clean = audio_state
                audio_state = noiser(audio_state, noise_scale=1.0)

        # 4. Denoising loop
        video_state, audio_state = self._run_denoising(
            transformer=transformer,
            video_state=video_state,
            audio_state=audio_state,
            video_clean=video_clean,
            audio_clean=audio_clean,
            video_frozen=video_frozen,
            audio_frozen=audio_frozen,
            v_ctx_pos=v_ctx_pos,
            a_ctx_pos=a_ctx_pos,
            v_ctx_neg=v_ctx_neg,
            a_ctx_neg=a_ctx_neg,
            device=device,
            sampling_ctx=sampling_ctx,
        )

        # 5. Decode modalities (both generated and frozen — frozen audio/video is included in output)
        video_output = self._finalize_modality(video_state, video_tools, self._decode_video, device)
        audio_output = self._finalize_modality(audio_state, audio_tools, self._decode_audio, device)

        # 6. Side-by-side reference output
        if video_output is not None:
            video_output = self._apply_reference_side_by_side(video_output, sample, cached_media)

        return video_output, audio_output

    # ------------------------------------------------------------------
    # Conditioning application
    # ------------------------------------------------------------------

    def attach_operator_encoder(self, encoder, downscale_factor: int, temporal_scale_factor: int) -> None:
        """Route reference conditioning through the operator-token bottleneck (exp_078, `bneck`).

        With an encoder attached, the reference video is still VAE-encoded exactly as usual, but the
        resulting latents are compressed to K operator tokens (a tiny latent video) before being
        appended to the sequence. Inference then mirrors training: same conditioning item, same
        clean/timestep-0 treatment, only the channel width differs. The scale factors must match the
        ones training derived from the token shape, or the tokens land on the wrong positional grid.
        """
        self._operator_encoder = encoder
        self._operator_scale_factors = (downscale_factor, temporal_scale_factor)

    def _dcg_target_null_needed(self) -> bool:
        """flavor-b: whether the TARGET-endpoint dissolve null must be pre-encoded."""
        cfg = self._config
        return (getattr(cfg, "dcg_scale", None) is not None
                and getattr(cfg, "dcg_null_kind", "crossfade") == "target_x0")

    def _build_target_dissolve_latent(self, sample, s_width, s_height, s_num_frames, vae_encoder, device):
        """flavor-b null D: full-length pixel composite [prefix clip | interior crossfade P_last->S_first
        | suffix clip] of the TARGET's OWN endpoints, encoded whole through the SAME bf16 VAE (so the
        prefix/middle and middle/suffix boundary latents are internally correct). Combined ONLY on the
        denoise (middle) tokens at denoise time; the prefix/suffix portions exist just for VAE boundary
        correctness. Computed once per item, reused across steps and seeds."""
        prefix_path = suffix_path = None
        for c in sample.conditions:
            t = getattr(c, "type", None)
            if t == "prefix" and getattr(c, "video", None):
                prefix_path = c.video
            elif t == "suffix" and getattr(c, "video", None):
                suffix_path = c.video
        if prefix_path is None or suffix_path is None:
            return None  # two-sided target required
        pv, _ = read_video(prefix_path, max_frames=s_num_frames)
        pv = self._resize_and_center_crop(pv, s_height, s_width)  # [Fp, C, H, W] in [0,1]
        sv, _ = read_video(suffix_path, max_frames=s_num_frames)
        sv = self._resize_and_center_crop(sv, s_height, s_width)  # [Fs, C, H, W]
        fp, fs = pv.shape[0], sv.shape[0]
        p_last, s_first = pv[-1], sv[0]
        m = s_num_frames - fp - fs
        if m <= 0:
            alphas = torch.linspace(0.0, 1.0, s_num_frames, device=pv.device, dtype=pv.dtype).view(-1, 1, 1, 1)
            comp = (1 - alphas) * p_last.unsqueeze(0) + alphas * s_first.unsqueeze(0)
        else:
            idx = torch.arange(1, m + 1, device=pv.device, dtype=pv.dtype)
            alphas = (idx / (m + 1)).view(-1, 1, 1, 1)
            mid = (1 - alphas) * p_last.unsqueeze(0) + alphas * s_first.unsqueeze(0)  # [M, C, H, W]
            comp = torch.cat([pv, mid, sv], dim=0)  # [s_num_frames, C, H, W]
        comp = rearrange(comp, "f c h w -> 1 c f h w")
        valid = (comp.shape[2] - 1) // 8 * 8 + 1
        comp = comp[:, :, :valid]
        _dump = __import__("os").environ.get("TN_LAYOUT_DUMP")
        if _dump:  # layout gate G1: save the intended pixel dissolve for visual check
            save_video(comp[0].permute(1, 0, 2, 3).clamp(0, 1).float().cpu(), _dump, fps=24.0)
        return self._encode_video(comp * 2.0 - 1.0, vae_encoder, device)  # [1, C, f, h, w]

    def _apply_video_conditionings(
        self,
        state: LatentState,
        tools: VideoLatentTools,
        sample: ValidationSample,
        cached_media: CachedSampleMedia,
        device: torch.device,
    ) -> LatentState:
        """Apply all video-targeting conditionings from the sample's conditions list."""
        # Reset per-sample reference/DCG state so a prior sample's values never leak in (the
        # attributes are read via getattr with a None default; setting them fresh here also fixes
        # a latent stale-`_oneway_ref_tokens` hazard for mixed ref/no-ref sample lists). For any
        # sample that carries a one-way reference this is byte-identical to the old behaviour.
        self._oneway_ref_tokens = None
        self._dcg_null_ref_slice = None
        self._dcg_target_null_tokens = None
        _tnl = getattr(cached_media, "target_null_latent", None)
        if self._dcg_target_null_needed() and _tnl is not None:
            _tok = tools.patchifier.patchify(_tnl.to(device=device, dtype=torch.bfloat16))
            _nv = tools.target_shape.token_count()
            assert _tok.shape[1] == _nv, f"target_x0 D tokens {_tok.shape[1]} != num_video {_nv}"
            self._dcg_target_null_tokens = _tok.detach().clone()
        for cond_idx, cond in enumerate(sample.conditions):
            media = cached_media.conditions.get(cond_idx)
            if media is None:
                continue

            latent = media.latent.to(device=device, dtype=torch.bfloat16)

            if cond.type == "first_frame" or (cond.type == "prefix" and getattr(cond, "video", None) is not None):
                state = VideoConditionByLatentIndex(latent=latent, strength=1.0, latent_idx=0).apply_to(state, tools)

            elif cond.type == "suffix" and getattr(cond, "video", None) is not None:
                _, _, tgt_frames, _, _ = tools.target_shape.to_torch_shape()
                _, _, cond_frames, _, _ = latent.shape
                suffix_start = tgt_frames - cond_frames
                state = VideoConditionByLatentIndex(latent=latent, strength=1.0, latent_idx=suffix_start).apply_to(
                    state, tools
                )

            elif cond.type == "reference" and cond.video is not None:
                ref_latent = latent
                dsf, tsf = cond.downscale_factor, cond.temporal_scale_factor
                encoder = getattr(self, "_operator_encoder", None)
                if encoder is not None:
                    # Bottleneck: compress the demo to K operator tokens. Scale factors come from
                    # the token shape (set at attach time), NOT from the condition's own fields,
                    # which describe the raw reference we are replacing.
                    param = next(encoder.parameters())
                    ref_latent = encoder(latent.to(device=param.device, dtype=param.dtype)).to(latent.device)
                    dsf, tsf = self._operator_scale_factors
                # DCG test knob: use the content-matched null N_R AS the positive reference (DCG
                # off) — the genuine null-only generation that DCG at w=0 must reproduce.
                if getattr(self._config, "dcg_use_null_as_reference", False) and media.null_latent is not None:
                    ref_latent = media.null_latent.to(device=device, dtype=torch.bfloat16)
                before = state.latent.shape[1]
                pre_ref_state = state
                state = VideoConditionByReferenceLatent(
                    latent=ref_latent,
                    downscale_factor=dsf,
                    temporal_scale_factor=tsf,
                    strength=1.0,
                ).apply_to(state, tools)
                # ctt_v2 T6(a). Must match how the adapter was trained; the default keeps the
                # incumbent fully-bidirectional reference block. Recorded as a split point
                # rather than a dense mask -- see Attention.forward for why.
                n_ref = state.latent.shape[1] - before
                if getattr(cond, "attention", "bidirectional") == "one_way":
                    self._oneway_ref_tokens = n_ref
                # DCG: precompute the null-reference token slice for the second forward. Same
                # position grid / dsf / tsf as the positive tail, so the two branches differ ONLY
                # in the reference token values (verified by the asserts).
                if getattr(self._config, "dcg_scale", None) is not None \
                        and getattr(self._config, "dcg_null_kind", "crossfade") not in ("endpoint_only", "target_x0"):
                    null_kind = getattr(self._config, "dcg_null_kind", "crossfade")
                    if null_kind == "identity":
                        null_slice = state.clean_latent[:, before : before + n_ref].detach().clone()
                    else:
                        if media.null_latent is None:
                            raise ValueError(
                                "DCG crossfade null requested but no null_latent was encoded "
                                "(reference media missing, or DCG not requested at encode time)."
                            )
                        null_ref_latent = media.null_latent.to(device=device, dtype=torch.bfloat16)
                        null_state = VideoConditionByReferenceLatent(
                            latent=null_ref_latent,
                            downscale_factor=dsf,
                            temporal_scale_factor=tsf,
                            strength=1.0,
                        ).apply_to(pre_ref_state, tools)
                        assert null_state.latent.shape[1] - before == n_ref, (
                            f"DCG null token count {null_state.latent.shape[1] - before} != "
                            f"positive reference count {n_ref}"
                        )
                        assert torch.equal(
                            null_state.positions[..., before : before + n_ref, :],
                            state.positions[..., before : before + n_ref, :],
                        ), "DCG null reference positions differ from the positive reference"
                        null_slice = null_state.clean_latent[:, before : before + n_ref].detach().clone()
                    self._dcg_null_ref_slice = null_slice

            elif cond.type == "mask":
                mask = media.mask.to(device=device)
                state = VideoConditionByMask(latent=latent, mask=mask, strength=1.0).apply_to(state, tools)

            elif cond.type == "spatial_crop":
                mask = _build_spatial_crop_mask(cond.spatial_region, tools.target_shape, device)
                state = VideoConditionByMask(latent=latent, mask=mask, strength=1.0).apply_to(state, tools)

        return state

    @staticmethod
    def _apply_audio_conditionings(
        state: LatentState,
        tools: AudioLatentTools,
        sample: ValidationSample,
        cached_media: CachedSampleMedia,
        device: torch.device,
    ) -> LatentState:
        """Apply all audio-targeting conditionings from the sample's conditions list."""
        for cond_idx, cond in enumerate(sample.conditions):
            media = cached_media.conditions.get(cond_idx)
            if media is None:
                continue

            latent = media.latent.to(device=device, dtype=torch.bfloat16)

            if cond.type in ("prefix", "suffix") and getattr(cond, "audio", None) is not None:
                tokens = tools.patchifier.patchify(latent)
                num_cond_tokens = tokens.shape[1]

                state = state.clone()
                start = 0 if cond.type == "prefix" else tools.target_shape.token_count() - num_cond_tokens
                stop = start + num_cond_tokens

                state.clean_latent[:, start:stop] = tokens
                state.denoise_mask[:, start:stop] = 0.0

            elif cond.type == "reference" and getattr(cond, "audio", None) is not None:
                tokens = tools.patchifier.patchify(latent)
                ref_shape = AudioLatentShape.from_torch_shape(latent.shape)

                positions = tools.patchifier.get_patch_grid_bounds(
                    output_shape=ref_shape,
                    device=device,
                )

                denoise_mask = torch.zeros(
                    *tokens.shape[:2],
                    1,
                    device=device,
                    dtype=torch.float32,
                )

                state = LatentState(
                    latent=torch.cat([state.latent, torch.zeros_like(tokens, dtype=state.latent.dtype)], dim=1),
                    denoise_mask=torch.cat([state.denoise_mask, denoise_mask], dim=1),
                    positions=torch.cat([state.positions, positions], dim=2),
                    clean_latent=torch.cat([state.clean_latent, tokens], dim=1),
                    attention_mask=None,
                )

            elif cond.type == "mask" and getattr(cond, "audio", None) is not None:
                tokens = tools.patchifier.patchify(latent)
                target_len = state.latent.shape[1]
                tokens = tokens[:, :target_len]

                mask = media.mask.to(device=device)
                if mask.shape[-1] != target_len:
                    mask = torch.nn.functional.interpolate(
                        mask.unsqueeze(0).float(), size=target_len, mode="nearest"
                    ).squeeze(0)
                    mask = (mask > 0.5).float()
                if mask.dim() == 2:
                    mask = mask.unsqueeze(-1)

                m = mask.to(dtype=state.latent.dtype)
                inv = 1 - m

                state = LatentState(
                    latent=state.latent,
                    denoise_mask=state.denoise_mask * inv,
                    positions=state.positions,
                    clean_latent=state.clean_latent * inv + tokens * m,
                    attention_mask=state.attention_mask,
                )

        return state

    @staticmethod
    def _find_condition_media(
        sample: ValidationSample, cached_media: CachedSampleMedia, condition_type: str
    ) -> CachedConditionMedia:
        """Look up the cached media for the first condition matching the given type."""
        for cond_idx, cond in enumerate(sample.conditions):
            if cond.type == condition_type and cond_idx in cached_media.conditions:
                return cached_media.conditions[cond_idx]
        raise ValueError(f"No cached media found for condition type '{condition_type}'")

    @staticmethod
    def _apply_reference_side_by_side(
        video_output: Tensor, sample: ValidationSample, cached_media: CachedSampleMedia
    ) -> Tensor:
        """Concatenate reference video pixels side-by-side with generated output if requested."""
        for cond_idx, cond in enumerate(sample.conditions):
            if cond.type == "reference" and cond.include_in_output:
                media = cached_media.conditions.get(cond_idx)
                if media is not None and media.pixels is not None:
                    ref_pixels = media.pixels
                    output_frames = video_output.shape[1]
                    ref_frames = ref_pixels.shape[1]
                    if ref_frames < output_frames:
                        temporal_sf = cond.temporal_scale_factor
                        if temporal_sf > 1:
                            # VAE-aligned stretch mirroring training-time subsampling:
                            # first frame preserved once (aligns with VAE's causal
                            # first latent), each subsequent ref frame held for
                            # `temporal_sf` output frames.
                            indices = torch.tensor([0] + [1 + (i - 1) // temporal_sf for i in range(1, output_frames)])
                            indices = indices.clamp(max=ref_frames - 1)
                        else:
                            indices = torch.linspace(0, ref_frames - 1, output_frames).round().long()
                        ref_pixels = ref_pixels[:, indices]
                    video_output = _concatenate_videos_side_by_side(ref_pixels, video_output)
        return video_output

    # ------------------------------------------------------------------
    # Denoising loop
    # ------------------------------------------------------------------

    def _run_denoising(  # noqa: PLR0913
        self,
        transformer: "LTXModel",
        video_state: LatentState | None,
        audio_state: LatentState | None,
        video_clean: LatentState | None,
        audio_clean: LatentState | None,
        *,
        video_frozen: bool,
        audio_frozen: bool,
        v_ctx_pos: Tensor,
        a_ctx_pos: Tensor,
        v_ctx_neg: Tensor | None,
        a_ctx_neg: Tensor | None,
        device: torch.device,
        sampling_ctx: SamplingContext,
    ) -> tuple[LatentState | None, LatentState | None]:
        """Run the Euler denoising loop with CFG/STG, handling frozen modalities."""
        cfg = self._config
        scheduler = LTX2Scheduler()
        sigmas = scheduler.execute(steps=cfg.inference_steps).to(device).float()
        stepper = EulerDiffusionStep()
        cfg_guider = CFGGuider(cfg.guidance_scale)
        stg_guider = STGGuider(cfg.stg_scale)

        stg_perturbation_config = (
            self._build_stg_perturbation_config(cfg.stg_blocks, cfg.stg_mode) if stg_guider.enabled() else None
        )

        x0_model = X0Model(transformer)

        for step_idx, sigma in enumerate(sigmas[:-1]):
            v_sigma = torch.zeros_like(sigma) if video_frozen else sigma
            a_sigma = torch.zeros_like(sigma) if audio_frozen else sigma

            video = (
                self._modality_from_latent_state(
                    video_state, v_ctx_pos, v_sigma.unsqueeze(0),
                    oneway_ref_tokens=getattr(self, '_oneway_ref_tokens', None))
                if video_state is not None
                else None
            )
            audio = (
                self._modality_from_latent_state(audio_state, a_ctx_pos, a_sigma.unsqueeze(0))
                if audio_state is not None
                else None
            )

            pos_video, pos_audio = x0_model(video=video, audio=audio, perturbations=None)
            denoised_video, denoised_audio = pos_video, pos_audio

            # DCG (demonstration-contrastive guidance): reference-axis CFG. A second forward on the
            # SAME (x_t, t) with a swapped / dropped reference, combined at the x0 level:
            #   denoised = v(x|neg) + w * (v(x|V_R) - v(x|neg)).
            # x0 = x_t - sigma*v is affine in v at shared (x_t, sigma), so this x0-level combine is
            # exactly the velocity-level combine before the scheduler step. Default OFF.
            #   crossfade / identity : neg = swap the reference tail tokens (same seq length).
            #   endpoint_only        : neg = DROP the reference (endpoint-only / no-demo forward),
            #                          contrasted on the video-token region only.
            dcg_scale = getattr(self._config, "dcg_scale", None)
            dcg_null_kind = getattr(self._config, "dcg_null_kind", "crossfade")
            n_ref = getattr(self, "_oneway_ref_tokens", None)

            def _dcg_rescale(guided_v: Tensor, pos_region: Tensor) -> Tensor:
                dcg_rescale = getattr(self._config, "dcg_rescale", 0.0)
                if not dcg_rescale or dcg_rescale <= 0.0:
                    return guided_v
                reduce_dims = tuple(range(1, guided_v.ndim))
                std_pos = pos_region.float().std(dim=reduce_dims, keepdim=True)
                std_guided = guided_v.float().std(dim=reduce_dims, keepdim=True).clamp_min(1e-6)
                rescaled = guided_v * (std_pos / std_guided).to(guided_v.dtype)
                return dcg_rescale * rescaled + (1.0 - dcg_rescale) * guided_v

            if (
                dcg_scale is not None
                and n_ref
                and video is not None
                and not video_frozen
                and denoised_video is not None
            ):
                if dcg_null_kind == "endpoint_only":
                    # Drop the reference tail: a fresh Modality truncated to the video tokens, with
                    # no one-way split and full attention -- exactly what an endpoint-only (no-
                    # reference) sample carries. Contrast on the video-token region only.
                    num_video = video.latent.shape[1] - n_ref
                    video_null = replace(
                        video,
                        latent=video.latent[:, :num_video],
                        timesteps=video.timesteps[:, :num_video] if video.timesteps is not None else None,
                        positions=video.positions[:, :, :num_video],
                        attention_mask=None,
                        oneway_ref_tokens=None,
                    )
                    null_video, _ = x0_model(video=video_null, audio=audio, perturbations=None)
                    pos_region = pos_video[:, :num_video]
                    guided_region = _dcg_rescale(null_video + dcg_scale * (pos_region - null_video), pos_region)
                    guided = pos_video.clone()
                    guided[:, :num_video] = guided_region
                    denoised_video = guided
                elif dcg_null_kind == "target_x0":
                    # flavor-b: NO second forward. Fixed x0 null D = pre-encoded pixel-dissolve of the
                    # TARGET's own endpoints; combine on the DENOISE (middle) tokens only
                    # (denoise_mask==1), leaving prefix/suffix conditioning tokens = pos. const: w_eff=w.
                    # dcg_sigma_ramp: w_eff = 1 + (w-1)*(sigma/sigma_max) -> ->1 as sigma->0, bounding the
                    # ~1/sigma velocity blow-up of a fixed null at late steps.
                    dcg_D = getattr(self, "_dcg_target_null_tokens", None)
                    if dcg_D is not None and video_state is not None and video_state.denoise_mask is not None:
                        num_video = video.latent.shape[1] - n_ref
                        pos_region = pos_video[:, :num_video]
                        dcg_D = dcg_D.to(device=pos_region.device, dtype=pos_region.dtype)
                        assert dcg_D.shape[1] == num_video, (
                            f"target_x0 D tokens {dcg_D.shape[1]} != num_video {num_video}")
                        dmask = video_state.denoise_mask[:, :num_video].to(pos_region.dtype)
                        if getattr(self._config, "dcg_sigma_ramp", False):
                            w_eff = 1.0 + (dcg_scale - 1.0) * float(sigma / sigmas[0])
                        else:
                            w_eff = dcg_scale
                        if w_eff == 1.0:
                            guided_region = pos_region  # exact baseline (bitwise identity gate, G2)
                        else:
                            guided_region = _dcg_rescale(dcg_D + w_eff * (pos_region - dcg_D), pos_region)
                            guided_region = guided_region * dmask + pos_region * (1.0 - dmask)
                        guided = pos_video.clone()
                        guided[:, :num_video] = guided_region
                        denoised_video = guided
                else:
                    dcg_null_slice = getattr(self, "_dcg_null_ref_slice", None)
                    if dcg_null_slice is not None:
                        null_latent_full = video.latent.clone()
                        null_latent_full[:, -n_ref:, :] = dcg_null_slice.to(
                            device=null_latent_full.device, dtype=null_latent_full.dtype
                        )
                        video_null = replace(video, latent=null_latent_full)
                        null_video, _ = x0_model(video=video_null, audio=audio, perturbations=None)
                        denoised_video = _dcg_rescale(null_video + dcg_scale * (pos_video - null_video), pos_video)

            # CFG
            if cfg_guider.enabled() and v_ctx_neg is not None:
                video_neg = replace(video, context=v_ctx_neg) if video is not None else None
                audio_neg = replace(audio, context=a_ctx_neg) if audio is not None else None
                neg_video, neg_audio = x0_model(video=video_neg, audio=audio_neg, perturbations=None)

                if not video_frozen and denoised_video is not None:
                    denoised_video = denoised_video + cfg_guider.delta(pos_video, neg_video)
                if not audio_frozen and denoised_audio is not None:
                    denoised_audio = denoised_audio + cfg_guider.delta(pos_audio, neg_audio)

            # STG
            if stg_perturbation_config is not None:
                ptb_video, ptb_audio = x0_model(video=video, audio=audio, perturbations=stg_perturbation_config)
                if not video_frozen and denoised_video is not None:
                    denoised_video = denoised_video + stg_guider.delta(pos_video, ptb_video)
                if not audio_frozen and denoised_audio is not None and ptb_audio is not None:
                    denoised_audio = denoised_audio + stg_guider.delta(pos_audio, ptb_audio)

            # Re-apply conditioning mask
            if denoised_video is not None and video_clean is not None:
                denoised_video = self._post_process_latent(
                    denoised_video,
                    video_state.denoise_mask,
                    video_clean.clean_latent,
                )
            if denoised_audio is not None and audio_clean is not None:
                denoised_audio = self._post_process_latent(
                    denoised_audio,
                    audio_state.denoise_mask,
                    audio_clean.clean_latent,
                )

            # Euler step (skip for frozen modalities)
            if video_state is not None and not video_frozen:
                video_state = replace(
                    video_state,
                    latent=stepper.step(video.latent, denoised_video, sigmas, step_idx),
                )
            if audio_state is not None and not audio_frozen:
                audio_state = replace(
                    audio_state,
                    latent=stepper.step(audio.latent, denoised_audio, sigmas, step_idx),
                )

            sampling_ctx.advance_step()

        return video_state, audio_state

    # --- Finalization (decode) ---

    def _finalize_modality(
        self,
        state: LatentState | None,
        tools: VideoLatentTools | AudioLatentTools | None,
        decode_fn: Callable[[LatentState, torch.device], Tensor],
        device: torch.device,
    ) -> Tensor | None:
        """Clear conditioning tokens, unpatchify, and decode a modality (generated or frozen)."""
        if state is None or tools is None:
            return None
        state = tools.clear_conditioning(state)
        state = tools.unpatchify(state)
        return decode_fn(state, device)

    def _decode_video(self, video_state: LatentState, device: torch.device) -> Tensor:
        """Decode video latents to pixels using tiled VAE decoding."""
        self._vae_decoder.to(device)
        latent = video_state.latent.to(dtype=torch.bfloat16)

        chunks = list(self._vae_decoder.tiled_decode(latent, tiling_config=_DEFAULT_TILING))
        decoded_video = torch.cat(chunks, dim=2)

        decoded_video = ((decoded_video + 1.0) / 2.0).clamp(0.0, 1.0)
        self._vae_decoder.to("cpu")
        return decoded_video[0].float().cpu()

    def _decode_audio(self, audio_state: LatentState, device: torch.device) -> Tensor:
        """Decode audio latents to waveform via audio VAE + vocoder."""
        self._audio_decoder.to(device)
        first_param = next(self._audio_decoder.parameters(), None)
        decoder_dtype = first_param.dtype if first_param is not None else audio_state.latent.dtype
        latent = audio_state.latent.to(dtype=decoder_dtype, device=device)
        decoded_audio = self._audio_decoder(latent)
        self._audio_decoder.to("cpu")

        self._vocoder.to(device)
        audio_waveform = self._vocoder(decoded_audio)
        self._vocoder.to("cpu")

        return audio_waveform.squeeze(0).float().cpu()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_audio(self, audio: Tensor, path: Path) -> None:
        """Save an audio waveform tensor to a .wav file using stdlib wave."""
        import wave  # noqa: PLC0415

        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        pcm = (audio.clamp(-1.0, 1.0).cpu() * 32767).to(torch.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(pcm.shape[0])
            wf.setsampwidth(2)
            wf.setframerate(self._vocoder.output_sampling_rate)
            wf.writeframes(pcm.T.contiguous().numpy().tobytes())

    @staticmethod
    def _encode_audio(
        audio_path: str,
        audio_encoder: torch.nn.Module,
        device: torch.device,
        max_duration: float | None = None,
        *,
        from_end: bool = False,
    ) -> Tensor:
        """Encode an audio file through the audio VAE encoder. Returns latent on CPU."""
        import torchaudio  # noqa: PLC0415

        waveform, sr = torchaudio.load(audio_path)
        if max_duration is not None:
            num_samples = min(round(max_duration * sr), waveform.shape[-1])
            waveform = waveform[:, -num_samples:] if from_end else waveform[:, :num_samples]
        audio = Audio(waveform=waveform.unsqueeze(0), sampling_rate=sr)
        audio_encoder.to(device)
        latent = ltx_encode_audio(audio, audio_encoder)
        audio_encoder.to("cpu")
        return latent.cpu()

    @staticmethod
    def _load_and_downsample_mask(
        mask_path: str | Path,
        target_width: int,
        target_height: int,
        target_num_frames: int,
    ) -> Tensor:
        """Load a mask image/video and downsample to latent-space dimensions.
        Returns a binary float tensor of shape [1, F', H', W'] where F', H', W' are
        the latent-space dimensions corresponding to the target video dims.
        """
        from ltx_core.types import SpatioTemporalScaleFactors  # noqa: PLC0415

        sf = SpatioTemporalScaleFactors.default()
        latent_f = (target_num_frames - 1) // sf.time + 1

        mask_path = Path(mask_path)
        if mask_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            img = to_tensor(open_image_as_srgb(mask_path)).mean(dim=0, keepdim=True)  # [1, H, W]
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(target_height, target_width), mode="nearest"
            ).squeeze(0)  # [1, H, W]
            mask_pixels = img.expand(target_num_frames, -1, -1)  # [F, H, W]
        else:
            frames, _ = read_video(str(mask_path), max_frames=target_num_frames)  # [F, C, H, W]
            frames = frames[:target_num_frames].mean(dim=1)  # grayscale [F, H, W]
            mask_pixels = torch.nn.functional.interpolate(
                frames.unsqueeze(1), size=(target_height, target_width), mode="nearest"
            ).squeeze(1)  # [F, H, W]

        mask_latent = torch.nn.functional.avg_pool2d(
            mask_pixels.unsqueeze(1), kernel_size=(sf.height, sf.width)
        ).squeeze(1)  # [F, H', W']

        # Temporal: max-pool over groups of sf.time frames (conservative — any masked frame masks the group)
        f_spatial = mask_latent.shape[0]
        pad_f = (sf.time - f_spatial % sf.time) % sf.time
        if pad_f > 0:
            mask_latent = torch.nn.functional.pad(mask_latent, (0, 0, 0, 0, 0, pad_f))
        h_prime, w_prime = mask_latent.shape[1], mask_latent.shape[2]
        mask_latent = mask_latent.reshape(-1, sf.time, h_prime, w_prime).amax(dim=1)[:latent_f]

        mask_latent = (mask_latent > 0.5).float()
        return mask_latent.unsqueeze(0)  # [1, F', H', W'] — unpatchified latent space

    @staticmethod
    def _load_audio_mask(
        mask_path: str | Path,
        target_num_frames: int,
        frame_rate: float,
    ) -> Tensor:
        """Load an audio mask (.pt or .wav) and resample to target audio latent length.
        Returns a float tensor of shape [1, num_tokens] in patchified token space.
        """
        mask_path = Path(mask_path)
        if mask_path.suffix == ".pt":
            raw = torch.load(mask_path, map_location="cpu", weights_only=True)
            if isinstance(raw, dict):
                raw = raw.get("mask", next(iter(raw.values())))
            raw = raw.float().flatten()
        else:
            import torchaudio  # noqa: PLC0415

            waveform, _sr = torchaudio.load(mask_path)
            raw = waveform.abs().mean(dim=0)

        target_duration = target_num_frames / frame_rate
        target_shape = AudioLatentShape.from_duration(batch=1, duration=target_duration)
        target_len = target_shape.frames

        resampled = torch.nn.functional.interpolate(
            raw.unsqueeze(0).unsqueeze(0), size=target_len, mode="nearest"
        ).squeeze()
        mask = (resampled > 0.5).float()
        return mask.unsqueeze(0)  # [1, num_tokens]

    def _create_video_tools(self, width: int, height: int, num_frames: int) -> VideoLatentTools:
        """Create VideoLatentTools for the given output dimensions."""
        pixel_shape = VideoPixelShape(
            batch=1, frames=num_frames, height=height, width=width, fps=self._config.frame_rate
        )
        return VideoLatentTools(
            patchifier=self._video_patchifier,
            target_shape=VideoLatentShape.from_pixel_shape(shape=pixel_shape),
            fps=self._config.frame_rate,
            scale_factors=VIDEO_SCALE_FACTORS,
            causal_fix=True,
        )

    def _create_audio_tools(self, num_frames: int, frame_rate: float) -> AudioLatentTools:
        """Create AudioLatentTools for the given video duration."""
        return AudioLatentTools(
            patchifier=self._audio_patchifier,
            target_shape=AudioLatentShape.from_duration(batch=1, duration=num_frames / frame_rate),
        )

    @staticmethod
    def _get_prompt_embeddings(
        cached: CachedPromptEmbeddings | None, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Move cached prompt embeddings to device, returning (v_pos, a_pos, v_neg, a_neg)."""
        if cached is None:
            raise ValueError("Cached prompt embeddings are required for validation generation")
        return (
            cached.video_context_positive.to(device),
            cached.audio_context_positive.to(device),
            cached.video_context_negative.to(device) if cached.video_context_negative is not None else None,
            cached.audio_context_negative.to(device) if cached.audio_context_negative is not None else None,
        )

    @staticmethod
    def log_to_wandb(wandb_run: object, sample_paths: list[Path], step: int) -> None:
        """Log validation outputs (images, videos, or audio) to Weights & Biases."""
        import wandb  # noqa: PLC0415

        suffix = sample_paths[0].suffix.lower()
        if suffix in (".png", ".jpg", ".jpeg", ".heic", ".webp"):
            media = [wandb.Image(str(path)) for path in sample_paths]
        elif suffix in (".wav", ".mp3", ".flac", ".ogg"):
            media = [wandb.Audio(str(path)) for path in sample_paths]
        else:
            media = [wandb.Video(str(path), format=suffix.lstrip(".")) for path in sample_paths]
        wandb_run.log({"validation_samples": media}, step=step)

    @staticmethod
    def _post_process_latent(denoised: Tensor, denoise_mask: Tensor, clean_latent: Tensor) -> Tensor:
        """Blend denoised output with clean latent according to the denoise mask."""
        return (denoised * denoise_mask + clean_latent.float() * (1 - denoise_mask)).to(denoised.dtype)

    @staticmethod
    def _modality_from_latent_state(
        state: LatentState, context: Tensor, sigma: Tensor, oneway_ref_tokens: int | None = None
    ) -> Modality:
        """Build a Modality object from a LatentState, text context, and sigma.

        ``state.attention_mask`` must be forwarded: conditioning wrappers
        (attention-strength, one-way reference) express themselves ONLY through it,
        and dropping it here silently reverts them to full bidirectional attention.
        """
        return Modality(
            enabled=True,
            latent=state.latent,
            sigma=sigma,
            timesteps=state.denoise_mask * sigma,
            positions=state.positions,
            context=context,
            context_mask=None,
            attention_mask=state.attention_mask,
            oneway_ref_tokens=oneway_ref_tokens,
            oneway_ref_first=False,  # inference appends [noisy | ref]
        )

    @staticmethod
    def _build_stg_perturbation_config(
        stg_blocks: list[int] | None, stg_mode: Literal["stg_av", "stg_v"]
    ) -> BatchedPerturbationConfig:
        """Build STG perturbation config that skips self-attention in the specified blocks."""
        perturbations: list[Perturbation] = [
            Perturbation(type=PerturbationType.SKIP_VIDEO_SELF_ATTN, blocks=stg_blocks)
        ]
        if stg_mode == "stg_av":
            perturbations.append(Perturbation(type=PerturbationType.SKIP_AUDIO_SELF_ATTN, blocks=stg_blocks))
        return BatchedPerturbationConfig(perturbations=[PerturbationConfig(perturbations=perturbations)])

    @staticmethod
    def _load_first_frame(media_path: Path) -> Tensor:
        """Load the first frame from an image or video file as [C, H, W] in [0, 1]."""
        video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        if media_path.suffix.lower() in video_extensions:
            frames, _ = read_video(str(media_path), max_frames=1)
            return frames[0]
        image = open_image_as_srgb(str(media_path))
        return TF.to_tensor(image)

    @staticmethod
    def _resize_and_center_crop(tensor: Tensor, target_height: int, target_width: int) -> Tensor:
        """Resize [N, C, H, W] tensor to cover target dims (preserving aspect ratio) and center-crop."""
        current_height, current_width = tensor.shape[2:]
        if current_height == target_height and current_width == target_width:
            return tensor

        aspect_ratio = current_width / current_height
        target_aspect_ratio = target_width / target_height
        if aspect_ratio > target_aspect_ratio:
            resize_height, resize_width = target_height, int(target_height * aspect_ratio)
        else:
            resize_height, resize_width = int(target_width / aspect_ratio), target_width

        tensor = TF.resize(tensor, size=[resize_height, resize_width], interpolation=InterpolationMode.BICUBIC)
        tensor = tensor.clamp(0, 1)
        h_start = (resize_height - target_height) // 2
        w_start = (resize_width - target_width) // 2
        return tensor[:, :, h_start : h_start + target_height, w_start : w_start + target_width]

    @staticmethod
    def _encode_image(
        image: Tensor, target_height: int, target_width: int, vae_encoder: torch.nn.Module, device: torch.device
    ) -> Tensor:
        """Encode a conditioning image to latent space. Returns [B, C, 1, H', W'] on CPU."""
        image = ValidationRunner._resize_and_center_crop(image.unsqueeze(0), target_height, target_width)
        image = image.unsqueeze(2)  # [B, C, 1, H, W]
        image = (image * 2.0 - 1.0).to(device=device, dtype=torch.bfloat16)
        vae_encoder.to(device)
        encoded = vae_encoder(image)
        vae_encoder.to("cpu")
        return encoded.cpu()

    def _dcg_null_needed(self) -> bool:
        """Whether a null-reference latent must be encoded for this run (DCG crossfade or the
        use-null-as-reference test knob). Identity-kind DCG derives its null from the positive
        tokens at conditioning time and needs no separate encode."""
        cfg = self._config
        scale = getattr(cfg, "dcg_scale", None)
        kind = getattr(cfg, "dcg_null_kind", "crossfade")
        use_as_ref = getattr(cfg, "dcg_use_null_as_reference", False)
        # 'identity' derives its null from the positive tokens at conditioning time; 'endpoint_only'
        # derives its negative by dropping the reference at denoise time. Neither needs an N_R encode.
        return bool(use_as_ref or (scale is not None and kind not in ("identity", "endpoint_only", "target_x0")))

    @staticmethod
    def _build_crossfade_null(pixels: Tensor) -> Tensor:
        """Content-matched NULL reference N_R: a pixel-space linear crossfade between the
        reference's first-endpoint and last-endpoint frames.

        ``pixels`` is the preprocessed reference [C, F, H, W] in [0, 1] (exactly what
        ``_preprocess_reference`` returns). N_R preserves the reference's endpoints but replaces
        the demonstrated operator with a trivial dissolve, so contrasting V_R against N_R isolates
        the operator. Returns [C, F, H, W] in [0, 1], format-identical to ``pixels``.
        """
        n = pixels.shape[1]
        if n == 1:
            return pixels.clone()
        first = pixels[:, 0].unsqueeze(1)  # [C, 1, H, W]
        last = pixels[:, -1].unsqueeze(1)  # [C, 1, H, W]
        alpha = torch.linspace(0.0, 1.0, n, device=pixels.device, dtype=pixels.dtype).view(1, n, 1, 1)
        return (1.0 - alpha) * first + alpha * last

    @staticmethod
    def _build_holdstart_null(pixels: Tensor) -> Tensor:
        """Start-hold NULL reference N_R: the reference's first frame repeated for all F frames.
        ``pixels`` is the preprocessed reference [C, F, H, W] in [0, 1]; returns the same shape,
        format-identical to ``_build_crossfade_null``. Contrasting V_R against this null does NOT
        cancel the reference's end look (unlike the dissolve), only its static start scene."""
        n = pixels.shape[1]
        return pixels[:, :1].expand(-1, n, -1, -1).clone()

    def _build_holdswap_null(self, pixels: Tensor, window: int) -> Tensor:
        """Content-matched NULL reference N_R: a pixel-space HOLD-then-swap of the reference's
        first- and last-endpoint frames. Holds the start frame, linearly ramps start->end over a
        short window centered on the temporal middle, then holds the end frame -- a null that mimics
        the model's default late/abrupt transition shape rather than an even full-length dissolve.

        ``pixels`` is the preprocessed reference [C, F, H, W] in [0, 1] (exactly what
        ``_preprocess_reference`` returns); ``window`` (W) is the crossfade width in frames. Returns
        [C, F, H, W] in [0, 1], format-identical to ``_build_crossfade_null``. Schedule: n frames,
        c=(n-1)//2, a=c-W//2, b=c+W//2, alpha_t=clamp((t-a)/(b-a), 0, 1); N_R[:,t]=(1-alpha_t)*first
        + alpha_t*last. W>=n-1 reproduces the full-length crossfade ramp exactly.
        """
        n = pixels.shape[1]
        if n == 1:
            return pixels.clone()
        first = pixels[:, 0].unsqueeze(1)  # [C, 1, H, W]
        last = pixels[:, -1].unsqueeze(1)  # [C, 1, H, W]
        c = (n - 1) // 2
        w = max(1, min(int(window), n - 1))
        a = c - w // 2
        b = c + w // 2
        t = torch.arange(n, device=pixels.device, dtype=pixels.dtype)
        alpha = ((t - a) / (b - a)).clamp(0.0, 1.0).view(1, n, 1, 1)
        return (1.0 - alpha) * first + alpha * last

    @staticmethod
    def _build_vae_lerp_null(latent: Tensor) -> Tensor:
        """Content-matched NULL reference N_R built in VAE-LATENT space: a linear interpolation
        between the reference's first and last LATENT frame, across the temporal latent axis.

        ``latent`` is the reference's own encoded latent [B, C, F, H, W] (exactly what
        ``_encode_video`` returns). Latent-space analogue of ``_build_crossfade_null``; distinct
        from it because the VAE is nonlinear, so a latent lerp is not the encode of a pixel lerp.
        No pixel crossfade and no second VAE encode. Returns [B, C, F, H, W], format-identical.
        """
        n = latent.shape[2]
        if n == 1:
            return latent.clone()
        first = latent[:, :, 0].unsqueeze(2)  # [B, C, 1, H, W]
        last = latent[:, :, -1].unsqueeze(2)  # [B, C, 1, H, W]
        alpha = torch.linspace(0.0, 1.0, n, device=latent.device, dtype=latent.dtype).view(1, 1, n, 1, 1)
        return (1.0 - alpha) * first + alpha * last

    @staticmethod
    def _preprocess_reference(
        video: Tensor,
        target_height: int,
        target_width: int,
        downscale_factor: int = 1,
        temporal_scale_factor: int = 1,
    ) -> tuple[Tensor, Tensor]:
        """Preprocess reference video. Returns (preprocessed [-1,1], pixels [0,1])."""
        ref_height = target_height // downscale_factor
        ref_width = target_width // downscale_factor
        if ref_height % 32 != 0 or ref_width % 32 != 0:
            raise ValueError(
                f"Scaled reference dimensions ({ref_height}x{ref_width}) must be divisible by 32. "
                f"Original: {target_height}x{target_width}, downscale_factor: {downscale_factor}"
            )

        video = ValidationRunner._resize_and_center_crop(video, ref_height, ref_width)
        video = rearrange(video, "f c h w -> 1 c f h w")
        valid_frames = (video.shape[2] - 1) // 8 * 8 + 1
        video = video[:, :, :valid_frames]

        # VAE-aligned temporal subsampling: keep frame 0, then every Nth frame
        if temporal_scale_factor > 1:
            indices = [0, *list(range(1, video.shape[2], temporal_scale_factor))]
            video = video[:, :, indices]

        pixels = video[0].clone()
        preprocessed = video * 2.0 - 1.0
        return preprocessed, pixels

    @staticmethod
    def _encode_video(video: Tensor, vae_encoder: torch.nn.Module, device: torch.device) -> Tensor:
        """Encode a [B, C, F, H, W] video tensor through the VAE. Returns latent on CPU."""
        vae_encoder.to(device)
        latent = vae_encoder.tiled_encode(video.to(dtype=torch.bfloat16), TilingConfig.default())
        vae_encoder.to("cpu")
        return latent.cpu()


def _build_spatial_crop_mask(
    region: tuple[int, int, int, int], target_shape: VideoLatentShape, device: torch.device
) -> Tensor:
    """Build a binary mask from a pixel-space spatial region (y1, x1, y2, x2)."""
    y1, x1, y2, x2 = region
    _, _, frames, height, width = target_shape.to_torch_shape()

    def to_latent(v: int, scale: int, max_v: int) -> int:
        return max(0, min(v // scale, max_v))

    ly1 = to_latent(y1, VIDEO_SCALE_FACTORS.height, height)
    ly2 = to_latent(y2, VIDEO_SCALE_FACTORS.height, height)
    lx1 = to_latent(x1, VIDEO_SCALE_FACTORS.width, width)
    lx2 = to_latent(x2, VIDEO_SCALE_FACTORS.width, width)

    spatial_mask = torch.zeros(height, width, dtype=torch.float32, device=device)
    spatial_mask[ly1:ly2, lx1:lx2] = 1.0

    return spatial_mask.unsqueeze(0).unsqueeze(0).expand(1, frames, -1, -1)  # [1, F, H, W]


def _concatenate_videos_side_by_side(left_video: Tensor, right_video: Tensor) -> Tensor:
    """Concatenate two [C, F, H, W] videos horizontally, matching height and padding frames."""
    left_height, left_width = left_video.shape[2], left_video.shape[3]
    right_height = right_video.shape[2]
    if left_height != right_height:
        scale = right_height / left_height
        new_width = int(left_width * scale)
        c, f, h, w = left_video.shape
        left_video = left_video.reshape(c * f, 1, h, w)
        left_video = TF.resize(left_video, size=[right_height, new_width], interpolation=InterpolationMode.BICUBIC)
        left_video = left_video.clamp(0, 1)
        left_video = left_video.reshape(c, f, right_height, new_width)
    left_frames, right_frames = left_video.shape[1], right_video.shape[1]
    if left_frames < right_frames:
        padding = left_video[:, -1:].expand(-1, right_frames - left_frames, -1, -1)
        left_video = torch.cat([left_video, padding], dim=1)
    elif right_frames < left_frames:
        padding = right_video[:, -1:].expand(-1, left_frames - right_frames, -1, -1)
        right_video = torch.cat([right_video, padding], dim=1)
    return torch.cat([left_video, right_video], dim=3)
