"""Unit tests for the causal-VAE endpoint-bleed fix (``cond_clean_latents_dir``).

The fix lets intrinsic conditions (prefix/suffix/mask) pin their CLEAN latents from a
separate precomputed source — a standalone encode of the trailing frames, matching
inference — instead of the full-video encode whose last latent frame carries middle-clip
context through the causal VAE's backward receptive field. Covers:

  - flags-off (no ``cond_clean_latents_dir``) is bitwise-identical to pointing the dir at a
    byte-copy of the generated latents => the unset path is unchanged (advisor gate: unit c)
  - with a DISTINCT cond_clean source, ONLY the pinned (conditioned) tokens take the
    cond_clean values; generated tokens, timesteps, and loss mask are untouched (the fix)
  - get_data_sources registers the dir only when set
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from ltx_trainer.training_strategies.flexible import (
    FlexibleStrategy,
    FlexibleStrategyConfig,
    MaskConditionConfig,
    ModalityConfig,
)

B, C, F, H, W = 1, 8, 16, 3, 4
SEQ = F * H * W
TPF = H * W  # tokens per latent frame (frame-major patchify order)


class StubSampler:
    def __init__(self, sigma):
        self.sigma = sigma

    def sample_for(self, latents):
        return torch.full((latents.shape[0],), self.sigma, dtype=latents.dtype, device=latents.device)


def _latent_entry(g, dtype):
    t_ = lambda v: torch.tensor([v])  # noqa: E731
    return {
        "latents": torch.randn(B, C, F, H, W, generator=g, dtype=dtype),
        "num_frames": t_(F),
        "height": t_(H),
        "width": t_(W),
        "fps": torch.tensor([24.0]),
    }


def make_batch(two_sided: bool, cond_clean: str | None, seed: int = 0, dtype=torch.float32):
    """cond_clean in {None, 'copy' (==video_latents), 'distinct' (independent tensor)}."""
    g = torch.Generator().manual_seed(seed)
    vid = _latent_entry(g, dtype)
    mask = torch.zeros(B, F, H, W)
    mask[:, [0, 1] + ([F - 1] if two_sided else [])] = 1.0
    batch = {
        "video_latents": vid,
        "masks": {"mask": mask},
        "conditions": {
            "video_prompt_embeds": torch.randn(B, 7, 16, generator=g),
            "audio_prompt_embeds": torch.randn(B, 7, 16, generator=g),
            "prompt_attention_mask": torch.ones(B, 7, dtype=torch.bool),
        },
    }
    if cond_clean == "copy":
        batch["cond_clean_latents"] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in vid.items()}
    elif cond_clean == "distinct":
        batch["cond_clean_latents"] = _latent_entry(torch.Generator().manual_seed(seed + 999), dtype)
    return batch


def _cfg(with_dir: bool) -> FlexibleStrategyConfig:
    return FlexibleStrategyConfig(
        name="flexible",
        video=ModalityConfig(
            is_generated=True,
            latents_dir="latents",
            cond_clean_latents_dir=("cond_clean_latents" if with_dir else None),
            conditions=[MaskConditionConfig(type="mask", mask_dir="masks", probability=1.0)],
        ),
    )


def _run(cfg, batch, sigma=0.6, seed=123):
    torch.manual_seed(seed)
    return FlexibleStrategy(cfg).prepare_training_inputs(batch, StubSampler(sigma))


@pytest.mark.parametrize("two_sided", [True, False])
def test_flags_off_equals_cond_clean_copy(two_sided):
    """Unset dir == pointing dir at a byte-copy of the generated latents (bitwise)."""
    off = _run(_cfg(False), make_batch(two_sided, None))
    cp = _run(_cfg(True), make_batch(two_sided, "copy"))
    assert torch.equal(off.video.latent, cp.video.latent)
    assert torch.equal(off.video.timesteps, cp.video.timesteps)
    assert torch.equal(off.video_loss_mask, cp.video_loss_mask)
    assert torch.equal(off.video_targets, cp.video_targets)


@pytest.mark.parametrize("two_sided", [True, False])
def test_distinct_cond_clean_overrides_only_pinned(two_sided):
    """A distinct cond_clean source changes ONLY the pinned tokens; nothing else moves."""
    off = _run(_cfg(False), make_batch(two_sided, None))
    dist = _run(_cfg(True), make_batch(two_sided, "distinct"))

    pinned = torch.zeros(SEQ, dtype=torch.bool)
    pinned[: 2 * TPF] = True  # prefix frames 0, 1
    if two_sided:
        pinned[-TPF:] = True  # suffix frame F-1

    # Generated (unpinned) tokens are byte-identical to the flags-off run.
    assert torch.equal(dist.video.latent[:, ~pinned, :], off.video.latent[:, ~pinned, :])
    # Every pinned token actually changed (distinct clean source differs there).
    per_token_absdiff = (dist.video.latent - off.video.latent).abs().sum(dim=-1).squeeze(0)  # [SEQ]
    assert (per_token_absdiff[pinned] > 0).all()
    assert (per_token_absdiff[~pinned] == 0).all()
    # Mask geometry (timesteps, loss mask) is untouched — only the clean VALUES differ.
    assert torch.equal(dist.video.timesteps, off.video.timesteps)
    assert torch.equal(dist.video_loss_mask, off.video_loss_mask)


def test_get_data_sources_registers_cond_clean_only_when_set():
    assert "cond_clean_latents" in _cfg(True).get_data_sources()
    assert "cond_clean_latents" not in _cfg(False).get_data_sources()
