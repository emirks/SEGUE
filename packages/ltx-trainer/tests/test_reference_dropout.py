"""Gate for reference dropout (ctt_v2 T6(c), training half).

The advisor ruled reference-dropout p=0.1 rides the ctt_v2 retrain, because without it in
training the per-condition lambda_ref CFG knob can never be tested on the resulting
checkpoint without paying for a second ~13 H100-h retrain.

No new code was needed: ``ReferenceConditionConfig.probability`` ALREADY is reference
dropout -- ``_apply_reference_condition`` returns early on a failed draw, leaving the
sequence target-only. ``probability: 0.9`` therefore == p=0.1 dropout. This file exists to
pin that equivalence, because "the feature already exists" is a claim that has to be
checkable rather than remembered.

What is asserted:
1.  Default is ``probability == 1.0`` -- dropout OFF. Every certified baseline was trained
    on that path.
2.  A dropped step returns its inputs UNCHANGED and installs no attention mask. If a dropped
    step leaked a mask sized for a sequence that has no reference block, the transformer
    would receive a mask whose shape disagrees with the latent.
3.  The realised drop rate at ``probability=0.9`` is ~10%, drawn from the torch RNG so it is
    reproducible under ``torch.manual_seed``.

Run:
    cd $LAB/LTX-2-bneck/packages/ltx-trainer
    PYTHONPATH=src $LAB/LTX-2-official/.venv/bin/python -m pytest \
        tests/test_reference_dropout.py -v
"""

from __future__ import annotations

import torch

from ltx_trainer.training_strategies.flexible import (
    FlexibleStrategy,
    FlexibleStrategyConfig,
    ModalityConfig,
    ReferenceConditionConfig,
)

N_NOISY = 12
DIM = 4


def _strategy(probability: float, attention: str = "bidirectional") -> FlexibleStrategy:
    cfg = FlexibleStrategyConfig(
        video=ModalityConfig(
            is_generated=True,
            latents_dir="latents",
            conditions=[
                ReferenceConditionConfig(
                    latents_dir="reference_latents",
                    probability=probability,
                    attention=attention,
                )
            ],
        )
    )
    return FlexibleStrategy(cfg)


def _inputs():
    noisy = torch.randn(1, N_NOISY, DIM)
    positions = torch.zeros(1, 3, N_NOISY, 2)
    timesteps = torch.ones(1, N_NOISY)
    loss_mask = torch.ones(1, N_NOISY, dtype=torch.bool)
    targets = torch.randn(1, N_NOISY, DIM)
    return noisy, positions, timesteps, loss_mask, targets


def test_default_probability_is_one_dropout_off():
    """The incumbent path must stay the default: reference applied on every step."""
    cfg = ReferenceConditionConfig(latents_dir="reference_latents")
    assert cfg.probability == 1.0


def test_dropped_step_returns_inputs_unchanged_and_no_mask():
    """probability=0.0 always drops. The step must be a pure no-op."""
    strategy = _strategy(probability=0.0, attention="one_way")
    noisy, positions, timesteps, loss_mask, targets = _inputs()

    out = strategy._apply_reference_condition(
        noisy_latents=noisy,
        positions=positions,
        timesteps=timesteps,
        loss_mask=loss_mask,
        targets=targets,
        batch={},  # never touched: the early return precedes every batch access
        config=strategy.config.video.conditions[0],
        modality_key="video",
    )
    o_noisy, o_pos, o_ts, o_lm, o_tgt, o_mask = out

    assert o_mask is None, "a dropped step has no reference block, so it must install no mask"
    assert torch.equal(o_noisy, noisy)
    assert torch.equal(o_pos, positions)
    assert torch.equal(o_ts, timesteps)
    assert torch.equal(o_lm, loss_mask)
    assert torch.equal(o_tgt, targets)
    assert o_noisy.shape[1] == N_NOISY, "sequence must stay target-only"


def test_drop_rate_matches_configured_probability():
    """probability=0.9 realises ~10% dropout, measured through the real code path.

    A KEPT draw falls through to ``batch[config.latents_dir]`` and raises KeyError on the
    empty batch; a DROPPED draw returns early. That difference is what is counted, so the
    rate is read off the actual branch taken rather than off a re-simulated RNG.
    """
    strategy = _strategy(probability=0.9)
    config = strategy.config.video.conditions[0]
    noisy, positions, timesteps, loss_mask, targets = _inputs()

    trials, dropped = 4000, 0
    torch.manual_seed(0)
    for _ in range(trials):
        try:
            out = strategy._apply_reference_condition(
                noisy_latents=noisy,
                positions=positions,
                timesteps=timesteps,
                loss_mask=loss_mask,
                targets=targets,
                batch={},
                config=config,
                modality_key="video",
            )
        except KeyError:
            continue  # draw kept the reference
        assert out[5] is None, "a dropped step must install no attention mask"
        assert out[0].shape[1] == N_NOISY, "a dropped step must leave the sequence target-only"
        dropped += 1

    rate = dropped / trials
    assert 0.07 < rate < 0.13, f"realised dropout rate {rate:.3f} is not ~0.10 for probability=0.9"
