"""Gate for the one-way reference attention mask (ctt_v2 T6(a)).

Three things are asserted, in the order they can break:

1.  The default (``attention="bidirectional"``) path installs no mask at all, so
    the incumbent IC-LoRA behaviour is untouched. Every certified number in the
    campaign came from that path; if this test fails, the baselines are invalid.
2.  The mask's block structure is what the intervention claims: reference queries
    cannot read noisy keys, and nothing else is restricted.
3.  train == inference. The trainer lays the sequence out as ``[ref | noisy]`` and
    inference as ``[noisy | ref]``. The two masks must be the SAME mask under that
    block permutation. A mismatch here means the adapter is trained under one
    attention topology and sampled under another -- the exact class of silent
    train/inference drift the campaign treats as a hard gate.

Run:
    cd $LAB/LTX-2-bneck/packages/ltx-trainer
    PYTHONPATH=src $LAB/LTX-2-official/.venv/bin/python -m pytest \
        tests/test_oneway_reference_mask.py -v
"""

from __future__ import annotations

import torch

from ltx_trainer.reference_attention import build_one_way_reference_mask

N_NOISY = 24  # target tokens
N_REF = 10  # reference tokens


def _blocks(mask: torch.Tensor, ref_first: bool) -> dict[str, torch.Tensor]:
    """Slice a (1, T, T) mask into its four query/key blocks."""
    total = mask.shape[-1]
    if ref_first:
        ref, noisy = slice(0, N_REF), slice(N_REF, total)
    else:
        noisy, ref = slice(0, N_NOISY), slice(N_NOISY, total)
    return {
        "noisy_reads_noisy": mask[:, noisy, noisy],
        "noisy_reads_ref": mask[:, noisy, ref],
        "ref_reads_noisy": mask[:, ref, noisy],
        "ref_reads_ref": mask[:, ref, ref],
    }


def test_shape_and_dtype():
    m = build_one_way_reference_mask(
        num_ref_tokens=N_REF,
        num_noisy_tokens=N_NOISY,
        ref_first=True,
        batch_size=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert m.shape == (2, N_REF + N_NOISY, N_REF + N_NOISY)
    assert m.dtype == torch.float32
    # Values are strictly binary: _prepare_self_attention_mask maps 1 -> log(1) = 0
    # and 0 -> finfo.min, so anything in between would be a soft, unintended bias.
    assert set(m.unique().tolist()) == {0.0, 1.0}


def test_block_structure_both_layouts():
    """Exactly one block is closed, in both sequence layouts."""
    for ref_first in (True, False):
        m = build_one_way_reference_mask(
            num_ref_tokens=N_REF,
            num_noisy_tokens=N_NOISY,
            ref_first=ref_first,
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        b = _blocks(m, ref_first)
        assert (b["ref_reads_noisy"] == 0).all(), f"ref->noisy must be closed (ref_first={ref_first})"
        assert (b["noisy_reads_ref"] == 1).all(), f"noisy->ref must stay open (ref_first={ref_first})"
        assert (b["ref_reads_ref"] == 1).all(), f"ref->ref must stay open (ref_first={ref_first})"
        assert (b["noisy_reads_noisy"] == 1).all(), f"noisy->noisy must stay open (ref_first={ref_first})"


def test_train_equals_inference_under_block_permutation():
    """THE GATE: the trainer mask and the inference mask are the same mask.

    Build both, permute the inference layout ``[noisy | ref]`` into the trainer
    layout ``[ref | noisy]``, and require bitwise equality.
    """
    kw = dict(
        num_ref_tokens=N_REF,
        num_noisy_tokens=N_NOISY,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    train_mask = build_one_way_reference_mask(ref_first=True, **kw)
    infer_mask = build_one_way_reference_mask(ref_first=False, **kw)

    # Inference order is [noisy(0:N) | ref(N:N+M)]; reindex to [ref | noisy].
    perm = torch.cat(
        [
            torch.arange(N_NOISY, N_NOISY + N_REF),  # ref block
            torch.arange(0, N_NOISY),  # noisy block
        ]
    )
    infer_as_train = infer_mask[:, perm][:, :, perm]

    assert torch.equal(train_mask, infer_as_train), (
        "train and inference one-way masks disagree under the block permutation; "
        "an adapter trained with this mask would be sampled under a different "
        "attention topology"
    )


def test_bidirectional_default_installs_no_mask():
    """The config default must leave the incumbent path completely untouched.

    Asserted on the schema rather than by running a training step: a non-default
    value here is what silently switches every run onto the masked path.
    """
    from ltx_trainer.training_strategies.flexible import ReferenceConditionConfig

    cfg = ReferenceConditionConfig(latents_dir="reference_latents")
    assert cfg.attention == "bidirectional"

    from ltx_trainer.config import ReferenceConditionConfig as InferenceReferenceConditionConfig

    infer_cfg = InferenceReferenceConditionConfig(video="ref.mp4")
    assert infer_cfg.attention == "bidirectional"


def test_one_way_is_not_symmetric():
    """Guard against a symmetric mask sneaking in.

    ``build_attention_mask`` in ltx-core writes the same cross_mask into BOTH the
    noisy->ref and ref->noisy blocks, so it cannot express a direction. If someone
    later routes this through that helper, this test fails.
    """
    m = build_one_way_reference_mask(
        num_ref_tokens=N_REF,
        num_noisy_tokens=N_NOISY,
        ref_first=True,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert not torch.equal(m, m.transpose(-1, -2)), "mask is symmetric -- the direction was lost"
