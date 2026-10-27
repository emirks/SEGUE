"""THE GATE for the split one-way attention path (ctt_v2 T6(a)).

The advisor pre-registered this before the throughput probe ran:

    ">30% or OOM: do the two-call split, but it may not ride the retrain until it passes a
     numerical-equivalence gate against the dense-mask implementation (same fixed batch, same
     seed, max abs diff within bf16 tolerance on the attention output) -- that single test
     catches the RoPE-slicing class of bug. Do not launch the retrain with an
     unequivalence-tested split under schedule pressure."

The probe came back at **3.06x** for the dense mask (26.97 -> 82.49 ms fwd+bwd attention at
T=9600 on an L40S) against a 30% bar, and the split at **0.81x**. So the split ships, and this
file is the precondition.

What is compared: the SAME `Attention` module, same seed, same inputs, run twice --
  (A) `mask=<dense one-way bias>`   -- the reference semantics
  (B) `oneway_ref_tokens=M`          -- the fast structural path
They must agree to floating-point tolerance. Both sequence layouts are tested, because the
trainer emits `[ref | noisy]` and inference emits `[noisy | ref]`, and a split that silently
masks the wrong half would still look self-consistent.

Run:
    cd $LAB/LTX-2-bneck/packages/ltx-trainer
    PYTHONPATH=../ltx-core/src:src $LAB/LTX-2-official/.venv/bin/python -m pytest \
        tests/test_oneway_split_equivalence.py -v
"""

from __future__ import annotations

import pytest
import torch

from ltx_core.model.transformer.attention import Attention
from ltx_trainer.reference_attention import build_one_way_reference_mask

HEADS = 4
DIM_HEAD = 16
DIM = HEADS * DIM_HEAD
N_REF = 6
N_NOISY = 10
TOTAL = N_REF + N_NOISY


def _dense_bias(ref_first: bool, dtype: torch.dtype) -> torch.Tensor:
    """The (B, 1, T, T) additive bias TransformerArgs._prepare_self_attention_mask produces."""
    mask = build_one_way_reference_mask(
        num_ref_tokens=N_REF,
        num_noisy_tokens=N_NOISY,
        ref_first=ref_first,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    finfo = torch.finfo(dtype)
    bias = torch.full_like(mask, finfo.min, dtype=dtype)
    bias[mask > 0] = 0.0
    return bias.unsqueeze(1)


def _module(dtype: torch.dtype) -> Attention:
    torch.manual_seed(0)
    attn = Attention(query_dim=DIM, heads=HEADS, dim_head=DIM_HEAD)
    return attn.to(dtype).eval()


@pytest.mark.parametrize("ref_first", [True, False], ids=["trainer[ref|noisy]", "infer[noisy|ref]"])
def test_split_matches_dense_mask(ref_first: bool):
    dtype = torch.float32  # tightest comparison; bf16 checked separately below
    attn = _module(dtype)
    torch.manual_seed(1)
    x = torch.randn(1, TOTAL, DIM, dtype=dtype)

    with torch.no_grad():
        out_dense = attn(x, mask=_dense_bias(ref_first, dtype))
        out_split = attn(x, oneway_ref_tokens=N_REF, oneway_ref_first=ref_first)

    assert out_dense.shape == out_split.shape == (1, TOTAL, DIM)
    max_abs = (out_dense - out_split).abs().max().item()
    assert max_abs < 1e-5, (
        f"split and dense one-way attention disagree by {max_abs:.2e} (ref_first={ref_first}); "
        f"the split is masking a different set of pairs than the mask does"
    )


@pytest.mark.parametrize("ref_first", [True, False], ids=["trainer[ref|noisy]", "infer[noisy|ref]"])
def test_split_matches_dense_mask_bf16(ref_first: bool):
    """Same check in the dtype training actually runs in."""
    dtype = torch.bfloat16
    attn = _module(dtype)
    torch.manual_seed(1)
    x = torch.randn(1, TOTAL, DIM).to(dtype)

    with torch.no_grad():
        out_dense = attn(x, mask=_dense_bias(ref_first, dtype))
        out_split = attn(x, oneway_ref_tokens=N_REF, oneway_ref_first=ref_first)

    max_abs = (out_dense.float() - out_split.float()).abs().max().item()
    assert max_abs < 5e-2, f"bf16 split/dense disagreement {max_abs:.2e} exceeds bf16 tolerance"


def test_split_actually_restricts():
    """A guard against the gate passing vacuously.

    If the split silently did nothing, it would equal UNRESTRICTED attention, and the
    equivalence test above would then only prove the dense mask also does nothing. So require
    the split to differ from the unmasked result.
    """
    dtype = torch.float32
    attn = _module(dtype)
    torch.manual_seed(1)
    x = torch.randn(1, TOTAL, DIM, dtype=dtype)

    with torch.no_grad():
        out_free = attn(x)
        out_split = attn(x, oneway_ref_tokens=N_REF, oneway_ref_first=True)

    # only the reference rows should change; the target rows see the whole sequence either way
    ref_delta = (out_free[:, :N_REF] - out_split[:, :N_REF]).abs().max().item()
    tgt_delta = (out_free[:, N_REF:] - out_split[:, N_REF:]).abs().max().item()
    assert ref_delta > 1e-4, "reference rows unchanged -- the restriction is not being applied"
    assert tgt_delta < 1e-5, f"target rows changed by {tgt_delta:.2e} -- the split leaked into them"


def test_mask_and_split_are_mutually_exclusive():
    attn = _module(torch.float32)
    x = torch.randn(1, TOTAL, DIM)
    with pytest.raises(ValueError, match="two encodings of the same thing"):
        attn(x, mask=_dense_bias(True, torch.float32), oneway_ref_tokens=N_REF)
