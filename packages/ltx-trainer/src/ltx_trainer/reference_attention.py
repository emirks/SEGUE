"""One-way reference attention for the IC-LoRA reference channel (ctt_v2 T6(a)).

THE DEFECT THIS FIXES
---------------------
The stock IC-LoRA reference block is fully BIDIRECTIONAL. Two independent code
paths make it so:

* Training (``FlexibleStrategy._process_modality``) builds its ``Modality``
  without an ``attention_mask`` at all, so no self-attention mask ever exists.
* Inference (``VideoConditionByReferenceLatent.apply_to``) calls
  ``update_attention_mask(..., attention_mask=None, ...)``, which returns ``None``
  when no mask is present and otherwise pads the new tokens with 1s. Either
  branch leaves the reference block unrestricted.

So the target reads the reference (intended) AND the *noisy* target writes into
the clean reference tokens at every layer (not intended). That second direction
is an appearance-leakage path: the reference representation the model reads back
has already been contaminated by the thing it is supposed to be independent of.

THE FIX
-------
Zero the reference->noisy block of the self-attention mask. Target->reference
stays fully open, reference->reference stays fully open, noisy->noisy stays fully
open. Under this mask the reference block is a read-only context bank whose
representation is a pure function of the reference latents.

WHY THIS MODULE LIVES IN ltx-trainer
------------------------------------
Conceptually ``build_one_way_reference_mask`` belongs beside the other mask
helpers in ``ltx_core.conditioning.mask_utils``. It cannot live there: jobs run
with ``PYTHONPATH=$LAB/LTX-2-bneck/packages/ltx-trainer/src`` while ``ltx_core``
resolves through a ``.pth`` to the pristine ``LTX-2-official`` checkout -- the
checkout the trainer-equivalence check depends on staying unmodified. Anything
placed in this worktree's ``ltx-core`` would simply never be imported. Keeping
the surgery inside ``ltx-trainer`` is the campaign's established isolation
pattern (every prior ``bneck`` commit does the same).

LAYOUT IS EXPLICIT, NOT ASSUMED
-------------------------------
The two call sites order the sequence differently:

* trainer  -> ``[ref | noisy]``  (``flexible.py``: ``cat([cond_latents, noisy_latents])``)
* inference -> ``[noisy | ref]``  (``reference_video_cond.py``: ``cat([state.latent, zeros])``)

which is why ``ref_first`` is a required argument. The two masks are transposes
of each other under the block permutation; ``tests/test_oneway_reference_mask.py``
asserts exactly that, and it is the train==inference gate for this intervention.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from ltx_core.conditioning.item import ConditioningItem
from ltx_core.tools import LatentTools
from ltx_core.types import LatentState


def build_one_way_reference_mask(
    num_ref_tokens: int,
    num_noisy_tokens: int,
    ref_first: bool,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the ``(B, T, T)`` one-way reference self-attention mask.

    Args:
        num_ref_tokens: Number of reference tokens M.
        num_noisy_tokens: Number of noisy target tokens N.
        ref_first: True when the reference occupies positions ``[0:M]`` (trainer
            layout), False when it occupies ``[N:N+M]`` (inference layout).
        batch_size: Batch size B.
        device: Device for the output tensor.
        dtype: Data type for the output tensor -- use the latent dtype.

    Returns:
        Mask of shape ``(B, T, T)`` with ``T = M + N``, values in ``{0.0, 1.0}``.
        Rows are queries, columns are keys. Consumed by
        ``TransformerArgs._prepare_self_attention_mask``, which maps 1.0 to no
        bias and 0.0 to the dtype minimum.
    """
    total = num_ref_tokens + num_noisy_tokens
    mask = torch.ones((batch_size, total, total), device=device, dtype=dtype)
    if ref_first:
        ref = slice(0, num_ref_tokens)
        noisy = slice(num_ref_tokens, total)
    else:
        noisy = slice(0, num_noisy_tokens)
        ref = slice(num_noisy_tokens, total)
    # The single edit that defines the intervention: a reference query may not
    # read a noisy key.
    mask[:, ref, noisy] = 0.0
    return mask


class ConditioningItemOneWayWrapper(ConditioningItem):
    """Wrap a reference conditioning item so its tokens cannot attend to noisy tokens.

    The inner conditioning appends its tokens as usual; this wrapper then installs
    the one-way mask over the resulting sequence. Kept separate from
    ``ConditioningItemAttentionStrengthWrapper``, whose ``attention_mask`` is a
    symmetric per-token *strength* -- a different knob that cannot express a
    direction.

    Must wrap the only conditioning item that appends tokens: the mask is defined
    against a two-block ``[noisy | ref]`` sequence, so a second appended block, or
    a pre-existing mask, would make the row layout ambiguous. Both raise rather
    than silently masking the wrong rows.

    Example::
        cond = ConditioningItemOneWayWrapper(
            VideoConditionByReferenceLatent(latent=ref, strength=1.0)
        )
        state = cond.apply_to(latent_state, latent_tools)
    """

    def __init__(self, conditioning: ConditioningItem):
        self.conditioning = conditioning

    def apply_to(
        self,
        latent_state: LatentState,
        latent_tools: LatentTools,
    ) -> LatentState:
        original_state = latent_state
        num_noisy_tokens = latent_tools.target_shape.token_count()

        if original_state.latent.shape[1] != num_noisy_tokens:
            raise ValueError(
                "ConditioningItemOneWayWrapper requires the reference to be the only appended "
                f"conditioning block, but the sequence already holds {original_state.latent.shape[1]} "
                f"tokens against {num_noisy_tokens} noisy tokens."
            )
        if original_state.attention_mask is not None:
            raise ValueError(
                "ConditioningItemOneWayWrapper cannot compose with an existing attention mask; "
                "the one-way mask is built over the whole sequence."
            )

        new_state = self.conditioning.apply_to(latent_state, latent_tools)

        num_new_tokens = new_state.latent.shape[1] - original_state.latent.shape[1]
        if num_new_tokens == 0:
            return new_state

        mask = build_one_way_reference_mask(
            num_ref_tokens=num_new_tokens,
            num_noisy_tokens=num_noisy_tokens,
            ref_first=False,  # inference appends the reference AFTER the noisy tokens
            batch_size=new_state.latent.shape[0],
            device=new_state.latent.device,
            dtype=new_state.latent.dtype,
        )
        return replace(new_state, attention_mask=mask)
