"""Operator-token encoder — the bottleneck reference channel (exp_078, campaign `bneck`).

Replaces the raw in-context reference video with **K learned tokens**, so the pretrained
copy circuit has no full-resolution reference to attend to.

The encoder consumes the demo's own patchified latent tokens and emits a *tiny latent video*
of shape ``(128, F_out, H_out, W_out)``. That tiny video is then handed to the **existing**
reference path — patchified, RoPE-positioned, marked clean (timestep 0, no loss) and
concatenated to the target sequence — so training and inference reuse the machinery the
model already understands (``FlexibleStrategy._apply_reference_condition`` and
``VideoConditionByReferenceLatent``). No transformer changes.

Two design points, both load-bearing:

* **Segment embedding.** The reference's own endpoints are marked with a 3-way learned
  embedding (prefix / middle / suffix latent frames), matching the conditioning window rule
  (prefix = first 2 latent frames, suffix = last 1). This hands the encoder the *subtrahend*:
  it can explain the reference's endpoint content away and encode only the residual program
  — the operator — rather than the demo's appearance.
* **Zero-initialised output.** The final projection starts at zero, so the tokens begin as a
  null tiny video and the model starts from exactly the no-reference behaviour. Gradients
  still flow through the attention values (ControlNet-style), so the channel can come alive
  without injecting noise into a converged base.
"""

import math

import torch
from torch import Tensor, nn


class _PerceiverBlock(nn.Module):
    """One latent-bottleneck block: queries read the reference, then talk among themselves.

    Cross-attention is queries←reference (cost O(K·N)), which is what keeps the encoder cheap:
    the reference's ~4800 tokens are never self-attended.
    """

    def __init__(self, width: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_q_cross = nn.LayerNorm(width)
        self.norm_kv_cross = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, num_heads, batch_first=True)

        self.norm_self = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, num_heads, batch_first=True)

        self.norm_ff = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.ff = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, queries: Tensor, context: Tensor) -> Tensor:
        q = self.norm_q_cross(queries)
        kv = self.norm_kv_cross(context)
        queries = queries + self.cross_attn(q, kv, kv, need_weights=False)[0]

        s = self.norm_self(queries)
        queries = queries + self.self_attn(s, s, s, need_weights=False)[0]

        queries = queries + self.ff(self.norm_ff(queries))
        return queries


class OperatorTokenEncoder(nn.Module):
    """Demo latents -> K operator tokens, shaped as a tiny latent video.

    Args:
        token_shape: ``(F, H, W)`` of the emitted tiny latent video. ``K = F*H*W``. The shape is
            not free: the reference path infers its scale factors from tensor shapes and requires
            ``target_h // H == target_w // W`` and ``(F_target - 1) % (F - 1) == 0``.
        latent_channels: latent token dim (128 for LTX-2).
        width: encoder working width.
        depth: number of Perceiver blocks.
        num_heads: attention heads.
        prefix_latent_frames / suffix_latent_frames: the conditioning window, in *latent* frames,
            used to build the segment embedding. Must match the training conditioning rule.
    """

    SEGMENT_PREFIX = 0
    SEGMENT_MIDDLE = 1
    SEGMENT_SUFFIX = 2

    def __init__(
        self,
        token_shape: tuple[int, int, int] = (6, 4, 3),
        latent_channels: int = 128,
        width: int = 512,
        depth: int = 2,
        num_heads: int = 8,
        prefix_latent_frames: int = 2,
        suffix_latent_frames: int = 1,
        skip_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_shape = tuple(token_shape)
        self.latent_channels = latent_channels
        self.prefix_latent_frames = prefix_latent_frames
        self.suffix_latent_frames = suffix_latent_frames
        # Pooled-demo skip (campaign `bneck`, retry b1r). skip_scale=0 => the original B1 encoder
        # (learned tokens only). skip_scale>0 adds s * AdaptiveAvgPool3d(demo_latents -> token grid)
        # to the output, making the tokens demo-DEPENDENT by construction: the constant-token
        # collapse B1 fell into (cross-demo sensitivity ~0.002 despite substantial magnitude) is then
        # architecturally unreachable, since every step sees an O(1) demo-varying signal. The learned
        # Perceiver becomes a residual on top of a fixed 72-token demo thumbnail. s is a measured
        # constant (raw-latent RMS / pooled RMS) so the skip's RMS ~= 1.0x the raw reference latents.
        self.skip_scale = float(skip_scale)

        self.num_tokens = int(math.prod(self.token_shape))

        self.input_proj = nn.Linear(latent_channels, width)
        # Fourier-style coordinate features (f, h, w), each normalised to [0, 1] -> sin/cos bands.
        self.num_pos_bands = 8
        self.pos_proj = nn.Linear(3 * 2 * self.num_pos_bands, width)
        self.segment_embed = nn.Embedding(3, width)

        self.queries = nn.Parameter(torch.randn(self.num_tokens, width) * 0.02)
        self.blocks = nn.ModuleList([_PerceiverBlock(width, num_heads) for _ in range(depth)])

        self.norm_out = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, latent_channels)
        # Start as a null tiny video: the run begins at exactly the no-reference behaviour.
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _coordinate_features(self, num_frames: int, height: int, width: int, device: torch.device) -> Tensor:
        """Fourier features over normalised (f, h, w). Returns [N, 3*2*bands] in patchifier order."""
        f = torch.arange(num_frames, device=device, dtype=torch.float32)
        h = torch.arange(height, device=device, dtype=torch.float32)
        w = torch.arange(width, device=device, dtype=torch.float32)
        f = f / max(num_frames - 1, 1)
        h = h / max(height - 1, 1)
        w = w / max(width - 1, 1)
        # Patchifier order is frame-major, then height, then width: i = f*(H*W) + h*W + w.
        grid = torch.stack(torch.meshgrid(f, h, w, indexing="ij"), dim=-1).reshape(-1, 3)

        bands = 2.0 ** torch.arange(self.num_pos_bands, device=device, dtype=torch.float32)
        scaled = grid.unsqueeze(-1) * bands * math.pi
        return torch.cat([scaled.sin(), scaled.cos()], dim=-1).reshape(grid.shape[0], -1)

    def _segment_ids(self, num_frames: int, height: int, width: int, device: torch.device) -> Tensor:
        """Per-token prefix/middle/suffix id — the encoder's view of the reference's own endpoints."""
        per_frame = height * width
        frame_ids = torch.full((num_frames,), self.SEGMENT_MIDDLE, device=device, dtype=torch.long)
        frame_ids[: self.prefix_latent_frames] = self.SEGMENT_PREFIX
        if self.suffix_latent_frames > 0:
            frame_ids[-self.suffix_latent_frames :] = self.SEGMENT_SUFFIX
        return frame_ids.repeat_interleave(per_frame)

    def forward(self, reference_latents: Tensor) -> Tensor:
        """``[B, C, F, H, W]`` reference latents -> ``[B, C, F_out, H_out, W_out]`` tiny latent video."""
        if reference_latents.dim() != 5:
            raise ValueError(f"expected reference latents [B, C, F, H, W], got {tuple(reference_latents.shape)}")
        batch, channels, num_frames, height, width = reference_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"expected {self.latent_channels} latent channels, got {channels}")

        device = reference_latents.device
        dtype = self.input_proj.weight.dtype

        # Patchify in the same order the model uses: "b c (f) (h) (w) -> b (f h w) c".
        tokens = reference_latents.permute(0, 2, 3, 4, 1).reshape(batch, -1, channels).to(dtype)

        x = self.input_proj(tokens)
        x = x + self.pos_proj(self._coordinate_features(num_frames, height, width, device).to(dtype))
        x = x + self.segment_embed(self._segment_ids(num_frames, height, width, device)).unsqueeze(0).to(dtype)

        queries = self.queries.unsqueeze(0).expand(batch, -1, -1).to(dtype)
        for block in self.blocks:
            queries = block(queries, x)

        out = self.output_proj(self.norm_out(queries))  # [B, K, C]

        f_out, h_out, w_out = self.token_shape
        tiny = out.reshape(batch, f_out, h_out, w_out, channels).permute(0, 4, 1, 2, 3).contiguous()

        if self.skip_scale != 0.0:
            # Demo-dependent skip: pool the demo latents [B,C,F,H,W] to the token grid and add.
            # Computed in fp32 for a stable pool, cast back to the learned-token dtype.
            skip = torch.nn.functional.adaptive_avg_pool3d(
                reference_latents.float(), self.token_shape
            ).to(tiny.dtype)
            tiny = tiny + self.skip_scale * skip

        return tiny
