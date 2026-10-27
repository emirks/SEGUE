"""Endpoint conditioning windows — the one rule for how a start/end clip reaches the model.

SEGUE conditions on the FIRST 9 pixel frames of the start clip (2 latent frames: the frame-0
anchor + one group of 8) and on the LAST 9 pixel frames of the end clip, of which the model
consumes 8 (1 latent frame). A static image contributes a single frame. The LTX-2 video VAE
is temporally causal, so these windows are cut into their own short clips and encoded on
their own; encoding a long clip and slicing its latents would let the slice "see" frames the
model never gets at generation time.

The cuts are done with ffmpeg exactly as in the paper's pipeline (libx264, crf 12, 24 fps).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import av

#: pixel frames of the start window handed to the model (-> 2 latent frames)
PX_PREFIX = 9
#: pixel frames cut from the end of the end clip
PX_SUFFIX = 9
#: pixel frames of the end window the model consumes (-> 1 latent frame)
SUFFIX_GEN_FRAMES = 8
#: a static image contributes one frame (the frame-0 anchor used by the single-sided strata)
IMAGE_PREFIX_FRAMES = 1

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic"}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # noqa: PLC0415  (a dependency of ltx-trainer)

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("ffmpeg not found: install ffmpeg or imageio-ffmpeg") from exc


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def count_frames(path: str | Path) -> int:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        return sum(1 for _ in container.decode(stream))


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _encode_args() -> list[str]:
    return ["-r", "24", "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p"]


def cut_start_window(src: str | Path, dst: str | Path, n: int = PX_PREFIX) -> Path:
    """First `n` frames of `src` -> `dst` (idempotent)."""
    dst = Path(dst)
    if not dst.exists():
        _run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
              "-vf", f"select='lt(n,{n})',setpts=N/24/TB", *_encode_args(), str(dst)])
    return dst


def cut_end_window(src: str | Path, dst: str | Path, n: int = PX_SUFFIX) -> Path:
    """Last `n` frames of `src` -> `dst` (idempotent)."""
    dst = Path(dst)
    if not dst.exists():
        total = count_frames(src)
        if total < n:
            raise ValueError(f"{src}: {total} frames, need at least {n}")
        _run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
              "-vf", f"select='gte(n,{total - n})',setpts=N/24/TB", *_encode_args(), str(dst)])
    return dst


def still_clip(image: str | Path, dst: str | Path, n: int = PX_PREFIX) -> Path:
    """A static image repeated for `n` frames -> `dst` (even dimensions for yuv420p)."""
    dst = Path(dst)
    if not dst.exists():
        _run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(image),
              "-frames:v", str(n), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", *_encode_args(), str(dst)])
    return dst
