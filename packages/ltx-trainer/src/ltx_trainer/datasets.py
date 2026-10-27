# Modified by the SEGUE authors (2026). Changes are described in MODIFICATIONS.md at the repository root.
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from einops import rearrange
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from ltx_trainer import logger

# Constants for precomputed data directories
PRECOMPUTED_DIR_NAME = ".precomputed"


class DummyDataset(Dataset):
    """Produce random latents and prompt embeddings. For minimal demonstration and benchmarking purposes"""

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        num_frames: int = 25,
        fps: int = 24,
        dataset_length: int = 200,
        latent_dim: int = 128,
        latent_spatial_compression_ratio: int = 32,
        latent_temporal_compression_ratio: int = 8,
        prompt_embed_dim: int = 4096,
        prompt_sequence_length: int = 256,
    ) -> None:
        if width % 32 != 0:
            raise ValueError(f"Width must be divisible by 32, got {width=}")

        if height % 32 != 0:
            raise ValueError(f"Height must be divisible by 32, got {height=}")

        if num_frames % 8 != 1:
            raise ValueError(f"Number of frames must have a remainder of 1 when divided by 8, got {num_frames=}")

        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.fps = fps
        self.dataset_length = dataset_length
        self.latent_dim = latent_dim
        self.num_latent_frames = (num_frames - 1) // latent_temporal_compression_ratio + 1
        self.latent_height = height // latent_spatial_compression_ratio
        self.latent_width = width // latent_spatial_compression_ratio
        self.latent_sequence_length = self.num_latent_frames * self.latent_height * self.latent_width
        self.prompt_embed_dim = prompt_embed_dim
        self.prompt_sequence_length = prompt_sequence_length

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int) -> dict[str, dict[str, Tensor]]:
        return {
            "latent_conditions": {
                "latents": torch.randn(
                    self.latent_dim,
                    self.num_latent_frames,
                    self.latent_height,
                    self.latent_width,
                ),
                "num_frames": self.num_latent_frames,
                "height": self.latent_height,
                "width": self.latent_width,
                "fps": self.fps,
            },
            "text_conditions": {
                "video_prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),
                "audio_prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),
                "prompt_attention_mask": torch.ones(
                    self.prompt_sequence_length,
                    dtype=torch.bool,
                ),
            },
        }


class PrecomputedDataset(Dataset):
    def __init__(self, data_root: str, data_sources: dict[str, str] | list[str] | None = None) -> None:
        """
        Generic dataset for loading precomputed data from multiple sources.
        Args:
            data_root: Root directory containing preprocessed data
            data_sources: Either:
              - Dict mapping directory names to output keys
              - List of directory names (keys will equal values)
              - None (defaults to ["latents", "conditions"])
        Example:
            # Standard mode (list)
            dataset = PrecomputedDataset("data/", ["latents", "conditions"])
            # Standard mode (dict)
            dataset = PrecomputedDataset("data/", {"latents": "latent_conditions", "conditions": "text_conditions"})
            # IC-LoRA mode
            dataset = PrecomputedDataset("data/", ["latents", "conditions", "reference_latents"])
        Note:
            Latents are always returned in non-patchified format [C, F, H, W].
            Legacy patchified format [seq_len, C] is automatically converted.
        """
        super().__init__()

        self.data_root = self._setup_data_root(data_root)
        self.data_sources = self.normalize_data_sources(data_sources)
        self.source_paths = self._setup_source_paths()
        self.sample_files = self._discover_samples()
        self._validate_setup()

    @staticmethod
    def _setup_data_root(data_root: str) -> Path:
        """Setup and validate the data root directory."""
        data_root = Path(data_root).expanduser().resolve()

        if not data_root.exists():
            raise FileNotFoundError(f"Data root directory does not exist: {data_root}")

        # If the given path is the dataset root, use the precomputed subdirectory
        if (data_root / PRECOMPUTED_DIR_NAME).exists():
            data_root = data_root / PRECOMPUTED_DIR_NAME

        return data_root

    @staticmethod
    def normalize_data_sources(data_sources: dict[str, str] | list[str] | None) -> dict[str, str]:
        """Normalize data_sources input to a consistent dict format."""
        if data_sources is None:
            # Default sources
            return {"latents": "latent_conditions", "conditions": "text_conditions"}
        elif isinstance(data_sources, list):
            # Convert list to dict where keys equal values
            return {source: source for source in data_sources}
        elif isinstance(data_sources, dict):
            return data_sources.copy()
        else:
            raise TypeError(f"data_sources must be dict, list, or None, got {type(data_sources)}")

    def _setup_source_paths(self) -> dict[str, Path]:
        """Map data source names to their actual directory paths."""
        source_paths = {}

        for dir_name in self.data_sources:
            source_path = self.data_root / dir_name
            source_paths[dir_name] = source_path

            # Check that all sources exist.
            if not source_path.exists():
                raise FileNotFoundError(f"Required {dir_name} directory does not exist: {source_path}")

        return source_paths

    def _discover_samples(self) -> dict[str, list[Path]]:
        """Discover all valid sample files across all data sources.
        Uses a fast two-pass approach: first globs all sources in parallel to build
        full-path sets in memory, then checks expected paths via set membership.
        This avoids O(N * num_sources) stat calls on networked filesystems while
        correctly handling path remapping (e.g. latent_X.pt -> condition_X.pt).
        """
        if not self.data_sources:
            raise ValueError("No data sources configured")

        data_key = "latents" if "latents" in self.data_sources else next(iter(self.data_sources.keys()))
        data_path = self.source_paths[data_key]

        # Pass 1: Glob all sources in parallel, build full-path sets
        def _glob_source(dir_name: str) -> tuple[list[Path], set[str]]:
            source_path = self.source_paths[dir_name]
            paths = list(source_path.glob("**/*.pt"))
            path_set = {str(p) for p in paths}
            return paths, path_set

        with ThreadPoolExecutor(max_workers=len(self.data_sources)) as executor:
            glob_results = dict(
                zip(
                    self.data_sources.keys(),
                    executor.map(_glob_source, self.data_sources.keys()),
                    strict=True,
                )
            )

        # Get primary source files (cached from glob, no second scan)
        data_files, _ = glob_results[data_key]
        if not data_files:
            raise ValueError(f"No data files found in {data_path}")
        data_files.sort()

        # Log source sizes
        for dir_name, (paths, _) in glob_results.items():
            logger.debug(f"Source {dir_name}: {len(paths)} files")

        # Build path sets for non-primary sources
        other_path_sets = {
            dir_name: path_set for dir_name, (_, path_set) in glob_results.items() if dir_name != data_key
        }

        # Pass 2: For each primary file, check if expected paths exist in other sources' sets
        sample_files: dict[str, list[Path]] = {output_key: [] for output_key in self.data_sources.values()}
        valid_count = 0

        for data_file in data_files:
            rel_path = data_file.relative_to(data_path)

            # Check all other sources via set lookup (O(1) per source, no stat calls)
            all_exist = True
            for dir_name, path_set in other_path_sets.items():
                expected = self._get_expected_file_path(dir_name, data_file, rel_path)
                if str(expected) not in path_set:
                    logger.debug(f"Skipping {data_file.name}: no matching {dir_name} file at {expected}")
                    all_exist = False
                    break

            if all_exist:
                self._fill_sample_data_files(data_file, rel_path, sample_files)
                valid_count += 1

        skipped = len(data_files) - valid_count
        if skipped > 0:
            logger.info(f"Fast index: {valid_count} valid samples from {len(data_files)} total ({skipped} skipped)")
        else:
            logger.debug(f"Fast index: {valid_count} valid samples from {len(data_files)} total")

        return sample_files

    def _get_expected_file_path(self, dir_name: str, data_file: Path, rel_path: Path) -> Path:
        """Get the expected file path for a given data source."""
        source_path = self.source_paths[dir_name]

        # For conditions, handle legacy naming where latent_X.pt maps to condition_X.pt
        if dir_name == "conditions" and data_file.name.startswith("latent_"):
            return source_path / f"condition_{data_file.stem[7:]}.pt"

        return source_path / rel_path

    def _fill_sample_data_files(self, data_file: Path, rel_path: Path, sample_files: dict[str, list[Path]]) -> None:
        """Add a valid sample to the sample_files tracking."""
        for dir_name, output_key in self.data_sources.items():
            expected_path = self._get_expected_file_path(dir_name, data_file, rel_path)
            sample_files[output_key].append(expected_path.relative_to(self.source_paths[dir_name]))

    def _validate_setup(self) -> None:
        """Validate that the dataset setup is correct."""
        sample_counts = {key: len(files) for key, files in self.sample_files.items()}
        if not sample_counts or all(count == 0 for count in sample_counts.values()):
            raise ValueError(
                f"No valid samples found in {self.data_root} - all configured data sources "
                f"({list(self.data_sources)}) must have matching files (per-source counts: {sample_counts})"
            )

        # Verify all output keys have the same number of samples
        if len(set(sample_counts.values())) > 1:
            raise ValueError(f"Mismatched sample counts across sources: {sample_counts}")

    def __len__(self) -> int:
        # Use the first output key as reference count
        first_key = next(iter(self.sample_files.keys()))
        return len(self.sample_files[first_key])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        result = {}

        for dir_name, output_key in self.data_sources.items():
            source_path = self.source_paths[dir_name]
            file_rel_path = self.sample_files[output_key][index]
            file_path = source_path / file_rel_path

            try:
                data = torch.load(file_path, map_location="cpu", weights_only=True)

                # Normalize video latent format if this is a latent source
                if "latent" in dir_name.lower():
                    data = self.normalize_video_latents(data)

                result[output_key] = data
            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} from {file_path}: {e}") from e

        # Add index for debugging
        result["idx"] = index
        return result

    @staticmethod
    def normalize_video_latents(data: dict) -> dict:
        """
        Normalize video latents to non-patchified format [C, F, H, W].
        Used for keeping backward compatibility with legacy datasets.
        """
        latents = data["latents"]

        # Check if latents are in legacy patchified format [seq_len, C]
        if latents.dim() == 2:
            # Legacy format: [seq_len, C] where seq_len = F * H * W
            num_frames = data["num_frames"]
            height = data["height"]
            width = data["width"]

            # Unpatchify: [seq_len, C] -> [C, F, H, W]
            latents = rearrange(
                latents,
                "(f h w) c -> c f h w",
                f=num_frames,
                h=height,
                w=width,
            )

            # Update the data dict with unpatchified latents
            data = data.copy()
            data["latents"] = latents

        return data


class SampleListDataset(Dataset):
    """Load training rows declared explicitly in a JSONL sample list — no directory scanning.

    Each line is one training sample::

        {"id": "S0/air_bending/air_bending_0__ref_air_bending_2",
         "stratum": "S0",
         "paths": {"latents": "encodes/S0/latents/...", "conditions": "...",
                   "cond_clean_latents": "...", "masks": "...", "reference_latents": "..."}}

    ``paths`` maps data-source directory names (the same names ``PrecomputedDataset``
    uses as directory names under its root) to file paths **relative to the sample
    list's own directory**, so the dataset directory is relocatable as a unit.

    Unlike ``PrecomputedDataset`` there is no glob-and-join across source directories:
    a sample whose file is missing is a **hard error** (at construction when
    ``verify_files``, otherwise at first access) — never a silently skipped row.
    """

    def __init__(
        self,
        sample_list: str | Path,
        data_sources: dict[str, str] | list[str] | None = None,
        verify_files: bool = True,
    ) -> None:
        super().__init__()
        self.sample_list = Path(sample_list).expanduser().resolve()
        self.dataset_root = self.sample_list.parent
        self.data_sources = PrecomputedDataset.normalize_data_sources(data_sources)

        with self.sample_list.open() as fh:
            self.rows = [json.loads(line) for line in fh if line.strip()]
        if not self.rows:
            raise ValueError(f"Sample list is empty: {self.sample_list}")

        for i, row in enumerate(self.rows):
            missing = [name for name in self.data_sources if name not in row.get("paths", {})]
            if missing:
                raise ValueError(
                    f"{self.sample_list} row {i} ({row.get('id', '?')}) lacks paths for "
                    f"configured data sources: {missing}"
                )

        self.strata: list[str] = [row.get("stratum", "") for row in self.rows]

        if verify_files:
            self._verify_files()
        logger.info(
            f"Sample list: {len(self.rows):,} rows from {self.sample_list} "
            f"(sources: {list(self.data_sources)})"
        )

    def _verify_files(self) -> None:
        """Stat every distinct referenced file; fail closed listing what is missing."""
        distinct = {
            self.dataset_root / row["paths"][name] for row in self.rows for name in self.data_sources
        }

        def _check(p: Path) -> Path | None:
            return None if p.is_file() else p

        with ThreadPoolExecutor(max_workers=16) as pool:
            missing = sorted(p for p in pool.map(_check, distinct) if p is not None)
        if missing:
            preview = "\n  ".join(str(p) for p in missing[:5])
            raise FileNotFoundError(
                f"{len(missing)} of {len(distinct)} distinct files referenced by "
                f"{self.sample_list} are missing, e.g.:\n  {preview}"
            )
        logger.info(f"Sample list verified: {len(distinct):,} distinct files all present")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        result = {}

        for dir_name, output_key in self.data_sources.items():
            file_path = self.dataset_root / row["paths"][dir_name]
            try:
                data = torch.load(file_path, map_location="cpu", weights_only=True)

                if "latent" in dir_name.lower():
                    data = PrecomputedDataset.normalize_video_latents(data)

                result[output_key] = data
            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} from {file_path}: {e}") from e

        result["idx"] = index
        return result


class StratifiedEpochSampler(Sampler[int]):
    """Realise per-stratum mix weights by sampling instead of physical duplication.

    Each epoch draws a fixed per-stratum quota (largest-remainder apportionment of
    ``epoch_size`` by ``weights_pct``) from a per-stratum shuffled cycling stream,
    then shuffles the interleave. Properties:

    * **exact weights** — each stratum's realised share deviates from its target by
      less than ``100 / epoch_size`` pp, and weights are plain config floats that can
      change between runs without touching the data;
    * **without replacement within a stratum** — a sample repeats only after every
      other sample of its stratum has been drawn (the stream reshuffles per full pass);
    * **deterministic** — the index sequence is a pure function of (seed, epoch), so
      any epoch can be reconstructed without carried state (``set_epoch`` fast-forwards);
    * **fails closed** — weight/data mismatches and quota deviations raise at
      construction, before any training step, and per-epoch consumed counts are
      logged. This replaces the one safety property a physically duplicated root
      provided: the realised mix being countable before GPU time is spent.
    """

    def __init__(
        self,
        strata: list[str],
        weights_pct: dict[str, float],
        epoch_size: int | None = None,
        seed: int = 42,
        tolerance_pp: float = 0.5,
    ) -> None:
        self.by_stratum: dict[str, list[int]] = {}
        for i, stratum in enumerate(strata):
            self.by_stratum.setdefault(stratum, []).append(i)

        weightless = sorted(set(self.by_stratum) - set(weights_pct))
        if weightless:
            raise ValueError(f"Strata present in the data but missing a weight: {weightless}")
        sampleless = sorted(s for s, w in weights_pct.items() if w > 0 and s not in self.by_stratum)
        if sampleless:
            raise ValueError(f"Strata with weight > 0 but no samples: {sampleless}")
        total = sum(weights_pct.values())
        if abs(total - 100.0) > 1e-6:
            raise ValueError(f"weights_pct sums to {total!r}, not 100")

        self.weights_pct = {s: float(w) for s, w in weights_pct.items()}
        self.seed = seed
        self.epoch_size = int(epoch_size) if epoch_size else len(strata)
        self.quotas = self._apportion()
        self._epoch = 0

        lines = []
        for s in sorted(self.by_stratum):
            share = 100.0 * self.quotas[s] / self.epoch_size
            deviation = abs(share - self.weights_pct[s])
            n = len(self.by_stratum[s])
            lines.append(
                f"  {s}: quota {self.quotas[s]:,}/{self.epoch_size:,} = {share:.4f}% "
                f"(target {self.weights_pct[s]:.4f}%, dev {deviation:.4f} pp; "
                f"{n:,} samples, ~{self.quotas[s] / n:.2f} passes/epoch)"
            )
            if deviation > tolerance_pp:
                raise ValueError(
                    f"Stratum {s}: realised share {share:.4f}% deviates from target "
                    f"{self.weights_pct[s]:.4f}% by {deviation:.4f} pp (> {tolerance_pp} pp). "
                    f"epoch_size {self.epoch_size} is too small to realise these weights."
                )
        if sum(self.quotas.values()) != self.epoch_size:
            raise ValueError(f"Quotas {self.quotas} do not sum to epoch_size {self.epoch_size}")
        logger.info("Stratified sampler quotas:\n" + "\n".join(lines))

    def _apportion(self) -> dict[str, int]:
        """Largest-remainder apportionment of epoch_size by weights_pct."""
        exact = {s: self.weights_pct[s] * self.epoch_size / 100.0 for s in self.by_stratum}
        quotas = {s: int(v) for s, v in exact.items()}
        leftover = self.epoch_size - sum(quotas.values())
        by_remainder = sorted(exact, key=lambda s: (exact[s] - quotas[s], s), reverse=True)
        for s in by_remainder[:leftover]:
            quotas[s] += 1
        return quotas

    def set_epoch(self, epoch: int) -> None:
        """Fast-forward: epoch indices are stateless functions of (seed, epoch)."""
        self._epoch = int(epoch)

    def _pass_perm(self, stratum: str, pass_idx: int) -> list[int]:
        # Seeding with a string is deterministic across processes and runs (unlike hash()).
        rng = random.Random(f"{self.seed}|{stratum}|pass={pass_idx}")
        perm = list(range(len(self.by_stratum[stratum])))
        rng.shuffle(perm)
        return perm

    def __iter__(self):
        epoch = self._epoch
        self._epoch += 1

        out: list[int] = []
        consumed: dict[str, int] = {}
        for s in sorted(self.by_stratum):
            members, quota = self.by_stratum[s], self.quotas[s]
            n = len(members)
            # This epoch consumes global stream positions [epoch*quota, (epoch+1)*quota);
            # position j sits at slot j%n of pass j//n, each pass being its own shuffle.
            perm: list[int] = []
            cached_pass = None
            for j in range(epoch * quota, (epoch + 1) * quota):
                pass_idx, pos = divmod(j, n)
                if pass_idx != cached_pass:
                    perm, cached_pass = self._pass_perm(s, pass_idx), pass_idx
                out.append(members[perm[pos]])
            consumed[s] = quota

        rng = random.Random(f"{self.seed}|interleave|epoch={epoch}")
        rng.shuffle(out)
        logger.info(f"Stratified sampler epoch {epoch}: consuming per stratum {consumed}")
        return iter(out)

    def __len__(self) -> int:
        return self.epoch_size
