from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CaptureSpec:
    """One activation-extraction pass. `None` takes the config value (`model.module_names`,
    `hook.mode`, `capture.balanced`, `capture.max_batches`, `capture.pooling_op`).
    `use_inputs` has no config counterpart: only the pre-norm captures set it."""

    response_type: str
    modules: list[str] | None = None
    mode: str | None = None
    balanced: bool | None = None
    use_inputs: bool = False
    max_batches: int | None = None
    pooling_op: str | None = None


@dataclass(frozen=True)
class HeadSelection:
    """Which heads a steering hook edits (`per_head_utils.select_heads` arguments). Knobs the
    mode does not read stay None. A layerwise hook edits every layer: mode `all`, no scores."""

    mode: str
    scores_path: Path | None
    k: int | None = None
    seed: int | None = None
    sigma_multiplier: float | None = None
    layer: int | None = None
    min_heads: int | None = None


@dataclass
class RunArtifacts:
    """What `pipeline.main` resolved for this run (paths absolute)."""

    scores_path: Path | None
    rms_stats_path: Path | None = None
    sigma_rescale_path: Path | None = None  # (L, H)
    strength: float | None = None
    selected_heads: list[list[int]] | None = None
    state_dir: Path | None = None

    def to_json(self) -> str:
        d = {k: (str(v) if isinstance(v, Path) else v) for k, v in dataclasses.asdict(self).items()}
        return json.dumps(d, indent=2)
