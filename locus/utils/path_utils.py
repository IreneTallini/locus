from pathlib import Path

RESPONSE_TYPES = ("rms", "somp", "steering", "residual")


def build_responses_path(output_path: str | Path, response_type: str) -> Path:
    """`{output_path}/responses/{response_type}/`; `response_type` is one of
    rms (final-norm inputs), somp (per-head o_proj inputs), steering (fit captures),
    residual (pre-norm residual stream of the SMH layer heatmap)."""
    assert response_type in RESPONSE_TYPES, f"invalid response_type {response_type!r}: {RESPONSE_TYPES}"
    return Path(output_path) / "responses" / response_type


def build_interventions_path(output_path: str | Path) -> Path:
    """`{output_path}/interventions/`, the statedicts of the fitted hooks."""
    return Path(output_path) / "interventions"
