"""The one place a steering hook is built from the config and the run artifacts: the fit
(`AtonceEstimator`) and every evaluator (`evaluations.common.load_steered_model`) go through
`build_hook`, so both sides steer the same heads at the same strength."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig

from locus.hooks.difference_of_means import DoMHook
from locus.utils.method_schema import SELECTION_MODES, method_name
from locus.utils.run_state import HeadSelection, RunArtifacts

HOOK_DTYPE = torch.float32


def head_selection(cfg: DictConfig, art: RunArtifacts) -> HeadSelection:
    """`cfg.method.selection` as the hooks read it: only the knobs of the selected mode."""
    sel = cfg.method.selection
    mode = str(sel.mode)
    name = method_name(cfg)
    assert mode in SELECTION_MODES[name], f"method={name}: selection.mode={mode!r} is not one of {SELECTION_MODES[name]}"
    knobs: dict = {}
    if mode in ("topk", "randomk"):
        assert sel.k is not None, f"selection.mode={mode}: selection.k is null"
        knobs["k"] = int(sel.k)
    if mode == "randomk":
        knobs["seed"] = int(sel.seed)
    if mode in ("mu_plus_2sigma", "mu_plus_2sigma_single_layer"):
        knobs["sigma_multiplier"] = float(sel.sigma_multiplier)
    if mode == "mu_plus_2sigma_single_layer":
        assert sel.layer is not None, "selection.mode=mu_plus_2sigma_single_layer needs the hand-picked selection.layer"
        knobs["layer"] = int(sel.layer)
        knobs["min_heads"] = int(sel.min_heads)
    return HeadSelection(mode=mode, scores_path=Path(art.scores_path) if art.scores_path is not None else None, **knobs)


def build_hook(cfg: DictConfig, art: RunArtifacts, module_name: str) -> DoMHook:
    """The difference-of-means hook of `module_name`. `art.strength` is the strength the hook
    applies (1.0 while fitting: the fit stores only the class statistics, the strength acts at
    load time)."""
    return DoMHook(
        module_name=module_name,
        device=cfg.device,
        intervention_position=str(cfg.hook.position),
        dtype=HOOK_DTYPE,
        strength=1.0 if art.strength is None else float(art.strength),
        mode=str(cfg.hook.mode),
        num_heads=int(cfg.model.num_attention_heads),
        selection=head_selection(cfg, art),
        sigma_rescale_path=art.sigma_rescale_path,
    )
