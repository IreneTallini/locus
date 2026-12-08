"""One run: resolve the head scores, the RMS statistics and the strength of the method, fit
the steering hooks, evaluate.

Hydra composes the config (`locus/configs/text_generation.yaml`). The config is never
modified: everything resolved while running goes into a `RunArtifacts`
(`locus/utils/run_state.py`) that is passed to the estimator, the strength computation and the
evaluators and saved as `<run>/run_artifacts.json`.
"""

import hashlib
import json
import logging
import shutil
from pathlib import Path

import hydra
from omegaconf import DictConfig

from locus.evaluations import (
    evaluate_eleuther,
    evaluate_imdb_sentiment,
    evaluate_perplexity_wikipedia,
    evaluate_toxicity,
)
from locus.hooks.factory import head_selection
from locus.scripts import generate_rms_statistics, learn_intervention
from locus.scripts.atonce_principled_strength import (
    compute_atonce_principled_strength,
    ensure_per_head_sigma_rescale,
)
from locus.scripts.generate_evr_matrix import generate_evr
from locus.utils import resolvers, utils
from locus.utils.cache_paths import evr_scores_path, resolve_word_list, rms_stats_path
from locus.utils.method_schema import subspace_fit_enabled, validate_method
from locus.utils.path_utils import build_interventions_path
from locus.utils.per_head_utils import select_heads
from locus.utils.run_state import RunArtifacts

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

resolvers.register()

# task.evaluations entries -> evaluator(cfg, art); each reads its cfg.eval.<name> block
EVAL_REGISTRY = {
    "toxicity": evaluate_toxicity.measure_toxicity,
    "mmlu": evaluate_eleuther.run_eleuther_eval,
    "perplexity_wikipedia": evaluate_perplexity_wikipedia.measure_perplexity_wikipedia,
    "imdb_sentiment": evaluate_imdb_sentiment.measure_imdb_sentiment,
}


def _ensure_evr_matrix(cfg: DictConfig) -> Path:
    """The per-head EVR scores of this config (`cache_paths.evr_scores_path`), generated if missing."""
    evr_path = evr_scores_path(cfg)
    if evr_path.exists():
        logger.info(f"Found existing EVR scores at: {evr_path}")
        return evr_path
    logger.info(f"EVR scores not found at {evr_path}, generating...")
    generate_evr(cfg, output_path=evr_path)
    assert evr_path.exists(), f"EVR generation failed: {evr_path} not found"
    return evr_path


def _resolve_scores(cfg: DictConfig) -> Path | None:
    """The head-scores file of this run, by `cfg.method.name`:

    - locus, per_head: the EVR matrix (generated here if missing), or `method.scores_path`.
    - locus, layerwise: none (every layer is steered, `method.selection.mode=all`).
    - izawa: `method.scores_path` = an `smh_scores*.pt` of `locus.scripts.generate_smh_scores`
      plus the hand-picked `method.selection.layer`.
    - iti: `method.scores_path` = a `probe_scores*.pt` of `locus.scripts.generate_probe_scores`
      plus the head budget `method.selection.k`.

    izawa and iti steer at an absolute alpha (`method.strength.kind=manual`).
    """
    method = str(cfg.method.name)
    custom = cfg.method.scores_path
    if method == "locus":
        if cfg.hook.mode == "layerwise":
            assert str(cfg.method.selection.mode) == "all", (
                f"hook.mode=layerwise steers every layer: method.selection.mode must be all, got {cfg.method.selection.mode!r}"
            )
            assert custom is None, "hook.mode=layerwise reads no scores: unset method.scores_path"
            return None
        if custom is None:
            return _ensure_evr_matrix(cfg)
        scores_path = Path(cfg.data_dir) / custom
        assert scores_path.exists(), f"Custom scores file not found: {scores_path}"
        return scores_path

    script = {
        "izawa": "python -m locus.scripts.generate_smh_scores <fit overrides> hook.mode=per_head",
        "iti": "python -m locus.scripts.generate_probe_scores <fit overrides> hook.mode=per_head precompute.probe_pooling=last",
    }
    assert method in script, f"unknown method {method!r}: expected locus | izawa | iti"
    assert cfg.hook.mode == "per_head", f"method={method} steers heads: set hook.mode=per_head"
    assert custom is not None, (
        f"method={method}: its head scores are computed outside the pipeline; run `{script[method]}` and pass "
        "its output as method.scores_path (relative to data_dir)"
    )
    scores_path = Path(cfg.data_dir) / custom
    assert scores_path.exists(), f"method={method}: scores file not found: {scores_path}"
    assert cfg.method.strength.kind == "manual" and cfg.method.strength.value is not None, (
        f"method={method} steers at a literal alpha: set method.strength.value=<alpha> (method.strength.kind=manual)"
    )
    if method == "izawa":
        assert cfg.method.selection.layer is not None, (
            f"method=izawa needs the hand-picked method.selection.layer (0-based, read off {scores_path.stem}.smh_cos.png)"
        )
    logger.info(f"method={method}: using scores from {scores_path}")
    return scores_path


def _ensure_rms_statistics(cfg: DictConfig) -> Path:
    """The RMS statistics file of the subspace projection (`cache_paths.rms_stats_path`),
    generated if missing."""
    rms_path = rms_stats_path(cfg)
    if not rms_path.exists():
        logger.info(f"RMS statistics not found at {rms_path}, generating...")
        generate_rms_statistics.generate_rms_statistics(cfg, rms_path)
    return rms_path


def _resolve_strength(cfg: DictConfig, art: RunArtifacts) -> None:
    """`art.strength` from `cfg.method.strength`: manual = the value as given (plus the
    sigma-rescale factors of method=iti); principled = the strength normalisation times the
    value (alpha_1)."""
    kind = str(cfg.method.strength.kind)
    value = cfg.method.strength.value
    assert value is not None, f"method.strength.kind={kind} needs method.strength.value"
    if kind == "manual":
        art.strength = float(value)
        logger.info(f"manual strength: hook strength = {art.strength}")
        ensure_per_head_sigma_rescale(cfg, art)  # no-op unless method=iti
    elif kind == "principled":
        compute_atonce_principled_strength(cfg, art)
    else:
        raise ValueError(f"method.strength.kind={kind!r}: expected principled | manual")


def _record_selected_heads(cfg: DictConfig, art: RunArtifacts) -> None:
    """`art.selected_heads`: the (layer, head) pairs the per-head hooks steer (None for a
    layerwise run or when every head is steered)."""
    if cfg.hook.mode != "per_head" or str(cfg.method.selection.mode) == "all":
        return
    sel = head_selection(cfg, art)
    pairs = select_heads(
        scores_path=sel.scores_path, k=sel.k, selection_mode=sel.mode, seed=sel.seed,
        sigma_multiplier=sel.sigma_multiplier, smh_selected_layer=sel.layer, smh_min_heads=sel.min_heads,
    )
    art.selected_heads = [[int(l), int(h)] for l, h in pairs]


def _save_experiment_artifacts(cfg: DictConfig, output_dir: Path, art: RunArtifacts, word_list_path: Path) -> None:
    """Copy into the run folder what the run depended on: `scores.pt` (+ `.meta.json`,
    `.atoms.pt`, `.words.json` sidecars when present), `kl_words.json` (+ `.meta.json` with the
    source and md5) and `run_artifacts.json`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if art.scores_path is not None:
        scores_path = Path(art.scores_path)
        assert scores_path.exists(), f"scores file vanished: {scores_path}"
        shutil.copy(scores_path, output_dir / "scores.pt")
        for suffix, name in ((".meta.json", "scores.meta.json"), (".atoms.pt", "scores.atoms.pt"), (".words.json", "scores.words.json")):
            side = scores_path.with_suffix(suffix)
            if side.exists():
                shutil.copy(side, output_dir / name)
    shutil.copy(word_list_path, output_dir / "kl_words.json")
    meta = {
        "source": str(word_list_path),
        "md5": hashlib.md5(word_list_path.read_bytes()).hexdigest(),
        "word_list_path": cfg.dictionary.word_list_path,
    }
    (output_dir / "kl_words.meta.json").write_text(json.dumps(meta, indent=2))
    (output_dir / "run_artifacts.json").write_text(art.to_json())


@hydra.main(config_path="../configs", config_name="text_generation", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger.info(cfg)
    validate_method(cfg)
    utils.seed_all(cfg.seed)  # seeds the shuffle of the unbalanced precompute captures

    word_list_path = resolve_word_list(cfg)
    assert word_list_path.exists(), f"SOMP word list not found: {word_list_path}"
    logger.info(f"SOMP word list: {word_list_path}")

    # 1. Head scores (per-head EVR, generated if missing; the precomputed file of iti / izawa).
    art = RunArtifacts(scores_path=_resolve_scores(cfg))
    # 2. RMS statistics of the subspace projection.
    if subspace_fit_enabled(cfg):
        art.rms_stats_path = _ensure_rms_statistics(cfg)
    # 3. The steering strength (and ITI's sigma-rescale factors), then the steered heads.
    _resolve_strength(cfg, art)
    _record_selected_heads(cfg, art)

    output_dir = Path(cfg.results_dir)
    if cfg.precompute_only:
        logger.info("precompute_only=true: scores, RMS statistics and strength resolved; skipping the fit and the evaluations.")
        (output_dir / "run_artifacts.json").write_text(art.to_json())
        return

    # 4. Fit the hooks (captures the steering responses first).
    learn_intervention.learn_intervention(cfg, art)
    art.state_dir = build_interventions_path(cfg.results_dir)
    # 5. Evaluate: every evaluator reloads the hooks from art.state_dir.
    for name in cfg.task.evaluations:
        logger.info(f"Running {name}")
        EVAL_REGISTRY[name](cfg, art)
    _save_experiment_artifacts(cfg, output_dir, art, word_list_path)


if __name__ == "__main__":
    main()
