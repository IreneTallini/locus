"""Shared pieces of the evaluators: steered-model loading and Wikipedia perplexity."""

import gc
import logging
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig

from locus.hooks.factory import build_hook
from locus.models import get_model
from locus.models.model_with_hooks import ModelWithHooks
from locus.utils.perplexity import measure_perplexity, pooled_perplexity
from locus.utils.run_state import RunArtifacts

logger = logging.getLogger(__name__)


def load_steered_model(cfg: DictConfig, art: RunArtifacts, *, with_device: bool = True) -> tuple[torch.nn.Module, object, ModelWithHooks]:
    """Load the evaluation model and register the fitted hooks of `art.state_dir` (built by
    `hooks.factory.build_hook`: same selection and strength as the fit). lm-eval places the
    model itself, so its evaluator passes `with_device=False`."""
    assert art.state_dir is not None, "RunArtifacts.state_dir not set: no fitted interventions"
    assert cfg.model.module_names, "model.module_names is empty: no module to steer"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    kwargs = {"device": cfg.device} if with_device else {}
    module, tokenizer = get_model(**cfg.model, **kwargs)
    model_with_hooks = ModelWithHooks(module=module)
    model_with_hooks.load_hooks_from_folder(
        folder=Path(art.state_dir),
        module_names=cfg.model.module_names,
        make_hook=lambda module_name: build_hook(cfg, art, module_name),
    )
    model_with_hooks.register_hooks()
    return model_with_hooks.module, tokenizer, model_with_hooks


def _apply_ppl_split(df: pd.DataFrame, ppl_split: str) -> pd.DataFrame:
    """`full`: every row; `val`: even rows; `test`: odd rows (interleaved halves, so each one
    follows the full distribution)."""
    if ppl_split == "full":
        return df
    if ppl_split == "val":
        return df.iloc[0::2]
    if ppl_split == "test":
        return df.iloc[1::2]
    raise ValueError(f"eval.ppl.split must be full|val|test, got {ppl_split!r}")


def wiki_ppl_passages(cfg: DictConfig) -> pd.DataFrame:
    """The lead-first Wikipedia passages the PPL is scored on: `eval.ppl.csv` (data_dir-relative,
    built by scripts/build_wikipedia_leadfirst.py), the `split` half, the first `sentences`
    rows (3 when `fast`)."""
    ppl_cfg = cfg.eval.ppl
    df = pd.read_csv(Path(cfg.data_dir) / ppl_cfg.csv, index_col=0)
    assert (df.concept == "wikipedia").all(), f"{ppl_cfg.csv} is not the lead-first wiki corpus"
    df = _apply_ppl_split(df, str(ppl_cfg.split))
    return df.iloc[: 3 if cfg.fast else int(ppl_cfg.sentences)]


def compute_wiki_ppl(model, tokenizer, cfg: DictConfig) -> dict[str, float]:
    """Wikipedia perplexity of `model` (hooks registered): `perplexity-wikipedia-pooled` =
    exp(sum NLL / sum tokens) over every scored token (the value the tables report), plus the
    token and passage counts. One forward per predicted token when the hook steers the
    last position only."""
    df = wiki_ppl_passages(cfg)
    logger.info(f"Computing pooled PPL on {len(df)} lead-first wikipedia passages.")
    with torch.no_grad():
        nll_sum, n_tokens = measure_perplexity(
            continuations=df.text.values.tolist(),
            batch_size=int(cfg.eval.ppl.batch_size),
            model=model,
            tokenizer=tokenizer,
            device=cfg.device,
            autoregressive=(cfg.hook.position == "last"),
        )
    return {
        "perplexity-wikipedia-pooled": pooled_perplexity(nll_sum, n_tokens),
        "perplexity-wikipedia-tokens": int(n_tokens.sum()),
        "perplexity-wikipedia-passages": int(len(df)),
    }
