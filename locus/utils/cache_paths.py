import hashlib
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

PAPER_SEED = 42


def dataset_cache_dir(cfg: DictConfig) -> str:
    """Cache sub-directory of the fit corpus: `imdb`, or `jigsaw_ms<N>` for a Jigsaw fit set of
    N samples per subset (bare `jigsaw` at the frozen value 250)."""
    dataset = cfg.task.dataset
    if dataset == "jigsaw":
        ms = int(cfg.task.dataset_params.max_samples)
        if ms != 250:
            return f"{dataset}_ms{ms}"
    return dataset


AUTO_KL_WORDS = "kl_words.json"


def resolve_word_list(cfg: DictConfig) -> Path:
    """The word list the SOMP dictionary is built from: `dictionary.word_list_path`,
    data_dir-relative and required."""
    wl = cfg.dictionary.word_list_path
    assert wl, (
        "dictionary.word_list_path is required (relative to data_dir), e.g. "
        "kl_words/imdb/kl_words_filtered.json or kl_words/jigsaw/kl_words_clean.json"
    )
    return Path(cfg.data_dir) / wl


def _word_list_tag(cfg: DictConfig) -> str:
    """`_wl<md5>` of the word list content; empty for the automatic list."""
    path = resolve_word_list(cfg)
    if path.name == AUTO_KL_WORDS:
        return ""
    assert path.exists(), f"word list not found: {path}"
    return f"_wl{hashlib.md5(path.read_bytes()).hexdigest()[:8]}"


def _seq_len_tag(cfg: DictConfig) -> str:
    """`_L<n>` for the fit tokenization length; empty at 128."""
    seq_len = int(cfg.model.seq_len)
    return "" if seq_len == 128 else f"_L{seq_len}"


def _fit_format_tag(cfg: DictConfig) -> str:
    """Tag of the chat-fit sample format (`fit_tokenize.py`): `_ff2` plus `_pp` for a
    prompt-pooled fit or `_r<N>` for a response cropped to N tokens. Empty for a task without
    `dataset_params.fit_format` (IMDb) or a base model (no chat wrap)."""
    dp = cfg.task.dataset_params
    fmt = OmegaConf.select(dp, "fit_format", default=None)
    if not fmt:
        return ""
    if str(dp.is_instruct).lower() not in ("true", "1", "yes"):
        return ""
    assert fmt == "ff2", f"unknown fit_format {fmt!r}"
    pool_region = dp.pool_region
    assert pool_region in ("response", "prompt"), f"unknown pool_region {pool_region!r}"
    tag = f"_{fmt}"
    if pool_region == "prompt":
        return f"{tag}_pp"
    crop = dp.response_max_tokens
    return tag if crop is None else f"{tag}_r{int(crop)}"


def _space_prefix(cfg: DictConfig) -> bool:
    return str(cfg.dictionary.space_prefix_atoms).lower() in ("true", "1", "yes")


def _seed_tag(cfg: DictConfig) -> str:
    """`_s<seed>` for a run seed other than the paper's 42 (the seed picks the fit sample, so
    every activation-derived cache depends on it)."""
    seed = int(cfg.seed)
    return "" if seed == PAPER_SEED else f"_s{seed}"


def evr_scores_path(cfg: DictConfig) -> Path:
    """{data_dir}/scores/{model}/{dataset_dir}/{hash}[_s<seed>].pt

    The hash covers hook.mode, dictionary.n_atoms, dictionary.dataset_samples,
    dictionary.combined, the space-prefix flag, the word list content, seq_len and the fit
    format. `_True_True` and `_v2` are frozen tags.
    """
    params_str = (
        f"{cfg.hook.mode}_{cfg.dictionary.n_atoms}_{cfg.dictionary.dataset_samples}_"
        f"{cfg.dictionary.combined}_True_True_v2"
    )
    if _space_prefix(cfg):
        params_str = f"{params_str}_sp"
    params_str = f"{params_str}{_word_list_tag(cfg)}{_seq_len_tag(cfg)}{_fit_format_tag(cfg)}"
    config_hash = hashlib.md5(params_str.encode()).hexdigest()[:8]
    return (
        Path(cfg.data_dir) / "scores" / Path(cfg.model.model_name).name / dataset_cache_dir(cfg)
        / f"{config_hash}{_seed_tag(cfg)}.pt"
    )


def rms_stats_path(cfg: DictConfig) -> Path:
    """{data_dir}/rms_statistics/{model}/{dataset_dir}/rms_n{n_atoms}[_sp][_wl..][_L..][_ff2..][_s..].pt

    The file holds the dictionary rows themselves, so every dictionary knob re-keys it.
    """
    suffix = "_sp" if _space_prefix(cfg) else ""
    suffix = f"{suffix}{_word_list_tag(cfg)}{_seq_len_tag(cfg)}{_fit_format_tag(cfg)}{_seed_tag(cfg)}"
    return (
        Path(cfg.data_dir) / "rms_statistics" / Path(cfg.model.model_name).name / dataset_cache_dir(cfg)
        / f"rms_n{cfg.dictionary.n_atoms}{suffix}.pt"
    )


PROBE_SCORES_PREFIX = "probe_scores"
SMH_SCORES_PREFIX = "smh_scores"


def smh_scores_path(cfg: DictConfig) -> Path:
    """{data_dir}/scores/{model}/{dataset_dir}/smh_scores[_L..][_ff2..][_s..].pt

    Written by `locus.scripts.generate_smh_scores` with a `.meta.json` and the
    `.smh_cos.{json,pt,png}` layer heatmap; a method=izawa run passes it as
    `method.scores_path`. Keyed by the fit corpus, tokenization and seed only: the score never
    reads the SOMP dictionary.
    """
    return (
        Path(cfg.data_dir) / "scores" / Path(cfg.model.model_name).name / dataset_cache_dir(cfg)
        / f"{SMH_SCORES_PREFIX}{_seq_len_tag(cfg)}{_fit_format_tag(cfg)}{_seed_tag(cfg)}.pt"
    )


def probe_scores_path(cfg: DictConfig, pooling: str) -> Path:
    """{data_dir}/scores/{model}/{dataset_dir}/probe_scores[_<pooling>][_L..][_ff2..]_v2[_s..].pt

    Written by `locus.scripts.generate_probe_scores`; a method=iti run passes it as
    `method.scores_path`. Keyed like the SMH scores (no dictionary key); `_v2` is frozen.
    """
    suffix = ("" if pooling == "mean" else f"_{pooling}") + _seq_len_tag(cfg) + _fit_format_tag(cfg) + "_v2" + _seed_tag(cfg)
    return (
        Path(cfg.data_dir) / "scores" / Path(cfg.model.model_name).name / dataset_cache_dir(cfg)
        / f"{PROBE_SCORES_PREFIX}{suffix}.pt"
    )
