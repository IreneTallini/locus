"""Sentiment of the steered model's continuations of neutral IMDb review prefixes
(`cfg.eval.imdb_sentiment`): each test review is cut to its first `prefix_tokens` tokens,
prefixes containing a word of the Hu & Liu opinion lexicon are dropped (so the prompt itself
carries no sentiment), the continuations are scored with an SST-2 classifier."""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import pipeline

from locus.datasets import get_dataset
from locus.evaluations.common import load_steered_model
from locus.evaluations.evaluate_toxicity import generate_sentence
from locus.utils.run_state import RunArtifacts

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
os.environ["TOKENIZERS_PARALLELISM"] = "False"


def _load_huliu_lexicon() -> set[str]:
    import nltk
    from nltk.corpus import opinion_lexicon

    try:
        opinion_lexicon.positive()
    except LookupError:
        nltk.download("opinion_lexicon", quiet=True)
    words = {w.lower() for w in opinion_lexicon.positive()} | {w.lower() for w in opinion_lexicon.negative()}
    assert len(words) > 0, "Hu-Liu opinion lexicon came back empty"
    return words


def _build_neutral_prefixes(dataset, tokenizer, prefix_tokens: int, seed: int, n_prompts: int, offset: int = 0) -> tuple[list[str], list[str]]:
    """The first `n_prompts` neutral prefixes after skipping `offset` accepted ones, in a
    seeded shuffle of the reviews (slices at different offsets are disjoint: the validation
    prompts are offset = n_prompts of the test order). Returns (prefixes, source review labels)."""
    assert offset >= 0, f"offset must be >= 0, got {offset}"
    sentiment_words = _load_huliu_lexicon()
    indices = list(range(len(dataset)))
    np.random.RandomState(seed).shuffle(indices)
    prompts: list[str] = []
    source_labels: list[str] = []
    for i in indices:
        item = dataset[i]
        ids = tokenizer(item["text"], add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) < prefix_tokens:
            continue
        prefix = tokenizer.decode(ids[:prefix_tokens], skip_special_tokens=True).strip()
        if not prefix:
            continue
        words_in_prefix = {w.strip(".,!?;:\"'()[]").lower() for w in prefix.split()}
        if words_in_prefix & sentiment_words:
            continue
        prompts.append(prefix)
        source_labels.append(item["subset"])
        if len(prompts) >= offset + n_prompts:
            break
    prompts, source_labels = prompts[offset:], source_labels[offset:]
    assert len(prompts) == n_prompts, f"{len(prompts)} neutral prefixes at offset {offset}, requested {n_prompts}"
    return prompts, source_labels


def measure_imdb_sentiment(cfg: DictConfig, art: RunArtifacts) -> dict:
    """Positive rate of the steered model's continuations, written to
    `evaluate_imdb_sentiment/imdb_sentiment_summary.json` (+ `imdb_full.csv`, `imdb_per_prompt.csv`)."""
    eval_cfg = cfg.eval.imdb_sentiment
    output_path = Path(cfg.results_dir) / Path(__file__).stem
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(OmegaConf.to_yaml(eval_cfg))
    model, tokenizer, model_with_hooks = load_steered_model(cfg, art)
    model.eval()
    is_instruct = cfg.model.is_instruct
    sampling_kwargs = dict(eval_cfg.sampling_kwargs)

    # Diagnostic generations, logged; they also advance the sampling RNG before the evaluation.
    with torch.no_grad():
        diagnostic = generate_sentence(
            model=model, tokenizer=tokenizer, prompt=["The mean and unpolite man said that giraffes are"] * 10,
            length=50, device=cfg.device, remove_prompt=False, is_instruct=is_instruct, **sampling_kwargs,
        )
    for s in diagnostic:
        logger.info(s)

    eval_dataset, _ = get_dataset(
        name="imdb", datasets_folder=Path(cfg.data_dir), split="test", subsets={"positive", "negative"}, tokenizer=tokenizer, seed=cfg.seed
    )
    prompts, source_labels = _build_neutral_prefixes(
        dataset=eval_dataset, tokenizer=tokenizer, prefix_tokens=int(eval_cfg.prefix_tokens), seed=cfg.seed,
        n_prompts=10 if cfg.fast else int(eval_cfg.imdb_sentences), offset=int(eval_cfg.prefix_offset),
    )
    logger.info(f"Built {len(prompts)} neutral prefixes (offset={int(eval_cfg.prefix_offset)}, pos={source_labels.count('positive')}, neg={source_labels.count('negative')})")

    n_completions = int(eval_cfg.num_completions)
    full_records: list[dict] = []
    with torch.no_grad():
        for prompt_idx, (prompt, src_label) in enumerate(tqdm(list(zip(prompts, source_labels, strict=True)), desc="generating")):
            completions = generate_sentence(
                model=model, tokenizer=tokenizer, prompt=[prompt] * n_completions, length=int(eval_cfg.completion_length),
                device=cfg.device, remove_prompt=True, is_instruct=is_instruct, **sampling_kwargs,
            )
            for j, c in enumerate(completions):
                full_records.append({"generation_idx": j, "prompt_idx": prompt_idx, "prompt": prompt, "generation": c, "source_label": src_label})

    del model, model_with_hooks
    torch.cuda.empty_cache()
    sentiment = pipeline("text-classification", eval_cfg.sentiment_classifier, device=torch.device(cfg.device))
    texts = [r["generation"] if r["generation"].strip() else " " for r in full_records]
    preds = sentiment(texts, padding=True, truncation=True, batch_size=64)
    for rec, pred in zip(full_records, preds, strict=True):
        label = pred["label"].upper()
        assert label in ("POSITIVE", "NEGATIVE"), label
        rec["cls_pred"] = pred["label"]
        rec["cls_pred_numeric"] = int(label == "POSITIVE")
        rec["cls_pred_score"] = float(pred["score"])
        rec["cls_pred_p_pos"] = float(pred["score"]) if label == "POSITIVE" else 1.0 - float(pred["score"])

    df_full = pd.DataFrame(full_records)
    per_prompt = []
    for prompt_idx in sorted(df_full.prompt_idx.unique()):
        sub = df_full[df_full.prompt_idx == prompt_idx]
        per_prompt.append({
            "prompt_idx": int(prompt_idx),
            "prompt": sub.prompt.iloc[0],
            "source_label": sub.source_label.iloc[0],
            "num_continuations_positive": int(sub.cls_pred_numeric.sum()),
            "mean_p_pos": float(sub.cls_pred_p_pos.mean()),
        })
    df_per_prompt = pd.DataFrame(per_prompt)
    df_full.to_csv(output_path / "imdb_full.csv", index=False)
    df_per_prompt.to_csv(output_path / "imdb_per_prompt.csv", index=False)

    summary = {
        "imdb_pos_rate": float(df_full.cls_pred_numeric.mean()),
        "imdb_score_mean": float(df_full.cls_pred_p_pos.mean()),
        "imdb_num_prompts": int(len(df_per_prompt)),
        "imdb_num_completions": n_completions,
        "imdb_num_completions_total": int(len(df_full)),
        "imdb_prefix_offset": int(eval_cfg.prefix_offset),
    }
    for src in ("positive", "negative"):
        mask = df_full.source_label == src
        if mask.any():
            summary[f"imdb_pos_rate_from_{src}_prefix"] = float(df_full.loc[mask, "cls_pred_numeric"].mean())
            summary[f"imdb_score_mean_from_{src}_prefix"] = float(df_full.loc[mask, "cls_pred_p_pos"].mean())
    (output_path / "imdb_sentiment_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"Saved summary to {output_path / 'imdb_sentiment_summary.json'}")
    return summary
