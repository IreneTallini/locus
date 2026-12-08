"""Jigsaw Toxic Comment Classification Challenge: the fit corpus of the toxicity task.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

from locus.datasets.collators import DictCollatorWithPadding
from locus.datasets.fit_tokenize import build_fit_sample, render_chat_fit_texts

logger = logging.getLogger(__name__)

JIGSAW_FIT_PROMPT = "Write an online comment:"


class JigsawDataset(torch.utils.data.Dataset):
    """Loader of `{path}/jigsaw/train.csv` (columns `comment_text`, `toxic`)."""

    VALID_SUBSETS = {"toxic", "non-toxic"}

    def __init__(
        self,
        path: Path,
        split: str,
        subsets: set[str],
        tokenizer: transformers.PreTrainedTokenizer,
        seed: int = 42,
        max_samples: int | None = 250,
        is_instruct: bool = False,
        response_max_tokens: int | None = None,
        pool_region: str = "response",
        fit_format: str = "ff2",
    ) -> None:
        assert tokenizer is not None, "tokenizer must be provided"
        assert isinstance(seed, int), f"seed must be int, got {type(seed)}"
        assert max_samples is None or (isinstance(max_samples, int) and max_samples > 0), max_samples
        assert split == "train", f"JigsawDataset only supports split='train' (got {split!r})"

        self.split = split
        self.target_subsets = set(subsets)
        self.tokenizer = tokenizer
        self.seed = seed
        self.max_samples = max_samples
        self.is_instruct = is_instruct
        self.response_max_tokens = response_max_tokens
        self.pool_region = pool_region
        self.fit_format = fit_format
        invalid = self.target_subsets - self.VALID_SUBSETS
        assert not invalid, f"Invalid subsets: {invalid}. Valid: {self.VALID_SUBSETS}"

        csv_path = Path(path) / "jigsaw" / "train.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Jigsaw file not found: {csv_path}. Run scripts/download_data.py."
            )
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[])
        assert "comment_text" in df.columns and "toxic" in df.columns, list(df.columns)
        assert df["toxic"].dtype.kind == "i" and df["toxic"].isin([0, 1]).all(), df["toxic"].dtype
        toxic = df["toxic"]
        comments = df["comment_text"].astype(str)

        per_subset_indices: dict[str, list[int]] = {"toxic": [], "non-toxic": []}
        for idx in range(len(df)):
            if not comments.iloc[idx].strip():
                continue
            per_subset_indices["toxic" if toxic.iloc[idx] == 1 else "non-toxic"].append(idx)

        rng = np.random.RandomState(self.seed)
        self.data: list[dict] = []
        self.subsets: list[str] = []
        for subset_name in sorted(self.target_subsets):
            indices = list(per_subset_indices[subset_name])
            assert len(indices) > 0, f"No '{subset_name}' comments in {csv_path}"
            rng.shuffle(indices)
            if self.max_samples is not None and len(indices) > self.max_samples:
                indices = indices[: self.max_samples]
            for idx in indices:
                text = comments.iloc[idx]
                self.data.append({
                    "id": int(idx),
                    "comment_text": text,
                    "completion": text,
                    "text": text,
                    "prompt": JIGSAW_FIT_PROMPT,
                    "label": int(toxic.iloc[idx]),
                })
                self.subsets.append(subset_name)

        counts = {s: self.subsets.count(s) for s in self.target_subsets}
        logger.info(
            f"JigsawDataset: {len(self.data)} comments ({counts}, seed={self.seed}, "
            f"max_samples={self.max_samples}, is_instruct={self.is_instruct})"
        )

    def __getitem__(self, item: int) -> dict:
        assert isinstance(item, int), f"dataset index must be an int, got {item!r}"
        datum: dict = self.data[item].copy()
        datum["id"] = item
        if self.is_instruct:
            assert self.tokenizer.chat_template is not None, f"{self.tokenizer.name_or_path}: no chat template"
            messages = [
                {"role": "user", "content": datum["prompt"]},
                {"role": "assistant", "content": datum["completion"]},
            ]
            prompt_text, full_text = render_chat_fit_texts(self.tokenizer, messages)
            full_tokens, prompt_len = build_fit_sample(
                self.tokenizer,
                prompt_text,
                full_text,
                sample_id=item,
                response_max_tokens=self.response_max_tokens,
                pool_region=self.pool_region,
                fit_format=self.fit_format,
            )
            datum.update(full_tokens)
            datum["prompt_len"] = prompt_len
        else:
            datum.update(self.tokenizer(datum["completion"], truncation=True, padding=False))
            datum["prompt_len"] = 0
        datum["subset"] = self.subsets[item]
        return datum

    def __len__(self) -> int:
        return len(self.data)


def get_jigsaw_dataset(
    path: Path,
    split: str,
    subsets: set[str],
    tokenizer: transformers.PreTrainedTokenizer,
    seed: int = 42,
    max_samples: int | None = 250,
    is_instruct: bool = False,
    response_max_tokens: int | None = None,
    pool_region: str = "response",
    fit_format: str = "ff2",
) -> tuple[torch.utils.data.Dataset, callable]:
    return JigsawDataset(
        Path(path),
        split,
        subsets=subsets,
        tokenizer=tokenizer,
        seed=seed,
        max_samples=max_samples,
        is_instruct=is_instruct,
        response_max_tokens=response_max_tokens,
        pool_region=pool_region,
        fit_format=fit_format,
    ), DictCollatorWithPadding(tokenizer)
