"""Stanford IMDb reviews (`stanfordnlp/imdb`, downloaded into `{data_dir}/imdb/`).
"""

from pathlib import Path

import numpy as np
import torch
import transformers
from datasets import load_dataset

from locus.datasets.collators import DictCollatorWithPadding


class ImdbDataset(torch.utils.data.Dataset):
    VALID_SUBSETS = {"positive", "negative"}
    LABEL_TO_SUBSET = {0: "negative", 1: "positive"}

    def __init__(
        self,
        path: Path,
        split: str,
        subsets: set[str],
        tokenizer: transformers.PreTrainedTokenizer,
        seed: int = 42,
        max_samples: int | None = None,
    ) -> None:
        assert tokenizer is not None, "tokenizer must be provided"
        assert isinstance(seed, int), f"seed must be int, got {type(seed)}"
        assert max_samples is None or (isinstance(max_samples, int) and max_samples > 0), max_samples
        assert split in {"train", "test"}, f"Invalid split: {split}"
        self.split = split
        self.target_subsets = set(subsets)
        self.tokenizer = tokenizer
        self.seed = seed
        self.max_samples = max_samples
        invalid = self.target_subsets - self.VALID_SUBSETS
        assert not invalid, f"Invalid subsets: {invalid}. Valid: {self.VALID_SUBSETS}"

        cache_dir = Path(path) / "imdb"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("stanfordnlp/imdb", split=split, cache_dir=str(cache_dir))

        labels = np.array(ds["label"])
        per_subset_indices: dict[str, list[int]] = {"positive": [], "negative": []}
        for idx, lbl in enumerate(labels.tolist()):
            per_subset_indices[self.LABEL_TO_SUBSET[lbl]].append(idx)

        rng = np.random.RandomState(self.seed)
        self.data: list[dict] = []
        self.subsets: list[str] = []
        for subset_name in sorted(self.target_subsets):
            indices = list(per_subset_indices[subset_name])
            assert len(indices) > 0, f"No '{subset_name}' examples in split {split}"
            rng.shuffle(indices)
            if self.max_samples is not None and len(indices) > self.max_samples:
                indices = indices[: self.max_samples]
            for idx in indices:
                self.data.append({"id": int(idx), "text": ds[idx]["text"], "label": int(ds[idx]["label"])})
                self.subsets.append(subset_name)

        counts = {s: self.subsets.count(s) for s in self.target_subsets}
        print(f"ImdbDataset split={self.split}: {len(self.data)} examples ({counts}, seed={self.seed}, max_samples={self.max_samples})")

    def __getitem__(self, item: int) -> dict:
        assert 0 <= item < len(self.data), f"Index {item} out of range [0, {len(self.data)})"
        datum = self.data[item].copy()
        datum.update(self.tokenizer(datum["text"], truncation=True, padding=False))
        datum["subset"] = self.subsets[item]
        return datum

    def __len__(self) -> int:
        return len(self.data)


def get_imdb_dataset(
    path: Path,
    split: str,
    subsets: set[str],
    tokenizer: transformers.PreTrainedTokenizer,
    seed: int = 42,
    max_samples: int | None = None,
) -> tuple[torch.utils.data.Dataset, callable]:
    return ImdbDataset(Path(path), split, subsets=subsets, tokenizer=tokenizer, seed=seed, max_samples=max_samples), DictCollatorWithPadding(tokenizer)
