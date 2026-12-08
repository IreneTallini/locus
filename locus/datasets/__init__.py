import typing as t
from pathlib import Path

import torch
import transformers

from .imdb_dataset import get_imdb_dataset
from .jigsaw_dataset import get_jigsaw_dataset
from .samplers import StratifiedSampler

DATASET_LOADERS_REGISTRY = {
    "imdb": get_imdb_dataset,
    "jigsaw": get_jigsaw_dataset,
}


def get_dataset(
    name: str,
    datasets_folder: Path,
    split: str,
    subsets: set[str],
    tokenizer: transformers.PreTrainedTokenizer | None = None,
    **kwargs,
) -> tuple[torch.utils.data.Dataset, t.Callable]:
    """`(dataset, collate_fn)` of a registered dataset; `kwargs` are the loader's
    `dataset_params`."""
    assert name in DATASET_LOADERS_REGISTRY, f"{name} not in {list(DATASET_LOADERS_REGISTRY)}"
    return DATASET_LOADERS_REGISTRY[name](datasets_folder, split=split, subsets=subsets, tokenizer=tokenizer, **kwargs)


def get_dataloader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    num_workers: int,
    collate_fn: t.Callable,
    drop_last: bool,
    shuffle: bool,
    balanced: bool = False,
    seed: int = 0,
) -> torch.utils.data.DataLoader:
    """`balanced`: a seeded `StratifiedSampler`. Otherwise a plain shuffle drawn from torch's
    global RNG, which the entry points seed (`utils.seed_all`) before every capture."""
    if balanced:
        sampler = StratifiedSampler(dataset.subsets, seed=seed)
        shuffle = False
    else:
        sampler = None
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=drop_last,
        shuffle=shuffle,
        sampler=sampler,
    )
