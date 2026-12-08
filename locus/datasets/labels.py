"""Source / target labelling of the loaded responses for the steering fit."""

from collections import defaultdict

import numpy as np


def label_src_dst_subsets(
    data: dict[str, np.ndarray],
    src_subset: list[str],
    dst_subset: list[str],
    key: str = "subset",
    balanced: bool = False,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Restrict `data` (dict of equal-length arrays) to the rows of the source and target
    subsets, shuffled, with a `label` column: 1 for source rows, 0 for target rows.

    With `balanced`, every subset contributes the same number of rows (the smallest subset's
    size, divided between the two sides when a subset appears in both). Subsets are visited in
    sorted name order so the seeded permutations are reproducible.
    """
    data_subset = np.asarray(data[key])
    all_subsets = sorted(set(src_subset) | set(dst_subset))
    all_indices = np.arange(len(data_subset))
    rng = np.random.RandomState(seed)
    subset_indices = {}
    subset_counts = defaultdict(lambda: 0)
    subset_offsets = defaultdict(lambda: 0)
    min_subset = np.inf
    for subset in all_subsets:
        subset_indices[subset] = rng.permutation(all_indices[data_subset == subset])
        subset_counts[subset] += subset in src_subset
        subset_counts[subset] += subset in dst_subset
        min_subset = min(len(subset_indices[subset]) // subset_counts[subset], min_subset)

    ret = defaultdict(list)
    for subset in all_subsets:
        if subset in src_subset:
            end = min_subset // len(src_subset) if balanced else len(subset_indices[subset]) // subset_counts[subset]
            for k, v in data.items():
                ret[k].append(v[subset_indices[subset][:end]])
            ret["label"].append(np.ones((end,)))
            subset_offsets[subset] += end
        if subset in dst_subset:
            start = subset_offsets[subset]
            if balanced:
                end = start + min_subset // len(dst_subset)
                for k, v in data.items():
                    ret[k].append(v[subset_indices[subset][start:end]])
                ret["label"].append(np.zeros((end - start,)))
            else:
                for k, v in data.items():
                    ret[k].append(v[subset_indices[subset][start:]])
                ret["label"].append(np.zeros((len(ret[k][-1]),)))
    indices = rng.permutation(sum(map(len, ret["label"])))
    return {k: np.concatenate(v)[indices] for k, v in ret.items()}
