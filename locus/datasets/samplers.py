import torch


class StratifiedSampler(torch.utils.data.Sampler):
    """Interleave the classes so every batch holds them in equal proportion; each class is
    cut to the size of the smallest one. Seeded, so the order is reproducible."""

    def __init__(self, labels: list[str], seed: int):
        label_map = {l: i for i, l in enumerate(sorted(set(labels)))}
        self.class_vector = torch.tensor([label_map[l] for l in labels])
        self.idx = torch.arange(len(self.class_vector))
        self.idx_per_label = {}
        uniques, counts = torch.unique(self.class_vector, return_counts=True)
        for label in uniques:
            self.idx_per_label[label] = self.idx[self.class_vector == label]
        self.min_count = torch.min(counts)
        self.seed = seed
        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

    def __iter__(self):
        indices = [idx[torch.randperm(len(idx), generator=self.rng)[: self.min_count]] for idx in self.idx_per_label.values()]
        # Python ints, like torch's own samplers: the datasets store the index as the sample id.
        return iter(torch.stack(indices, 1).ravel().tolist())

    def __len__(self):
        return self.min_count * len(self.idx_per_label)
