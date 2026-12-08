"""ITI head scores (Li et al. 2023): one logistic-regression probe per (layer, head) on the
last-token per-head activations, classifying property vs non-property fit samples; heads are
ranked by 2-fold validation accuracy. Writes a (num_layers, num_heads, 1) scores tensor that a
`method=iti` run consumes through `method.scores_path`; the head budget K is the ITI run's
`method.selection.k`.

Probe hyperparameters follow the ITI reference code: `LogisticRegression(random_state=seed,
max_iter=1000)`, no feature standardisation, classes balanced by subsampling.

    python -m locus.scripts.generate_probe_scores <fit overrides> hook.mode=per_head \\
        precompute.probe_pooling=last [precompute.overwrite=true]
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from locus.datasets.packed_responses import packed_has_layers
from locus.scripts.atonce_principled_strength import _hf_model_dims
from locus.scripts.generate_evr_matrix import (
    _derive_evr_subsets,
    load_responses_with_loader,
)
from locus.utils import resolvers
from locus.utils.cache_paths import dataset_cache_dir, probe_scores_path
from locus.utils.method_schema import validate_method
from locus.utils.path_utils import build_responses_path
from locus.utils.responses_manager import extract_responses
from locus.utils.run_state import CaptureSpec

logger = logging.getLogger(__name__)

PROBE_MAX_ITER = 1000


def _ensure_somp_responses(cfg: DictConfig, results_dir: str, all_subsets: list[str], pooling_op: str) -> Path:
    """`pooling_op`-pooled per-head responses of every fit sample (reused if present; the check
    is pooling-aware so a mean-pooled file never satisfies a last-pooled request)."""
    responses_path = build_responses_path(results_dir, "somp")
    if packed_has_layers(responses_path, all_subsets, pooling_op):
        logger.info(f"Reusing per-head responses at {responses_path} (pooling={pooling_op})")
        return responses_path
    return extract_responses(cfg, CaptureSpec("somp", balanced=False, pooling_op=pooling_op), output_path=results_dir)


def _load_labeled_responses(
    responses_path: Path, src_subsets: list[str], dst_subsets: list[str], pooling_op: str, max_samples: int
) -> tuple[dict[int, torch.Tensor], np.ndarray, list[int]]:
    """{layer: (B, H*head_dim)} rows (src then dst), labels (1 = src, 0 = dst), sorted layers."""
    src = load_responses_with_loader(responses_path, False, [], src_subsets, pooling_op, max_samples)
    dst = load_responses_with_loader(responses_path, False, [], dst_subsets, pooling_op, max_samples)
    layers = sorted(set(src) & set(dst))
    assert layers, "no overlapping layers between src and dst responses"
    n_src, n_dst = len(src[layers[0]]), len(dst[layers[0]])
    assert n_src > 0 and n_dst > 0, f"empty class (n_src={n_src}, n_dst={n_dst})"
    per_layer: dict[int, torch.Tensor] = {}
    for l in layers:
        s = [t for _, t in src[l]]
        d = [t for _, t in dst[l]]
        assert len(s) == n_src and len(d) == n_dst, (l, len(s), len(d), n_src, n_dst)
        per_layer[l] = torch.stack(s + d).float()
    return per_layer, np.array([1] * n_src + [0] * n_dst, dtype=int), layers


def compute_probe_scores(per_layer: dict[int, torch.Tensor], labels: np.ndarray, layers: list[int], num_heads: int, head_dim: int, seed: int) -> torch.Tensor:
    """(num_layers, num_heads) mean 2-fold validation accuracy of the per-head probes, on
    classes balanced by subsampling the majority one."""
    rng = np.random.RandomState(seed)
    idx_pos, idx_neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    n = min(len(idx_pos), len(idx_neg))
    sel = np.concatenate([rng.choice(idx_pos, n, replace=False), rng.choice(idx_neg, n, replace=False)])
    sel.sort()
    y = labels[sel]
    scores = torch.zeros(max(layers) + 1, num_heads)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for l in layers:
        feats = per_layer[l][sel]
        assert feats.shape[1] == num_heads * head_dim, (l, feats.shape, num_heads, head_dim)
        Z = feats.reshape(len(sel), num_heads, head_dim).numpy()
        for h in range(num_heads):
            Xh = Z[:, h, :]
            accs = []
            for tr, va in skf.split(Xh, y):
                clf = LogisticRegression(random_state=seed, max_iter=PROBE_MAX_ITER)
                clf.fit(Xh[tr], y[tr])
                accs.append(accuracy_score(y[va], clf.predict(Xh[va])))
            scores[l, h] = float(np.mean(accs))
    return scores


def generate_probe_scores(cfg: DictConfig) -> Path:
    """Train the per-head probes and write the (L, H, 1) scores plus a `.meta.json`."""
    assert cfg.hook.mode == "per_head", "probe scores are per-head; run with hook.mode=per_head"
    pooling = str(cfg.precompute.probe_pooling)
    out_path = probe_scores_path(cfg, pooling)
    assert bool(cfg.precompute.overwrite) or not out_path.exists(), (
        f"probe scores already exist at {out_path}; pass precompute.overwrite=true to regenerate"
    )

    num_layers, num_heads, hidden_size = _hf_model_dims(cfg.model.model_path)
    assert hidden_size % num_heads == 0, (hidden_size, num_heads)
    head_dim = hidden_size // num_heads
    dataset_name = cfg.task.dataset
    property_subset, non_property_subset = _derive_evr_subsets(dataset_name)
    src_subsets, dst_subsets = [non_property_subset], [property_subset]

    responses_path = _ensure_somp_responses(cfg, cfg.results_dir, src_subsets + dst_subsets, pooling)
    max_samples = int(cfg.dictionary.dataset_samples)
    per_layer, labels, layers = _load_labeled_responses(responses_path, src_subsets, dst_subsets, pooling, max_samples)
    logger.info(f"Probes: {labels.size} prompts ({int((labels == 1).sum())} src / {int((labels == 0).sum())} dst), L={num_layers} H={num_heads}")

    scores = compute_probe_scores(per_layer, labels, layers, num_heads, head_dim, int(cfg.seed)).unsqueeze(-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores, out_path)
    logger.info(f"Saved probe scores {tuple(scores.shape)} (pooling={pooling}) to {out_path}")
    meta = {
        "model": Path(cfg.model.model_name).name,
        "task": dataset_name,
        "dataset_dir": str(Path("scores") / Path(cfg.model.model_name).name / dataset_cache_dir(cfg)),
        "combined": bool(cfg.dictionary.combined),
        "dataset_samples": max_samples,
        "pooling": pooling,
        "seq_len": cfg.model.seq_len,
        "seed": int(cfg.seed),
        "n_prompts": int(labels.size),
        "scores_path": str(out_path),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return out_path


resolvers.register()


@hydra.main(config_path="../configs", config_name="text_generation", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    validate_method(cfg)
    # No seed_all here: the capture order follows torch's default generator (fixed seed),
    # as in the runs of the paper; `seed` enters the probes through the k-fold split.
    generate_probe_scores(cfg)


if __name__ == "__main__":
    main()
