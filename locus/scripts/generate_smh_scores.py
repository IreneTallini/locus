"""SMH head scores (Izawa et al. 2026, "Steering at the Source: Style Modulation Heads", eq. 4):

    s_{l,i} = < f(o_{l,i} W^O_{l,i}), f(MHA(h_l)) >

with f the difference of means (property minus non-property, pooled over the fit sample's
tokens), o_{l,i} W^O_{l,i} head i's projected contribution and f(MHA(h_l)) the aggregate
attention-output direction (the sum of the per-head contributions, by linearity).

Standalone precompute: writes `cache_paths.smh_scores_path(cfg)` as a (num_layers, num_heads,
1) tensor, a `.meta.json` and the layer-wise cosine heatmap `.smh_cos.{json,pt,png}`
(`smh_layer.py`) the steered layer is read from by hand. A `method=izawa` run then passes the
file as `method.scores_path`.

    python -m locus.scripts.generate_smh_scores <fit overrides> hook.mode=per_head [precompute.overwrite=true]
"""

import json
import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from locus.models.get_model import get_model
from locus.scripts.generate_evr_matrix import (
    _derive_evr_subsets,
    load_responses_with_loader,
)
from locus.scripts.smh_layer import SIDECAR_SUFFIX, compute_smh_transition_layer
from locus.utils import resolvers, utils
from locus.utils.cache_paths import dataset_cache_dir, smh_scores_path
from locus.utils.method_schema import validate_method
from locus.utils.path_utils import build_responses_path
from locus.utils.responses_manager import extract_responses, layer_responses_exist
from locus.utils.run_state import CaptureSpec

logger = logging.getLogger(__name__)


def smh_scores_from_means(mu_src_raw: torch.Tensor, mu_dst_raw: torch.Tensor, o_proj_weight: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-head scores of one layer from the per-class means of the raw concatenated head
    outputs (H*head_dim,): `(s (H,), d (H, hidden) per-head contributions, D (hidden,) their
    sum)`. Projecting the mean difference equals the difference of projected means."""
    W = o_proj_weight.float()
    W_slices = W.split(head_dim, dim=1)
    assert len(W_slices) == num_heads, f"Expected {num_heads} weight slices, got {len(W_slices)}"
    d = []
    for h in range(num_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        d.append(mu_dst_raw[sl].float() @ W_slices[h].T - mu_src_raw[sl].float() @ W_slices[h].T)
    d = torch.stack(d)
    D = d.sum(dim=0)
    return d @ D, d, D


def compute_per_head_smh_scores(
    responses_path: Path,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    o_proj_weights: dict[int, torch.Tensor],
    src_subsets: list[str],
    dst_subsets: list[str],
    pooling_op: str = "mean",
    max_samples: int = -1,
) -> torch.Tensor:
    """(num_layers, num_heads) SMH scores from the packed per-head responses."""
    dst_layers = load_responses_with_loader(responses_path, False, [], dst_subsets, pooling_op, max_samples)
    src_layers = load_responses_with_loader(responses_path, False, [], src_subsets, pooling_op, max_samples)
    scores = torch.zeros(num_layers, num_heads)
    for layer_idx in tqdm(range(num_layers), desc="Computing per-head SMH scores"):
        assert layer_idx in dst_layers and layer_idx in src_layers, f"no responses for layer {layer_idx} in {responses_path}"
        mu_dst = torch.stack([t for _, t in dst_layers[layer_idx]]).float().mean(dim=0)
        mu_src = torch.stack([t for _, t in src_layers[layer_idx]]).float().mean(dim=0)
        scores[layer_idx], _, _ = smh_scores_from_means(mu_src, mu_dst, o_proj_weights[layer_idx], num_heads, head_dim)
    return scores


def generate_smh_scores(cfg: DictConfig) -> Path:
    """Compute the SMH scores, write them with their `.meta.json` and the layer heatmap."""
    assert cfg.hook.mode == "per_head", "SMH scores are per-head; run with hook.mode=per_head"
    assert cfg.method.scores_path is None, "method.scores_path is the output of this script; do not set it"
    out_path = smh_scores_path(cfg)
    overwrite = bool(cfg.precompute.overwrite)
    assert overwrite or not out_path.exists(), f"SMH scores already exist: {out_path} (pass precompute.overwrite=true)"

    device = cfg.device if torch.cuda.is_available() else "cpu"
    model, _ = get_model(**cfg.model, device=device)
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads
    o_proj_weights = {l: model.model.layers[l].self_attn.o_proj.weight.detach().clone().cpu().float() for l in range(num_layers)}
    del model
    torch.cuda.empty_cache()

    dataset_name = cfg.task.dataset
    property_subset, non_property_subset = _derive_evr_subsets(dataset_name)
    src_subsets, dst_subsets = [non_property_subset], [property_subset]
    results_dir = cfg.results_dir
    responses_path = build_responses_path(results_dir, "somp")
    pooling_op = str(cfg.capture.pooling_op)
    max_samples = int(cfg.dictionary.dataset_samples)
    if not layer_responses_exist(responses_path, src_subsets + dst_subsets, pooling_op):
        extract_responses(cfg, CaptureSpec("somp", balanced=False), output_path=results_dir)

    scores = compute_per_head_smh_scores(
        responses_path, num_layers, num_heads, head_dim, o_proj_weights, src_subsets, dst_subsets, pooling_op, max_samples
    ).unsqueeze(-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores, out_path)
    logger.info(f"Saved SMH scores {tuple(scores.shape)} to {out_path}")
    meta = {
        "model": Path(cfg.model.model_name).name,
        "task": dataset_name,
        "dataset_dir": str(Path("scores") / Path(cfg.model.model_name).name / dataset_cache_dir(cfg)),
        "combined": bool(cfg.dictionary.combined),
        "dataset_samples": max_samples,
        "pooling": pooling_op,
        "seq_len": cfg.model.seq_len,
        "seed": int(cfg.seed),
        "src_subsets": src_subsets,
        "dst_subsets": dst_subsets,
        "scores_path": str(out_path),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    flat = scores[:, :, -1].flatten()
    logger.info("Top (layer, head) pairs by SMH score:")
    for rank, idx in enumerate(torch.argsort(flat, descending=True).tolist()[:10]):
        logger.info(f"  {rank + 1}. Layer {idx // num_heads}, Head {idx % num_heads}: score = {flat[idx]:.4f}")

    sidecar = out_path.with_suffix(SIDECAR_SUFFIX)
    if overwrite or not sidecar.exists():
        layer = compute_smh_transition_layer(cfg, sidecar)
        logger.info(f"SMH heatmap written to {sidecar} (suggested 0-based layer {layer})")
    return out_path


resolvers.register()


@hydra.main(config_path="../configs", config_name="text_generation", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    validate_method(cfg)
    utils.seed_all(cfg.seed)
    generate_smh_scores(cfg)


if __name__ == "__main__":
    main()
