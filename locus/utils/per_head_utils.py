import json
import logging
import os
import re
from pathlib import Path

import huggingface_hub
import torch

logger = logging.getLogger(__name__)

HF_CACHE = Path(os.environ["HF_HUB_CACHE"] if "HF_HUB_CACHE" in os.environ else huggingface_hub.constants.HF_HUB_CACHE)


def mu_plus_2sigma_mask(scores_lh: torch.Tensor, sigma_multiplier: float = 2.0) -> torch.Tensor:
    """(L, H) mask of the entries above mean + sigma_multiplier * std of the flat scores."""
    flat = scores_lh.flatten().float()
    return scores_lh > flat.mean() + float(sigma_multiplier) * flat.std()


def single_layer_mu2sigma_mask(
    scores_lh: torch.Tensor, layer: int, sigma_multiplier: float = 2.0, min_heads: int = 1
) -> tuple[torch.Tensor, int]:
    """SMH head set (Izawa et al. 2026): mean + sigma_multiplier * std WITHIN the given
    layer, with at least `min_heads` heads (top scores of the layer otherwise). The layer is
    picked upstream from the residual-stream cosine heatmap (`smh_layer.py`).

    Returns the (L, H) mask (True only in row `layer`) and the layer."""
    scores_lh = scores_lh.float()
    num_layers, num_heads = scores_lh.shape
    layer = int(layer)
    assert 0 <= layer < num_layers, f"smh layer {layer} out of range [0, {num_layers})"
    row = scores_lh[layer]
    row_mask = row > (row.mean() + float(sigma_multiplier) * row.std())
    if int(row_mask.sum()) < min_heads:
        topk = torch.topk(row, min(int(min_heads), num_heads)).indices
        row_mask = torch.zeros_like(row, dtype=torch.bool)
        row_mask[topk] = True
    mask = torch.zeros_like(scores_lh, dtype=torch.bool)
    mask[layer] = row_mask
    return mask, layer


def load_o_proj_weights(hf_repo: str, n_layers: int) -> dict[int, torch.Tensor]:
    """o_proj.weight of every layer read from the checkpoint shards in the HF cache, without
    instantiating the model: {layer -> (hidden, H*head_dim) fp32}."""
    from safetensors import safe_open

    repo_dir = HF_CACHE / f"models--{hf_repo.replace('/', '--')}"
    snap_dirs = list((repo_dir / "snapshots").glob("*"))
    assert snap_dirs, f"No snapshots in {repo_dir}"
    snap = snap_dirs[0]
    target_keys = {f"model.layers.{l}.self_attn.o_proj.weight": l for l in range(n_layers)}
    weights: dict[int, torch.Tensor] = {}

    def _from_index(index_path: Path, read_shard):
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k in target_keys:
            assert k in weight_map, f"key {k} not in {index_path}"
            shard_to_keys.setdefault(weight_map[k], []).append(k)
        for shard, keys in shard_to_keys.items():
            read_shard(snap / shard, keys)

    def _read_safetensors(path: Path, keys):
        with safe_open(path, framework="pt") as f:
            for k in keys:
                weights[target_keys[k]] = f.get_tensor(k).to(torch.float32)

    def _read_bin(path: Path, keys):
        sd = torch.load(path, weights_only=True, map_location="cpu")
        for k in keys:
            weights[target_keys[k]] = sd[k].to(torch.float32)

    if (snap / "model.safetensors.index.json").exists():
        _from_index(snap / "model.safetensors.index.json", _read_safetensors)
    elif (snap / "pytorch_model.bin.index.json").exists():
        _from_index(snap / "pytorch_model.bin.index.json", _read_bin)
    elif (snap / "model.safetensors").exists():
        _read_safetensors(snap / "model.safetensors", list(target_keys))
    elif (snap / "pytorch_model.bin").exists():
        _read_bin(snap / "pytorch_model.bin", list(target_keys))
    else:
        raise FileNotFoundError(f"No safetensors / bin weights found in {snap}")
    assert len(weights) == n_layers, f"Expected {n_layers} o_proj weights, got {len(weights)}"
    return weights


def apply_subspace_decomposition(
    responses: torch.Tensor,
    preln_responses: torch.Tensor,
    gamma: torch.Tensor,
    dictionary: torch.Tensor,
    k: int,
    eps: float = 1e-6,
    device: str = "cuda",
) -> torch.Tensor:
    """Layerwise SOMP projection (LocUS-s): normalise each residual-stream response by the
    RMS of its final-norm input (`preln_responses`, the per-sample factor the final RMSnorm
    applies) times `gamma`, then reconstruct it with `k` atoms of the unembedding
    `dictionary` (num_atoms, hidden). The reconstruction is returned in the normalised frame;
    the scale gap to the raw activations the hook edits is absorbed by the principled
    strength (`atonce_principled_strength.py`), as in the per-head case."""
    from locus.scripts.generate_evr_matrix import somp

    assert responses.dim() == 2 and preln_responses.dim() == 2, (responses.shape, preln_responses.shape)
    assert responses.shape == preln_responses.shape, (responses.shape, preln_responses.shape)
    assert gamma.dim() == 1 and dictionary.dim() == 2, (gamma.shape, dictionary.shape)
    assert responses.shape[-1] == gamma.shape[0] == dictionary.shape[-1], (responses.shape, gamma.shape, dictionary.shape)
    assert k <= dictionary.shape[0], f"k={k} exceeds the {dictionary.shape[0]} dictionary atoms"

    rms = torch.sqrt(torch.mean(preln_responses.float() ** 2, dim=-1, keepdim=True) + eps)
    normalized = responses.float() / rms * gamma[None, :].float()
    result = somp(
        X=normalized.to(torch.float64),
        orig_X=normalized.to(torch.float64),
        dictionary=dictionary.to(torch.float64),
        descriptors=list(range(dictionary.shape[0])),
        k=k,
        device=device,
    )
    recon = result["recon"].to(responses.dtype)
    assert recon.shape == responses.shape, (recon.shape, responses.shape)
    return recon


def apply_per_head_subspace_decomposition(
    responses: torch.Tensor,
    effective_dict: torch.Tensor,
    num_heads: int,
    head_dim: int,
    k: int,
    device: str = "cuda",
    return_atoms: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[list[int]]]:
    """Per-head SOMP projection (LocUS / LocUS-hs): reconstruct each head's raw activations
    (B, head_dim) with `k` atoms of its head-level dictionary `effective_dict[h]`
    (num_atoms, head_dim), the unembedding mapped back through the final norm and o_proj
    (`generate_rms_statistics.py`). Dictionary rows are L2-normalised before SOMP, as the
    EVR dictionary is, so the atom choice is not biased toward the largest-norm rows.

    `responses` is flat (B, num_heads * head_dim); the reconstruction has the same shape.
    With `return_atoms`, also the per-head list of chosen atom indices."""
    from locus.scripts.generate_evr_matrix import somp

    assert responses.dim() == 2 and effective_dict.dim() == 3, (responses.shape, effective_dict.shape)
    assert responses.shape[1] == num_heads * head_dim, (responses.shape, num_heads, head_dim)
    assert effective_dict.shape[0] == num_heads and effective_dict.shape[2] == head_dim, (effective_dict.shape, num_heads, head_dim)

    reconstructions = []
    chosen_atoms: list[list[int]] = []
    for h in range(num_heads):
        head_responses = responses[:, h * head_dim : (h + 1) * head_dim]
        D_h = torch.nn.functional.normalize(effective_dict[h].to(torch.float64), dim=1)
        result = somp(
            X=head_responses.to(torch.float64),
            orig_X=head_responses.to(torch.float64),
            dictionary=D_h,
            descriptors=list(range(D_h.shape[0])),
            k=min(k, D_h.shape[0]),
            device=device,
        )
        recon = result["recon"].to(responses.dtype)
        assert recon.shape == head_responses.shape, (recon.shape, head_responses.shape)
        reconstructions.append(recon)
        if return_atoms:
            chosen_atoms.append([int(i) for i in result["chosen"].tolist()])
    out = torch.cat(reconstructions, dim=1)
    assert out.shape == responses.shape, (out.shape, responses.shape)
    return (out, chosen_atoms) if return_atoms else out


def extract_layer_idx(module_name: str) -> int:
    """`model.layers.15.self_attn.o_proj` -> 15."""
    match = re.search(r"layers\.(\d+)", module_name)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot extract layer index from {module_name}")


def load_scores(scores_path: Path) -> torch.Tensor:
    """The (L, H, n) score tensor of a scores file; selection reads its last slice."""
    scores = torch.load(scores_path, weights_only=False, map_location="cpu")
    assert isinstance(scores, torch.Tensor) and scores.ndim == 3, (scores_path, type(scores))
    return scores


def select_heads(
    scores_path: Path,
    k: int,
    selection_mode: str,
    seed: int = 42,
    sigma_multiplier: float = 2.0,
    smh_selected_layer: int | None = None,
    smh_min_heads: int = 1,
) -> list[tuple[int, int]]:
    """(layer, head) pairs selected from the last slice of the (L, H, n) scores file.

    all: every pair. mu_plus_2sigma: scores above mean + sigma_multiplier * std over all
    heads (k ignored). mu_plus_2sigma_single_layer: the same rule within `smh_selected_layer`
    (SMH). topk: the k highest scores. randomk: k pairs sampled with a local generator seeded
    by `seed`."""
    scores_final = load_scores(scores_path)[..., -1]
    num_layers, num_heads = scores_final.shape

    if selection_mode == "all":
        return [(l, h) for l in range(num_layers) for h in range(num_heads)]
    if selection_mode == "mu_plus_2sigma":
        layer_idxs, head_idxs = torch.where(mu_plus_2sigma_mask(scores_final, sigma_multiplier))
        return list(zip(layer_idxs.tolist(), head_idxs.tolist()))
    if selection_mode == "mu_plus_2sigma_single_layer":
        assert smh_selected_layer is not None, "mu_plus_2sigma_single_layer needs method.selection.layer"
        mask, _ = single_layer_mu2sigma_mask(
            scores_final, int(smh_selected_layer), sigma_multiplier=sigma_multiplier, min_heads=smh_min_heads
        )
        layer_idxs, head_idxs = torch.where(mask)
        return list(zip(layer_idxs.tolist(), head_idxs.tolist()))

    k = min(k, num_layers * num_heads)
    if selection_mode == "topk":
        _, idx = torch.topk(scores_final.flatten(), k)
        return [(i // num_heads, i % num_heads) for i in idx.tolist()]
    if selection_mode == "randomk":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        all_pairs = [(l, h) for l in range(num_layers) for h in range(num_heads)]
        perm = torch.randperm(len(all_pairs), generator=gen)[:k]
        return [all_pairs[i] for i in perm.tolist()]
    raise ValueError(
        f"Unknown selection_mode {selection_mode!r}: expected all, topk, randomk, "
        "mu_plus_2sigma or mu_plus_2sigma_single_layer"
    )


def iter_preln_responses(responses_path: Path, subsets: list[str], pooling_op: str = "mean") -> list[tuple[str, torch.Tensor]]:
    """The final-norm inputs (`model.norm:0`, captured with `use_inputs=True`) as
    (sample_id, tensor) pairs, subsets in the given order, canonical id order inside each."""
    from locus.datasets.packed_responses import PackedResponses

    packed = PackedResponses.load(responses_path)
    assert packed is not None, f"No packed pre-norm responses under {responses_path}"
    ids, x, _owners = packed.rows(list(subsets), "model.norm:0", pooling_op)
    logger.info(f"Loaded {len(ids)} pre-norm responses from {responses_path}")
    return [(sid, x[i]) for i, sid in enumerate(ids)]


def load_preln_responses(responses_path: Path, subsets: list[str], pooling_op: str = "mean") -> dict[str, torch.Tensor]:
    """`iter_preln_responses` keyed by sample id."""
    preln_map: dict[str, torch.Tensor] = {}
    for sample_id, response in iter_preln_responses(responses_path, subsets, pooling_op):
        assert sample_id not in preln_map, f"duplicate pre-norm sample id {sample_id!r}"
        preln_map[sample_id] = response
    return preln_map


def stack_preln_responses(responses_path: Path, subsets: list[str], pooling_op: str = "mean") -> torch.Tensor:
    """`iter_preln_responses` stacked to (num_samples, hidden)."""
    return torch.stack([t for _, t in iter_preln_responses(responses_path, subsets, pooling_op)])
