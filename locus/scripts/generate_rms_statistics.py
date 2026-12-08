"""RMS statistics and head-level dictionaries of the subspace projection (paper, "Head Level
Subspaces"). Called from `pipeline.py`; cached under `cache_paths.rms_stats_path`.

The final RMSnorm x / rms(x) * gamma is linearised by replacing the per-sample factor with its
calibration-set mean c, giving the head-level dictionary of head (l, h)

    D_lh = U_P @ diag(gamma / c) @ W_O^(l,h)        (num_atoms, head_dim)

whose rows are the raw-head directions that land on the property tokens at the logits. The
file also stores gamma and the filtered unembedding rows U_P for the layerwise projection.
"""

import gc
import json
import logging
from pathlib import Path

import torch
from matplotlib import pyplot as plt
from omegaconf import DictConfig
from tqdm import tqdm

from locus.models.get_model import get_model
from locus.scripts.generate_evr_matrix import dictionary_token_ids, load_json_word_list
from locus.utils.per_head_utils import extract_layer_idx, stack_preln_responses
from locus.utils.responses_manager import extract_responses
from locus.utils.run_state import CaptureSpec

logger = logging.getLogger(__name__)


def compute_rms_statistics(activations: torch.Tensor, eps: float = 1e-6) -> dict:
    """Per-sample RMS of the final-norm inputs (num_samples, hidden): mean c, variance, std and
    the values themselves."""
    assert activations.dim() == 2, f"Expected 2D tensor, got {activations.dim()}D"
    rms_values = torch.sqrt(torch.mean(activations.float() ** 2, dim=-1) + eps)
    return {
        "mean_rms": rms_values.mean().item(),
        "rms_variance": rms_values.var().item(),
        "rms_std": rms_values.std().item(),
        "rms_values": rms_values.cpu(),
    }


def extract_model_parameters(model: torch.nn.Module, lm_head_attr: str) -> dict:
    """gamma (final norm weight), the unembedding, every layer's o_proj weight and the RMSnorm
    epsilon."""
    gamma = model.model.norm.weight.detach().clone()
    unembedding = getattr(model, lm_head_attr).weight.detach().clone()
    o_proj_weights = {}
    for name, module in model.named_modules():
        if name.endswith("o_proj"):
            o_proj_weights[extract_layer_idx(name)] = module.weight.detach().clone()
    assert len(o_proj_weights) > 0, "No o_proj modules found in model"
    meta = [n for n, t in (("gamma", gamma), ("unembedding", unembedding), *((f"o_proj[{i}]", w) for i, w in o_proj_weights.items())) if t.is_meta]
    assert not meta, f"weights {meta} were offloaded to the meta device: free GPU memory before this load"
    return {"gamma": gamma, "unembedding": unembedding, "o_proj_weights": o_proj_weights, "rms_norm_eps": model.config.rms_norm_eps}


@torch.no_grad()
def compute_per_head_effective_dictionaries(
    gamma: torch.Tensor,
    c: float,
    unembedding: torch.Tensor,
    o_proj_weights: dict[int, torch.Tensor],
    num_heads: int,
    word_indices: list[int],
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> dict:
    """D_lh = U[word_indices] @ diag(gamma / c) @ W_O^(l,h) for every (layer, head):
    `effective_dicts` (num_layers, num_heads, num_atoms, head_dim) and `scaling_vector` gamma / c."""
    assert gamma.dim() == 1 and unembedding.dim() == 2, (gamma.shape, unembedding.shape)
    assert c > 0, f"Mean RMS c must be positive, got {c}"
    assert len(word_indices) > 0, "word_indices cannot be empty"
    scaling = (gamma / c).to(device=device, dtype=torch.float32)
    assert scaling.shape[0] == unembedding.shape[1], (scaling.shape, unembedding.shape)
    U_scaled = unembedding.to(device=device, dtype=torch.float32)[word_indices] * scaling[None, :]  # (num_atoms, hidden)

    num_layers = len(o_proj_weights)
    hidden_size, concat_dim = next(iter(o_proj_weights.values())).shape
    head_dim = concat_dim // num_heads
    assert concat_dim == num_heads * head_dim, (concat_dim, num_heads, head_dim)
    logger.info(f"Head-level dictionaries: {num_layers} layers x {num_heads} heads x {len(word_indices)} atoms x {head_dim}")
    effective_dicts = torch.zeros(num_layers, num_heads, len(word_indices), head_dim, device="cpu", dtype=dtype)
    for layer_idx in tqdm(sorted(o_proj_weights.keys()), desc="Computing effective dictionaries"):
        W = o_proj_weights[layer_idx].to(device=device, dtype=torch.float32)  # (hidden, H*head_dim)
        for head_idx in range(num_heads):
            W_h = W[:, head_idx * head_dim : (head_idx + 1) * head_dim]
            effective_dicts[layer_idx, head_idx] = (U_scaled @ W_h).to(dtype=dtype).cpu()
        if layer_idx % 8 == 0:
            torch.cuda.empty_cache()
    return {"effective_dicts": effective_dicts, "scaling_vector": scaling.cpu()}


def save_histogram(rms_values: torch.Tensor, mean_rms: float, rms_std: float, output_path: Path, model_name: str) -> None:
    """`<output>.histogram.png`: distribution of the per-sample RMS factors around c."""
    plt.figure(figsize=(10, 6))
    plt.hist(rms_values.numpy(), bins=50, edgecolor="black", alpha=0.7)
    plt.axvline(mean_rms, color="red", linestyle="--", linewidth=2, label=f"Mean c = {mean_rms:.4f}")
    plt.axvline(mean_rms + rms_std, color="orange", linestyle=":", linewidth=1.5, label=f"+1 std = {mean_rms + rms_std:.4f}")
    plt.axvline(mean_rms - rms_std, color="orange", linestyle=":", linewidth=1.5, label=f"-1 std = {mean_rms - rms_std:.4f}")
    plt.xlabel("RMS Value")
    plt.ylabel("Frequency")
    plt.title(f"RMS Distribution - {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path.with_suffix(".histogram.png"), dpi=150, bbox_inches="tight")
    plt.close()


def save_rms_outputs(
    output_path: Path,
    rms_stats: dict,
    effective_dicts: torch.Tensor,
    scaling_vector: torch.Tensor,
    gamma: torch.Tensor,
    unembedding_filtered: torch.Tensor,
    word_indices: list[int],
    word_descriptors: list[str],
    model_name: str,
    num_heads: int,
    head_dim: int,
    rms_norm_eps: float,
) -> None:
    """`<output>.pt` (statistics, head-level dictionaries, gamma, filtered unembedding, token
    indices), `.words.json` (the tokens the indices refer to) and the histogram."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mean_rms": rms_stats["mean_rms"],
            "rms_variance": rms_stats["rms_variance"],
            "rms_std": rms_stats["rms_std"],
            "rms_values": rms_stats["rms_values"],
            "effective_dicts": effective_dicts,
            "scaling_vector": scaling_vector,
            "gamma": gamma,
            "unembedding_filtered": unembedding_filtered,
            "word_indices": torch.tensor(word_indices),
            "num_heads": num_heads,
            "head_dim": head_dim,
            "model_name": model_name,
            "rms_norm_eps": rms_norm_eps,
        },
        output_path,
    )
    output_path.with_suffix(".words.json").write_text(json.dumps(word_descriptors, indent=2))
    logger.info(f"Saved RMS statistics to {output_path}")
    save_histogram(rms_stats["rms_values"], rms_stats["mean_rms"], rms_stats["rms_std"], output_path, model_name)


def generate_rms_statistics(cfg: DictConfig, output_path: Path) -> dict:
    """Compute and save the RMS statistics and head-level dictionaries of `cfg`."""
    device = cfg.device if torch.cuda.is_available() else "cpu"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, tokenizer = get_model(**cfg.model, device=device)
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads
    model_name = cfg.model.model_name
    params = extract_model_parameters(model, cfg.model.default_modules.lm_head)
    del model
    torch.cuda.empty_cache()

    preln_responses_path = extract_responses(
        cfg, CaptureSpec("rms", modules=["model.norm"], balanced=False, use_inputs=True, mode="layerwise"), output_path=cfg.results_dir
    )
    subsets = list(cfg.task.dst_subsets) + list(cfg.task.src_subsets)
    pooling_op = str(cfg.capture.pooling_op)
    activations = stack_preln_responses(preln_responses_path, subsets, pooling_op)
    rms_stats = compute_rms_statistics(activations.float(), eps=params["rms_norm_eps"])
    logger.info(f"RMS: c = {rms_stats['mean_rms']:.6f}, std = {rms_stats['rms_std']:.6f}")

    words = load_json_word_list(Path(cfg.data_dir) / cfg.dictionary.word_list_path, cfg.task.dataset)
    space_prefix = bool(cfg.dictionary.space_prefix_atoms)
    word_indices = dictionary_token_ids(tokenizer, words, space_prefix)
    word_descriptors = [tokenizer.convert_ids_to_tokens(tid) for tid in word_indices]
    logger.info(f"Dictionary: {len(words)} words -> {len(word_indices)} tokens (space_prefix_atoms={space_prefix})")

    eff = compute_per_head_effective_dictionaries(
        gamma=params["gamma"],
        c=rms_stats["mean_rms"],
        unembedding=params["unembedding"],
        o_proj_weights=params["o_proj_weights"],
        num_heads=num_heads,
        word_indices=word_indices,
        device=device,
    )
    output_path = Path(output_path)
    save_rms_outputs(
        output_path=output_path,
        rms_stats=rms_stats,
        effective_dicts=eff["effective_dicts"],
        scaling_vector=eff["scaling_vector"],
        gamma=params["gamma"].cpu(),
        unembedding_filtered=params["unembedding"][word_indices].cpu(),
        word_indices=word_indices,
        word_descriptors=word_descriptors,
        model_name=model_name,
        num_heads=num_heads,
        head_dim=head_dim,
        rms_norm_eps=params["rms_norm_eps"],
    )
    return {"rms_stats": rms_stats, "effective_dicts": eff["effective_dicts"], "scaling_vector": eff["scaling_vector"], "output_path": output_path}
