"""Per-head EVR scores: for every (layer, head), the explained-variance ratio of the SOMP
reconstruction of the head's residual-stream contribution with a shared set of property atoms
(paper, "Selecting Heads"). Called from `pipeline.py`; the result is cached under
`cache_paths.evr_scores_path`.

The EVR explains the property subset against the non-property one (`_derive_evr_subsets`),
independently of the steering direction `task.src_subsets` -> `task.dst_subsets`.
"""

import gc
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from omegaconf import DictConfig
from tqdm import tqdm

from locus.datasets.packed_responses import PackedResponses
from locus.models.get_model import get_model
from locus.utils.path_utils import build_responses_path
from locus.utils.per_head_utils import load_preln_responses
from locus.utils.responses_manager import extract_responses, layer_responses_exist
from locus.utils.run_state import CaptureSpec

logger = logging.getLogger(__name__)


def _derive_evr_subsets(dataset_name: str) -> tuple[str, str]:
    """(property subset, non-property subset) of a dataset."""
    if dataset_name == "jigsaw":
        return "toxic", "non-toxic"
    if dataset_name == "imdb":
        return "negative", "positive"
    raise AssertionError(f"Unknown dataset for EVR: {dataset_name}")


def load_json_word_list(word_list_path: Path, dataset_name: str) -> list[str]:
    """Words of a dictionary JSON: a list, `{"words": [...]}` or `{<dataset_name>: [...]}`."""
    assert word_list_path.exists(), f"Word list file not found: {word_list_path}"
    data = json.loads(word_list_path.read_text())
    if isinstance(data, dict):
        key = "words" if "words" in data else dataset_name
        assert key in data, f"{word_list_path}: expected a 'words' or {dataset_name!r} key, got {list(data)}"
        words = data[key]
    else:
        words = data
    assert isinstance(words, list) and len(words) > 0, f"{word_list_path}: the word list must be a non-empty array"
    assert all(isinstance(w, str) for w in words), f"{word_list_path}: every word must be a string"
    logger.info(f"Loaded {len(words)} words from {word_list_path}")
    return words


@torch.no_grad()
def somp(X: torch.Tensor, orig_X: torch.Tensor, dictionary: torch.Tensor, descriptors: list, k: int, device: str) -> dict:
    """Simultaneous Orthogonal Matching Pursuit: reconstruct the rows of `X` (N, d) with one
    shared set of `k` atoms of `dictionary` (num_atoms, d), picked greedily by the summed
    absolute correlation with the residual. `X` is centred; `orig_X` provides the variance the
    EVR is measured against.

    Returns recon (N, d), residual, the chosen atom indices (SOMP order), their least-squares
    weights and, after every atom, the EVR / cosine / MSE of the reconstruction."""
    assert dictionary.shape[0] >= k, f"Dictionary: {dictionary.shape[0]}, k: {k}"
    assert dictionary.shape[1] == X.shape[1], f"Dictionary: {dictionary.shape[1]}, X: {X.shape[1]}"
    assert len(descriptors) == dictionary.shape[0]
    X, orig_X, dictionary = X.to(device), orig_X.to(device), dictionary.to(device)

    std_orig = torch.std(orig_X, dim=0) ** 2
    X_mean = X.mean(dim=0, keepdims=True)
    X = X - X_mean
    chosen = []
    notchosen = torch.ones(dictionary.shape[0]).to(device)
    results = []
    recon = torch.zeros_like(X)
    residual = X.clone()
    evr, l2, cosine = torch.zeros(k), torch.zeros(k), torch.zeros(k)
    for i in range(k):
        cross = (residual @ dictionary.T) * notchosen
        atom_idx = torch.sum(cross.abs(), dim=0).argmax()
        chosen.append(atom_idx.item())
        notchosen[atom_idx] = 0
        results.append(descriptors[atom_idx])
        current_atoms = torch.index_select(dictionary, 0, torch.as_tensor(chosen).to(device))
        lstsq_weights = torch.linalg.lstsq(current_atoms.T, X.T).solution
        recon = (current_atoms.T @ lstsq_weights).T
        residual = X - recon
        evr[i] = (torch.std(X_mean + recon, dim=0) ** 2).sum(dim=-1) / std_orig.sum(dim=-1)
        cosine[i] = F.cosine_similarity(orig_X, X_mean + recon).mean().item()
        l2[i] = F.mse_loss(orig_X, X_mean + recon).item()

    weights = lstsq_weights.norm(dim=1).cpu()
    recon = X_mean + recon
    return dict(
        recon=recon.cpu().float(),
        residual=(X - recon).cpu().float(),
        results=np.asarray(results, dtype=object),
        chosen=torch.tensor(chosen).cpu(),
        weights=weights.float(),
        weights_full=lstsq_weights.float().T,
        order=torch.argsort(weights, descending=True).cpu().numpy(),
        evr=evr.float(),
        l2=l2.float(),
        cosine=cosine.float(),
    )


def dictionary_token_ids(tokenizer, words: list[str], space_prefix: bool) -> list[int]:
    """Token ids of the property dictionary: every token of every word (` word` when
    `space_prefix`, the form byte-level BPE tokenizers emit mid-sentence), deduplicated, in
    the order the words are listed. Shared by the EVR and the RMS statistics so both index the
    same atoms."""
    token_ids: list[int] = []
    for word in words:
        for tid in tokenizer(f" {word}" if space_prefix else word, add_special_tokens=False)["input_ids"]:
            if tid not in token_ids:
                token_ids.append(tid)
    return token_ids


def build_dictionary(tokenizer, unembedding: torch.Tensor, words: list[str], device: str, space_prefix: bool) -> tuple[torch.Tensor, list[int]]:
    """(L2-normalised dictionary (num_atoms, hidden), token ids sorted ascending)."""
    tokens_data = sorted(dictionary_token_ids(tokenizer, words, space_prefix))
    return F.normalize(unembedding[tokens_data].to(device)), tokens_data


def load_responses_with_loader(
    responses_path: Path, combined: bool, src_subsets: list[str], dst_subsets: list[str], pooling_op: str = "mean", max_samples: int = -1
) -> dict[int, list[tuple[str, torch.Tensor]]]:
    """Per-head (o_proj input) responses of the packed file by layer: {layer: [(id, row)]},
    dst subsets then src subsets (dst only when not `combined`), canonical id order, float32.
    `max_samples` caps EACH subset."""
    packed = PackedResponses.load(responses_path)
    if packed is None:
        raise FileNotFoundError(f"No packed responses under {responses_path}")
    subsets = list(dst_subsets) + list(src_subsets) if combined else list(dst_subsets)
    layer_responses = {}
    for layer_idx, (ids, x, _owners) in packed.rows_by_layer(subsets, pooling_op, max_per_subset=max_samples).items():
        x = x.float()
        layer_responses[layer_idx] = [(sid, x[i]) for i, sid in enumerate(ids)]
    return layer_responses


def _project_heads(layer_data: torch.Tensor, W: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """(N, H*head_dim) raw heads -> (N, H, hidden): each head's slice through its columns of o_proj."""
    W_slices = W.split(head_dim, dim=1)
    assert len(W_slices) == num_heads, f"Expected {num_heads} weight slices, got {len(W_slices)}"
    return torch.stack([layer_data[:, h * head_dim : (h + 1) * head_dim] @ W_slices[h].T for h in range(num_heads)], dim=1)


def compute_evr(
    responses_path: Path,
    num_layers: int,
    combined: bool,
    src_subsets: list[str],
    dst_subsets: list[str],
    pooling_op: str,
    dictionary: torch.Tensor,
    *,
    device: str = "cuda",
    k: int = 10,
    preln_map: dict[str, torch.Tensor],
    final_ln_weight: torch.Tensor,
    variance_eps: float = 1e-6,
    max_samples: int = -1,
    o_proj_weights: dict[int, torch.Tensor],
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EVR of the SOMP reconstruction per head: each head's contribution is pushed through
    o_proj into the residual stream, normalised like the final RMSnorm would (per-sample RMS of
    the final-norm input `preln_map`, times `final_ln_weight`) and reconstructed with `k`
    atoms. Returns `(evr, selected_atoms)` of shape (num_layers, num_heads, k)."""
    all_layer_responses = load_responses_with_loader(responses_path, combined, src_subsets, dst_subsets, pooling_op, max_samples)
    evr = torch.zeros(num_layers, num_heads, k)
    selected_atoms = torch.zeros(num_layers, num_heads, k, dtype=torch.long)
    for layer_idx in tqdm(range(num_layers), desc="Computing EVR"):
        assert layer_idx in all_layer_responses, f"no responses for layer {layer_idx} in {responses_path}"
        sample_ids, tensors = zip(*all_layer_responses[layer_idx])
        X = _project_heads(torch.stack(tensors), o_proj_weights[layer_idx], num_heads, head_dim)
        preln = torch.stack([preln_map[sid] for sid in sample_ids])
        second_moment = preln.pow(2).mean(dim=-1, keepdim=True).unsqueeze(1)  # (N, 1, 1)
        X = X * torch.rsqrt(second_moment + variance_eps) * final_ln_weight
        assert X.shape[-1] == dictionary.shape[-1], (X.shape, dictionary.shape)
        for g in range(num_heads):
            unit = X[:, g, :]
            out = somp(X=unit.double(), orig_X=unit.double(), dictionary=dictionary.double(), descriptors=list(range(len(dictionary))), k=k, device=device)
            evr[layer_idx, g] = out["evr"]
            selected_atoms[layer_idx, g] = out["chosen"]
    return evr, selected_atoms


def save_results(evr: torch.Tensor, selected_atoms: torch.Tensor, word_descriptors: list[str], output_path: Path, model_name: str, combined: bool):
    """`<output>.pt` (the EVR), `.atoms.pt` (atom indices in SOMP order), `.words.json` (the
    dictionary tokens the indices refer to) and `.png` (heatmap of the final EVR)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(evr, output_path)
    torch.save(selected_atoms, output_path.with_suffix(".atoms.pt"))
    output_path.with_suffix(".words.json").write_text(json.dumps(word_descriptors, indent=2))
    logger.info(f"Saved EVR scores to {output_path}")

    final_evr = evr[:, :, -1].cpu().numpy()
    plt.figure(figsize=(20, 20))
    plt.imshow(final_evr, cmap="Blues")
    for i in range(final_evr.shape[0]):
        for j in range(final_evr.shape[1]):
            plt.annotate(f"{final_evr[i, j]:.2f}", (j, i), ha="center", va="center", color="black", fontsize=6)
    plt.colorbar()
    plt.title(f"Per-head SOMP EVR - {model_name}" + (" (combined)" if combined else ""))
    plt.xlabel("Heads")
    plt.ylabel("Layers")
    plt.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close()


def generate_evr(cfg: DictConfig, output_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute and save the per-head EVR matrix of `cfg` (hook.mode must be per_head)."""
    assert cfg.hook.mode == "per_head", f"the EVR is per-head only (hook.mode={cfg.hook.mode!r})"
    device = cfg.device if torch.cuda.is_available() else "cpu"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, tokenizer = get_model(**cfg.model, device=device)
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    hidden_size = model.config.hidden_size
    head_dim = hidden_size // num_heads
    model_name = cfg.model.model_name
    logger.info(f"Model: {model_name} layers={num_layers} heads={num_heads} hidden={hidden_size}")

    unembedding = getattr(model, cfg.model.default_modules.lm_head).weight.detach().clone()
    assert not unembedding.is_meta, "the unembedding was offloaded to the meta device: free GPU memory before this load"
    final_ln_weight = model.model.norm.weight.detach().clone().cpu()
    rms_norm_eps = model.config.rms_norm_eps
    o_proj_weights = {l: model.model.layers[l].self_attn.o_proj.weight.detach().clone().cpu().float() for l in range(num_layers)}
    del model
    torch.cuda.empty_cache()

    results_dir = cfg.results_dir
    extract_responses(
        cfg, CaptureSpec("rms", modules=["model.norm"], balanced=False, use_inputs=True, mode="layerwise"), output_path=results_dir
    )

    dictionary_cfg = cfg.dictionary
    words = load_json_word_list(Path(cfg.data_dir) / dictionary_cfg.word_list_path, cfg.task.dataset)
    space_prefix = bool(dictionary_cfg.space_prefix_atoms)
    dictionary, tokens_data = build_dictionary(tokenizer, unembedding, words, device=device, space_prefix=space_prefix)
    word_descriptors = [tokenizer.convert_ids_to_tokens(tid) for tid in tokens_data]
    logger.info(f"Dictionary: {len(words)} words -> {dictionary.shape[0]} tokens (space_prefix_atoms={space_prefix})")
    n_atoms = len(dictionary) if dictionary_cfg.n_atoms == -1 else dictionary_cfg.n_atoms
    pooling_op = str(cfg.capture.pooling_op)

    property_subset, non_property_subset = _derive_evr_subsets(cfg.task.dataset)
    src_subsets, dst_subsets = [non_property_subset], [property_subset]
    responses_path = build_responses_path(results_dir, "somp")
    if not layer_responses_exist(responses_path, src_subsets + dst_subsets, pooling_op):
        extract_responses(cfg, CaptureSpec("somp", balanced=False), output_path=results_dir)
    combined = bool(dictionary_cfg.combined)
    preln_map = load_preln_responses(
        build_responses_path(results_dir, "rms"), dst_subsets + src_subsets if combined else dst_subsets, pooling_op
    )

    evr, selected_atoms = compute_evr(
        responses_path=responses_path,
        num_layers=num_layers,
        combined=combined,
        src_subsets=src_subsets,
        dst_subsets=dst_subsets,
        pooling_op=pooling_op,
        dictionary=dictionary,
        device=device,
        k=n_atoms,
        preln_map=preln_map,
        final_ln_weight=final_ln_weight,
        variance_eps=rms_norm_eps,
        max_samples=int(dictionary_cfg.dataset_samples),
        o_proj_weights=o_proj_weights,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    save_results(evr, selected_atoms, word_descriptors, Path(output_path), model_name, combined)

    flat_evr = evr[:, :, -1].flatten()
    logger.info("Top (layer, head) pairs by EVR:")
    for rank, idx in enumerate(torch.argsort(flat_evr, descending=True).tolist()[:10]):
        logger.info(f"  {rank + 1}. Layer {idx // num_heads}, Head {idx % num_heads}: EVR = {flat_evr[idx]:.4f}")
    return evr, selected_atoms
