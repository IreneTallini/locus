"""SMH layer selection (Izawa et al. 2026, Section 4.2 and Appendix D.3): the layer-wise cosine
heatmap of the residual-stream steering direction.

Two residual-stream sites per layer k, both before the norm (the inputs of the norm modules):

    attn_L{k+1} = input of model.layers[k].input_layernorm           (before attention k)
    mlp_L{k+1}  = input of model.layers[k].post_attention_layernorm  (attention k added)

Per site, v_p = mean_dst(h_p) - mean_src(h_p) over the fit samples (pooled tokens). The 2L
vectors are interleaved [attn_L1, mlp_L1, attn_L2, ...] and the cosine of every pair is the
heatmap; the Style Modulation Heads live in the attention layer after which the direction
locks into the final one. The steered layer is read from the heatmap by hand and passed as
`method.selection.layer` (0-based).
"""

import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from locus.datasets.packed_responses import PackedResponses, packed_has_modules
from locus.scripts.generate_evr_matrix import _derive_evr_subsets
from locus.utils.path_utils import build_responses_path
from locus.utils.responses_manager import extract_responses
from locus.utils.run_state import CaptureSpec

logger = logging.getLogger(__name__)

SITES = ("input_layernorm", "post_attention_layernorm")
SITE_TAG = {"input_layernorm": "attn", "post_attention_layernorm": "mlp"}
RESIDUAL_MODULES = [f"model.layers.[0-9]+.{site}" for site in SITES]
SIDECAR_SUFFIX = ".smh_cos.json"
RESPONSE_TYPE = "residual"


def _has_residual_responses(path: Path, subsets: list[str], pooling_op: str) -> bool:
    return packed_has_modules(path, subsets, [rf"model\.layers\.\d+\.{site}:0" for site in SITES], pooling_op)


def ensure_residual_responses(cfg: DictConfig, results_dir: str, all_subsets: list[str]) -> Path:
    """Pre-norm residual stream at both sites of every layer, pooled over the fit sample's tokens."""
    residual_path = build_responses_path(results_dir, RESPONSE_TYPE)
    if _has_residual_responses(residual_path, all_subsets, str(cfg.capture.pooling_op)):
        logger.info(f"Reusing residual responses at {residual_path}")
        return residual_path
    return extract_responses(
        cfg,
        CaptureSpec(RESPONSE_TYPE, modules=RESIDUAL_MODULES, balanced=False, use_inputs=True, mode="layerwise"),
        output_path=results_dir,
    )


def _load_site_diffmeans(residual_path: Path, src_subsets: list[str], dst_subsets: list[str], pooling_op: str) -> tuple[torch.Tensor, list[str], int, int]:
    """(V (2L, hidden) with rows [attn_L1, mlp_L1, ...], labels, n_src, n_dst)."""
    packed = PackedResponses.load(residual_path)
    assert packed is not None, f"no packed residual responses under {residual_path}"
    subsets = list(dst_subsets) + list(src_subsets)
    per_site = {site: packed.rows_by_layer(subsets, pooling_op, rf"model\.layers\.(\d+)\.{site}:0") for site in SITES}
    layers = sorted(per_site[SITES[0]])
    assert layers == list(range(len(layers))), f"residual layers not contiguous: {layers}"
    assert all(sorted(per_site[s]) == layers for s in SITES), {s: sorted(per_site[s]) for s in SITES}
    counts = set()
    vectors, labels = [], []
    for layer in layers:
        for site in SITES:
            _ids, x, owners = per_site[site][layer]
            is_dst = torch.tensor([o in dst_subsets for o in owners])
            x = x.float()
            counts.add((int((~is_dst).sum()), int(is_dst.sum())))
            vectors.append(x[is_dst].mean(0) - x[~is_dst].mean(0))
            labels.append(f"{SITE_TAG[site]}_L{layer + 1}")
    assert len(counts) == 1, f"uneven sample counts across sites: {counts}"
    n_src, n_dst = next(iter(counts))
    assert n_src > 0 and n_dst > 0, f"empty class under {residual_path}: {counts}"
    return torch.stack(vectors), labels, n_src, n_dst


def cosine_matrix(V: torch.Tensor) -> torch.Tensor:
    Vn = F.normalize(V.double(), dim=1)
    return Vn @ Vn.T


def suggest_attention_layer(C: torch.Tensor) -> tuple[int, list[float], list[float], list[float]]:
    """From the interleaved (2L, 2L) cosine matrix: s[p] = cos with the last point; the
    attention step of layer k is s[mlp_k] - s[attn_k]. Returns the 0-based layer with the
    largest attention step among layers 1..L-2, plus s and the attention / MLP steps."""
    n = C.shape[0]
    assert C.shape == (n, n) and n % 2 == 0, tuple(C.shape)
    num_layers = n // 2
    assert num_layers >= 3, f"need >= 3 layers, got {num_layers}"
    s = [float(x) for x in C[:, -1]]
    attn_steps = [s[2 * k + 1] - s[2 * k] for k in range(num_layers)]
    mlp_steps = [s[2 * k + 2] - s[2 * k + 1] for k in range(num_layers - 1)]
    k = max(range(1, num_layers - 1), key=lambda i: attn_steps[i])
    return k, s, attn_steps, mlp_steps


def _save_diagnostics(sidecar_path: Path, V, C, labels, layer, s, attn_steps, mlp_steps, meta: dict) -> None:
    sidecar_path = Path(sidecar_path)
    assert sidecar_path.name.endswith(SIDECAR_SUFFIX), sidecar_path
    stem = str(sidecar_path)[: -len(SIDECAR_SUFFIX)]
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(json.dumps({
        **meta,
        "layer": int(layer),
        "layer_label": f"L{layer + 1}",
        "rule": "argmax over layers 1..L-2 of the attention step s[mlp_k]-s[attn_k], s = cos to the last point",
        "labels": labels,
        "cos_to_last": s,
        "attn_steps": attn_steps,
        "mlp_steps": mlp_steps,
        "matrix": C.tolist(),
    }))
    torch.save({"labels": labels, "vectors": V.float(), "matrix": C, **meta}, f"{stem}.smh_cos.pt")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(C.float().numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ticks = list(range(0, len(labels), 4))
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[t] for t in ticks], rotation=90, fontsize=7)
    ax.set_yticks(ticks)
    ax.set_yticklabels([labels[t] for t in ticks], fontsize=7)
    for p in (2 * layer, 2 * layer + 1):
        ax.axvline(p, color="k", lw=0.6, ls="--")
        ax.axhline(p, color="k", lw=0.6, ls="--")
    ax.set_title(f"{meta['model']} / {meta['task']}  pre-norm attn/MLP inputs  (suggested L{layer + 1} = model.layers[{layer}])", fontsize=9)
    fig.colorbar(im, label="cosine similarity")
    fig.savefig(f"{stem}.smh_cos.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"SMH layer sidecar -> {sidecar_path} (suggested L{layer + 1} = model.layers[{layer}])")


def compute_smh_transition_layer(cfg: DictConfig, sidecar_path: Path) -> int:
    """Write the cosine heatmap sidecars and return the suggested 0-based layer."""
    dataset = cfg.task.dataset
    property_subset, non_property_subset = _derive_evr_subsets(dataset)
    src_subsets, dst_subsets = [non_property_subset], [property_subset]
    residual_path = ensure_residual_responses(cfg, cfg.results_dir, src_subsets + dst_subsets)
    pooling_op = str(cfg.capture.pooling_op)
    V, labels, n_src, n_dst = _load_site_diffmeans(residual_path, src_subsets, dst_subsets, pooling_op)
    C = cosine_matrix(V)
    layer, s, attn_steps, mlp_steps = suggest_attention_layer(C)
    meta = {
        "model": Path(cfg.model.model_name).name,
        "task": dataset,
        "num_layers": len(labels) // 2,
        "sites": {SITE_TAG[x]: f"input of model.layers[k].{x} (pre-norm)" for x in SITES},
        "pooling_op": pooling_op,
        "src_subsets": src_subsets,
        "dst_subsets": dst_subsets,
        "n_src": n_src,
        "n_dst": n_dst,
    }
    _save_diagnostics(sidecar_path, V, C, labels, layer, s, attn_steps, mlp_steps, meta)
    return int(layer)
