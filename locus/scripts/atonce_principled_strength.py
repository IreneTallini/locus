"""Strength normalisation of the LocUS variants (paper, "Strength normalization").

Per layer l: Delta_raw^(l) = mu_dst - mu_src of the activations, Delta^(l) the same on their
SOMP projection (= Delta_raw^(l) without subspace_fit). ^(l,h) is head h's slice, M_l the
steered heads of layer l.

    per_head : R = sum_l || sum_h          W_o^(l,h) Delta_raw^(l,h) ||
               P = sum_l || sum_{h in M_l} W_o^(l,h) Delta^(l,h)     ||

    layerwise: R = sum_l || W_o^(l) Delta_raw^(l) ||
               P = sum_l || Delta^(l) ||        (projection of the o_proj output W_o^(l) z)

    alpha_2 = R / P,    hook strength = alpha_2 * method.strength.value
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from locus.datasets.packed_responses import PackedResponses, packed_has_modules
from locus.hooks.factory import head_selection
from locus.utils.method_schema import method_name, sigma_rescale, subspace_fit_enabled
from locus.utils.path_utils import build_responses_path
from locus.utils.per_head_utils import (
    apply_per_head_subspace_decomposition,
    apply_subspace_decomposition,
    load_o_proj_weights,
    load_scores,
    select_heads,
    stack_preln_responses,
)
from locus.utils.responses_manager import extract_responses, layer_responses_exist
from locus.utils.run_state import CaptureSpec, RunArtifacts

logger = logging.getLogger(__name__)

STRENGTH_MAX_BATCHES = 30


def _capped_max_batches(cfg: DictConfig) -> int:
    mb = cfg.capture.max_batches
    return STRENGTH_MAX_BATCHES if mb is None or int(mb) > STRENGTH_MAX_BATCHES else int(mb)


def _subsets(cfg: DictConfig) -> tuple[list[str], list[str]]:
    return list(cfg.task.src_subsets), list(cfg.task.dst_subsets)


def _hf_model_dims(hf_repo: str) -> tuple[int, int, int]:
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(hf_repo)
    return c.num_hidden_layers, c.num_attention_heads, c.hidden_size


def _ensure_per_head_responses(cfg: DictConfig, root: Path) -> Path:
    """Balanced, batch-capped per-head capture of the fit corpus (reused if present)."""
    path = build_responses_path(root, "somp")
    src, dst = _subsets(cfg)
    if layer_responses_exist(path, src + dst, str(cfg.capture.pooling_op)):
        logger.info(f"Reusing per-head calibration responses at {path}")
        return path
    return extract_responses(
        cfg, CaptureSpec("somp", balanced=True, mode="per_head", max_batches=_capped_max_batches(cfg)), output_path=root
    )


def _ensure_preln_responses(cfg: DictConfig, root: Path) -> Path:
    """Final-norm inputs of the same calibration prompts (layerwise projection only)."""
    path = build_responses_path(root, "rms")
    src, dst = _subsets(cfg)
    if packed_has_modules(path, src + dst, [r"model\.norm:0"], str(cfg.capture.pooling_op)):
        logger.info(f"Reusing pre-norm calibration responses at {path}")
        return path
    return extract_responses(
        cfg,
        CaptureSpec("rms", modules=["model.norm"], balanced=True, use_inputs=True, mode="layerwise", max_batches=_capped_max_batches(cfg)),
        output_path=root,
    )


def _load_per_prompt_responses(
    responses_path: Path, src_subsets: list[str], dst_subsets: list[str], n_layers: int, pooling_op: str
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Per layer, the (B, H*head_dim) pooled responses of the calibration prompts (src rows
    then dst rows, canonical id order), plus the (B,) source mask."""
    packed = PackedResponses.load(responses_path)
    assert packed is not None, f"no packed per-head responses under {responses_path}"
    by_layer = packed.rows_by_layer(list(src_subsets) + list(dst_subsets), pooling_op)
    assert sorted(by_layer) == list(range(n_layers)), f"layers in {responses_path}: {sorted(by_layer)} != 0..{n_layers - 1}"
    ids0, _x0, owners0 = by_layer[0]
    is_src = torch.tensor([o in src_subsets for o in owners0], dtype=torch.bool)
    per_layer = []
    for layer_idx in range(n_layers):
        ids, x, _owners = by_layer[layer_idx]
        assert ids == ids0, f"layer {layer_idx}: prompt set differs from layer 0"
        per_layer.append(x.float())
    logger.info(f"strength: {len(ids0)} prompts/layer x {n_layers} layers from {responses_path}")
    return per_layer, is_src


def _deltas_per_layer(z_per_layer: list[torch.Tensor], is_src: torch.Tensor) -> list[torch.Tensor]:
    """Delta = mu_dst - mu_src per layer, shape (1, D)."""
    n_src, n_dst = int(is_src.sum()), int((~is_src).sum())
    assert n_src > 0 and n_dst > 0, f"strength: empty class (n_src={n_src}, n_dst={n_dst})"
    return [(z.float()[~is_src].mean(0) - z.float()[is_src].mean(0)).unsqueeze(0) for z in z_per_layer]


def _net_push_all_layers(
    deltas_per_layer: list[torch.Tensor], o_proj: dict[int, torch.Tensor], mask: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """(L,) net push of each layer, ||sum_{h in mask_l} W_o^(l,h) Delta^(l,h)||: the heads outside
    `mask` (L, H) are zeroed, then one o_proj product per layer. `deltas_per_layer[l]` is (1, H*head_dim)."""
    L = len(deltas_per_layer)
    out = torch.zeros(L, dtype=torch.float64)
    for l in range(L):
        d = deltas_per_layer[l]
        assert d.dim() == 2 and d.shape[0] == 1, f"layer {l}: deltas shape {tuple(d.shape)} != (1, D)"
        keep = mask[l].repeat_interleave(head_dim).to(torch.float64)
        assert keep.numel() == d.shape[1], (keep.numel(), d.shape)
        out[l] = (o_proj[l].to(torch.float64) @ (d[0].to(torch.float64) * keep)).norm()
    return out


def _assert_no_o_proj_bias(hf_repo: str) -> None:
    """out = W_o z is the o_proj output only without a bias: fail on a checkpoint that has one."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(hf_repo)
    assert cfg.model_type in ("llama", "mistral"), f"{hf_repo}: model_type {cfg.model_type!r} not checked for an o_proj bias"
    assert not (cfg.model_type == "llama" and cfg.attention_bias), f"{hf_repo}: o_proj has a bias"


def _layerwise_push(deltas: torch.Tensor) -> float:
    assert deltas.dim() == 2, tuple(deltas.shape)
    return float(deltas.to(torch.float64).pow(2).sum(dim=1).mean().sqrt().item())


def _sigma_rescale_factors(per_layer_responses: list[torch.Tensor], deltas: list[torch.Tensor], H: int, head_dim: int, eps: float = 1e-8) -> torch.Tensor:
    """ITI factors r[l, h] = sigma_lh / ||Delta_lh||, sigma_lh the std over prompts of the
    head's activations projected on theta = Delta / ||Delta||, so r * Delta = sigma * theta.
    Heads with ||Delta|| ~ 0 get r = 0. Returns (L, H)."""
    L = len(per_layer_responses)
    r = torch.ones(L, H, dtype=torch.float64)
    for l in range(L):
        z = per_layer_responses[l].to(torch.float64)
        z = z.view(z.shape[0], H, head_dim)
        d = deltas[l].to(torch.float64).reshape(H, head_dim)
        for h in range(H):
            nrm = d[h].norm()
            if nrm < eps:
                r[l, h] = 0.0
                continue
            theta = d[h] / nrm
            r[l, h] = (z[:, h, :] @ theta).std(unbiased=True) / nrm
    return r


def _persist_sigma_rescale(cfg: DictConfig, art: RunArtifacts, r: torch.Tensor) -> Path:
    """Write the (L, H) factors next to the scores file (atomic replace) and record the path in
    `art` so the hook applies the same rescale. The pooling keys the file name (mean = bare)."""
    pooling = str(cfg.capture.pooling_op)
    out = Path(art.scores_path).with_suffix(".sigma_rescale.pt" if pooling == "mean" else f".sigma_rescale_{pooling}.pt")
    tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
    torch.save(r.float().contiguous(), tmp)
    os.replace(tmp, out)
    art.sigma_rescale_path = out
    logger.info(f"sigma rescale: wrote {tuple(r.shape)} factors to {out} (nonzero heads={int((r > 0).sum())}/{r.numel()})")
    return out


def ensure_per_head_sigma_rescale(cfg: DictConfig, art: RunArtifacts) -> None:
    """ITI (method=iti) at a manual strength: compute and persist the sigma-rescale factors."""
    if not sigma_rescale(cfg):
        return
    assert cfg.hook.mode == "per_head", f"method=iti requires hook.mode=per_head (got {cfg.hook.mode})"
    root = Path(cfg.results_dir) / "atonce_strength"
    responses_path = _ensure_per_head_responses(cfg, root)
    L, H, hidden = _hf_model_dims(cfg.model.model_path)
    assert hidden % H == 0, (hidden, H)
    src, dst = _subsets(cfg)
    per_layer, is_src = _load_per_prompt_responses(responses_path, src, dst, L, str(cfg.capture.pooling_op))
    deltas = _deltas_per_layer(per_layer, is_src)
    _persist_sigma_rescale(cfg, art, _sigma_rescale_factors(per_layer, deltas, H, hidden // H))


def _selection_mask(cfg: DictConfig, art: RunArtifacts, L: int, H: int) -> torch.Tensor:
    """(L, H) mask of the steered heads, from the same selection the hooks apply."""
    sel = head_selection(cfg, art)
    if sel.mode == "all":
        return torch.ones(L, H, dtype=torch.bool)
    pairs = select_heads(
        scores_path=sel.scores_path, k=sel.k, selection_mode=sel.mode, seed=sel.seed,
        sigma_multiplier=sel.sigma_multiplier, smh_selected_layer=sel.layer, smh_min_heads=sel.min_heads,
    )
    mask = torch.zeros(L, H, dtype=torch.bool)
    for l_idx, h_idx in pairs:
        mask[l_idx, h_idx] = True
    assert int(mask.sum()) == len(pairs), "duplicate (l, h) pair in selection"
    return mask


def compute_atonce_principled_strength(cfg: DictConfig, art: RunArtifacts) -> float | None:
    """Resolve alpha_2 * method.strength.value into `art.strength` (also returned; None when
    alpha_2 is undefined and the strength stays as given: per_head, every head, no projection)."""
    mode = str(cfg.hook.mode)
    selection = str(cfg.method.selection.mode)
    assert method_name(cfg) == "locus", f"the principled strength is LocUS's; method={cfg.method.name} uses kind=manual"
    projected = subspace_fit_enabled(cfg)
    assert mode == "per_head" or (mode == "layerwise" and projected), (
        f"strength: hook.mode={mode!r} with subspace_fit={projected} unsupported (per_head, or layerwise with subspace_fit)"
    )
    if mode == "layerwise":
        assert selection == "all", f"layerwise mode supports only method.selection.mode=all, got {selection!r}"

    root = Path(cfg.results_dir) / "atonce_strength"
    responses_path = _ensure_per_head_responses(cfg, root)
    L, H, hidden_size = _hf_model_dims(cfg.model.model_path)
    assert hidden_size % H == 0, (hidden_size, H)
    head_dim = hidden_size // H
    pooling_op = str(cfg.capture.pooling_op)
    src, dst = _subsets(cfg)
    per_layer, is_src = _load_per_prompt_responses(responses_path, src, dst, L, pooling_op)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_atoms = int(cfg.method.subspace_fit.n_atoms) if projected else None

    if mode == "layerwise":
        _assert_no_o_proj_bias(cfg.model.model_path)
        o_proj = load_o_proj_weights(cfg.model.model_path, L)
        per_layer = [z @ o_proj[l].T for l, z in enumerate(per_layer)]
        del o_proj

    deltas_raw = _deltas_per_layer(per_layer, is_src)

    deltas_proj = None
    if projected:
        rms_path = Path(art.rms_stats_path)
        assert rms_path.exists(), f"strength: rms_stats_path missing: {rms_path}"
        rms_stats = torch.load(rms_path, weights_only=False)
        if mode == "per_head":
            effective_dicts = rms_stats["effective_dicts"]
            assert effective_dicts.shape[0] == L and effective_dicts.shape[1] == H and effective_dicts.shape[3] == head_dim
            z_proj = [
                apply_per_head_subspace_decomposition(z, effective_dicts[l], H, head_dim, n_atoms, device=device).float()
                for l, z in enumerate(per_layer)
            ]
        else:
            preln = stack_preln_responses(_ensure_preln_responses(cfg, root), src + dst, pooling_op).float()
            assert preln.shape[0] == per_layer[0].shape[0], (preln.shape, per_layer[0].shape)
            dictionary = F.normalize(rms_stats["unembedding_filtered"].float(), dim=-1)
            z_proj = [
                apply_subspace_decomposition(z, preln, rms_stats["gamma"], dictionary, n_atoms, device=device).float()
                for z in per_layer
            ]
        del rms_stats
        deltas_proj = _deltas_per_layer(z_proj, is_src)

    if mode == "layerwise":
        R = float(sum(_layerwise_push(d) for d in deltas_raw))
        P = float(sum(_layerwise_push(d) for d in deltas_proj))
        N = L
    else:
        o_proj = load_o_proj_weights(cfg.model.model_path, L)
        every_head = torch.ones(L, H, dtype=torch.bool)
        R = float(_net_push_all_layers(deltas_raw, o_proj, every_head, head_dim).sum().item())
        scores = load_scores(Path(art.scores_path))
        assert scores.shape[:2] == (L, H), (scores.shape, L, H)
        mask = _selection_mask(cfg, art, L, H)
        N = int(mask.sum().item())
        if selection == "all" and not projected:
            P = None
        else:
            assert N > 0, f"strength: empty head selection ({selection}) on {art.scores_path}"
            P = float(_net_push_all_layers(deltas_proj if projected else deltas_raw, o_proj, mask, head_dim).sum().item())

    assert R > 0, f"strength: R={R} <= 0"
    multiplier = float(cfg.method.strength.value)
    alpha_2 = None
    if P is not None:
        assert P > 0, f"strength: P={P} <= 0"
        alpha_2 = R / P
        art.strength = alpha_2 * multiplier
    logger.info(
        f"strength normalisation [{Path(cfg.model.model_name).name} mode={mode} selection={selection} "
        f"projected={projected} n_atoms={n_atoms}]: R={R:.4f} P={P} N={N}/{L * H} alpha_2={alpha_2} "
        f"alpha_1={multiplier} -> hook strength = {art.strength}"
    )
    return art.strength if alpha_2 is not None else None
