import abc
import logging
import typing as t
from pathlib import Path

import torch

from locus.utils.per_head_utils import extract_layer_idx
from locus.utils.per_head_utils import select_heads as select_heads_from_scores
from locus.utils.run_state import HeadSelection
from locus.utils.utils import split_module_spec

logger = logging.getLogger(__name__)

_selection_cache: dict[str, list] = {}


def select_heads(steered: torch.Tensor, original: torch.Tensor, selected_heads: list[int] | None, num_heads: int) -> torch.Tensor:
    """Take the steered values on the selected heads and the original ones elsewhere.
    Tensors are flat: (batch, seq, num_heads * head_dim); `None` selects every head."""
    heads_to_use = selected_heads if selected_heads is not None else list(range(num_heads))
    head_dim = steered.shape[-1] // num_heads
    flat_mask = torch.zeros(num_heads * head_dim, dtype=torch.bool, device=steered.device)
    for h in heads_to_use:
        flat_mask[h * head_dim : (h + 1) * head_dim] = True
    return torch.where(flat_mask.view(1, 1, -1), steered, original.to(dtype=steered.dtype))


class InterventionHook(torch.nn.Module):
    """A forward hook that edits the activations of a module (built by
    `locus.hooks.factory.build_hook`).

    `mode` per_head edits the o_proj INPUT head by head and re-applies o_proj; layerwise edits
    the module output. `intervention_position` is `last` (the last sequence position) or
    `all`. `selection` picks the heads of per_head (None = all); a layerwise hook accepts only
    selection mode `all`. `sigma_rescale_path`: cached (L, H) ITI factors sigma / ||Delta||;
    None applies the raw difference-of-means update.
    """

    def __init__(
        self,
        module_name: str,
        device: str,
        intervention_position: t.Literal["all", "last"],
        dtype: torch.dtype = torch.float32,
        mode: str = "layerwise",
        num_heads: int | None = None,
        selection: HeadSelection | None = None,
        sigma_rescale_path: str | Path | None = None,
    ):
        super().__init__()
        self.module_name = module_name
        self.device = device
        self.select_tensor = split_module_spec(module_name)[1]
        assert intervention_position in ("all", "last"), intervention_position
        self.intervention_position = intervention_position
        self.dtype = dtype
        assert mode in ("per_head", "layerwise"), mode
        self.is_per_head = mode == "per_head"
        self.num_heads = num_heads
        self.sigma_rescale_path = sigma_rescale_path
        self.selected_heads = None

        # `last` position of each batch row, set by the caller when the batch is RIGHT-padded
        # (lm-eval scoring: `evaluate_eleuther.SteeredHFLM`). None = column -1 (generation and
        # the token-by-token PPL loop, where every row ends at -1). With `require_last_index` a
        # forward without the indices raises instead of editing column -1.
        self.last_index: torch.Tensor | None = None
        self.require_last_index = False

        selection_mode = "all" if selection is None else selection.mode
        assert self.is_per_head or selection_mode == "all", (
            f"layerwise hooks steer every layer: selection mode must be all, got {selection_mode!r}"
        )
        if selection_mode != "all":
            scores_path = Path(selection.scores_path)
            assert scores_path.exists(), f"Scores file not found: {scores_path}"
            layer_idx = extract_layer_idx(self.module_name)
            cache_key = (
                f"heads:{scores_path}:{selection.k}:{selection_mode}:{selection.seed}:"
                f"sigma={selection.sigma_multiplier}:smhL={selection.layer}:smhmin={selection.min_heads}"
            )
            if cache_key not in _selection_cache:
                all_selected = select_heads_from_scores(
                    scores_path=scores_path,
                    k=selection.k,
                    selection_mode=selection_mode,
                    seed=selection.seed,
                    sigma_multiplier=selection.sigma_multiplier,
                    smh_selected_layer=selection.layer,
                    smh_min_heads=selection.min_heads,
                )
                _selection_cache[cache_key] = all_selected
                logger.info(
                    f"Selected {len(all_selected)} heads (mode={selection_mode}, k={selection.k}, "
                    f"sigma_mult={selection.sigma_multiplier}): {all_selected}"
                )
            all_selected = _selection_cache[cache_key]
            self.selected_heads = [h for (l, h) in all_selected if l == layer_idx]

    def save_state_dict(self, state_path: Path) -> None:
        torch.save(self.state_dict(), state_path)

    def from_state_path(self, state_path: Path) -> None:
        self.load_state_dict(torch.load(state_path, weights_only=False))

    def fit(self, responses: torch.Tensor, labels: torch.Tensor, **kwargs) -> None:
        """Flatten the responses to (B, D) and fit the hook statistics."""
        self._fit_impl(responses.reshape(responses.shape[0], -1), labels, **kwargs)

    @abc.abstractmethod
    def _fit_impl(self, responses: torch.Tensor, labels: torch.Tensor, **kwargs) -> None:
        raise NotImplementedError

    def _post_load(self) -> None:
        """Called at the end of `fit` and of `load_state_dict`: every buffer must be set."""
        for buffer_name, buffer in self.named_buffers():
            assert buffer.numel() > 0, f"Buffer {buffer_name} has not been initialized."

    def update(self, *args, **kwargs):
        return None

    def __call__(self, module, input_, output):
        x = input_ if self.is_per_head else output
        if isinstance(x, tuple) and self.select_tensor is not None:
            selected_x = x[self.select_tensor]
        elif isinstance(x, tuple):
            selected_x = x[0]
        else:
            selected_x = x

        h_original = selected_x.clone() if self.is_per_head else None
        original_ndim = selected_x.ndim
        if original_ndim == 2:
            selected_x = selected_x[:, None, :]
        assert original_ndim <= 3, f"Unsupported tensor rank {original_ndim}"

        if self.intervention_position == "last":
            if self.last_index is None:
                assert not self.require_last_index, f"{self.module_name}: right-padded batch without per-row last indices"
                intervention_target = selected_x[:, -1, None, ...]
            else:
                rows = torch.arange(selected_x.shape[0], device=selected_x.device)
                idx = self.last_index.to(selected_x.device)
                assert idx.shape == (selected_x.shape[0],) and bool((idx >= 0).all()) and bool((idx < selected_x.shape[1]).all()), (
                    self.module_name, tuple(idx.shape), tuple(selected_x.shape))
                intervention_target = selected_x[rows, idx, None, ...]
        else:
            intervention_target = selected_x

        dtype, device = intervention_target.dtype, intervention_target.device
        modified = self.forward(module, input_, intervention_target.to(dtype=self.dtype, device=self.device))
        modified = modified.to(dtype=dtype, device=device)

        if self.intervention_position == "last":
            if self.last_index is None:
                selected_x[:, -1, ...] = modified[:, 0, ...]
            else:
                selected_x[rows, idx, ...] = modified[:, 0, ...]
        else:
            selected_x = modified
        if original_ndim == 2:
            selected_x = selected_x[:, 0, :]

        if self.is_per_head:
            selected_x = select_heads(steered=selected_x, original=h_original, selected_heads=self.selected_heads, num_heads=self.num_heads)
            return module.forward(selected_x)

        if isinstance(x, tuple):
            x = list(x)
            x[self.select_tensor if self.select_tensor is not None else 0] = selected_x
            return tuple(x)
        return selected_x

    @abc.abstractmethod
    def forward(self, module, input_, output):
        """Edit `output` (the selected positions, in the hook's dtype and device)."""
        raise NotImplementedError
