import typing as t
from pathlib import Path

import torch

from locus.hooks.intervention_hook import InterventionHook
from locus.utils.per_head_utils import extract_layer_idx
from locus.utils.run_state import HeadSelection


class DoMHook(InterventionHook):
    """Difference-of-means steering hook.

    Fit: per-class mean / std of the pooled responses (`mu1` / `std1` = source, `mu2` / `std2`
    = target). Forward: `z <- z + strength * (mu2 - mu1)` on the dimensions whose std exceeds
    `std_eps`, or `z + strength * r * (mu2 - mu1)` under the ITI per-head sigma rescale.
    """

    def __init__(
        self,
        module_name: str,
        device: str = None,
        intervention_position: str = "all",
        dtype: torch.dtype = torch.float32,
        strength: float = 1.0,
        std_eps: float = 1e-4,
        mode: str = "layerwise",
        num_heads: int | None = None,
        selection: HeadSelection | None = None,
        sigma_rescale_path: str | Path | None = None,
    ):
        super().__init__(
            module_name=module_name,
            device=device,
            intervention_position=intervention_position,
            dtype=dtype,
            mode=mode,
            num_heads=num_heads,
            selection=selection,
            sigma_rescale_path=sigma_rescale_path,
        )
        self.strength = float(strength)
        self.std_eps = float(std_eps)
        for buffer_name in ["mu1", "mu2", "std1", "std2"]:
            self.register_buffer(buffer_name, torch.empty(0))

    def __str__(self):
        return f"DoMHook(module_name={self.module_name}, strength={self.strength:0.2f})"

    def state_dict(self, *args, **kwargs) -> dict:
        return super().state_dict()

    def load_state_dict(self, state_dict: t.Mapping[str, t.Any], strict: bool = True, assign: bool = False) -> None:
        for buffer_name, _ in self.named_buffers():
            setattr(self, buffer_name, state_dict[buffer_name].to(self.device).to(self.dtype))
        self._post_load()

    def _fit_impl(self, responses: torch.Tensor, labels: torch.Tensor, **kwargs) -> None:
        z_f64 = responses.to(torch.float64)
        labels = labels.to(torch.bool)
        self.mu1 = torch.mean(z_f64[labels], dim=0).to(self.dtype)
        self.std1 = torch.std(z_f64[labels], dim=0).to(self.dtype)
        self.mu2 = torch.mean(z_f64[~labels], dim=0).to(self.dtype)
        self.std2 = torch.std(z_f64[~labels], dim=0).to(self.dtype)
        self._post_load()

    def _post_load(self) -> None:
        super()._post_load()
        self.mask = (self.std1 > self.std_eps) & (self.std2 > self.std_eps)
        self.mu1_m = self.mu1[self.mask]
        self.mu2_m = self.mu2[self.mask]
        self.delta_rescale_m = self._build_delta_rescale_m()

    def _build_delta_rescale_m(self) -> torch.Tensor | None:
        """ITI sigma-rescale vector on the masked update: r[layer, h] of the cached (L, H)
        factors broadcast over head h's block; None without a `sigma_rescale_path`."""
        if not self.sigma_rescale_path or not self.is_per_head:
            return None
        r = torch.load(self.sigma_rescale_path, map_location="cpu", weights_only=False)  # (L, H)
        D = self.mu1.numel()
        assert D % self.num_heads == 0, (D, self.num_heads)
        head_dim = D // self.num_heads
        r_layer = r[extract_layer_idx(self.module_name)]
        rescale = torch.ones(D, dtype=self.dtype, device=self.mu1.device)
        for h in range(self.num_heads):
            rescale[h * head_dim : (h + 1) * head_dim] = float(r_layer[h])
        return rescale[self.mask].view(1, -1)

    def forward(self, module, input, output) -> t.Any:
        output_shape = output.shape
        assert len(output_shape) == 3, f"Expected a 3D tensor, got shape {tuple(output_shape)}."
        output = output.view(-1, output_shape[2])
        self.mu1_m = self.mu1_m.view(1, -1)
        self.mu2_m = self.mu2_m.view(1, -1)
        z_unit = output[:, self.mask]
        if self.delta_rescale_m is None:
            z_ot = (z_unit - self.mu1_m) + self.mu2_m
        else:
            z_ot = z_unit + self.delta_rescale_m * (self.mu2_m - self.mu1_m)
        z_ot = self.strength * z_ot + (1 - self.strength) * z_unit
        output[:, self.mask] = z_ot
        return output.view(*output_shape)
