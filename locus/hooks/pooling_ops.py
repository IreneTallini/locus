from functools import partial

import torch


class TorchPoolingOP(torch.nn.Module):
    """Pool a (B, T, D) tensor over the token dimension, ignoring masked positions; a (B, D)
    tensor is returned as is."""

    TORCH_POOLING_FUNCTIONS = {
        "mean": torch.nanmean,
        "last": partial(torch.select, index=-1),
    }

    def __init__(self, op_name: str):
        super().__init__()
        self.name = op_name
        self.op = self.TORCH_POOLING_FUNCTIONS[self.name]

    def forward(self, tensor: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        if attention_mask is not None:
            tensor[~attention_mask.bool()] = torch.nan
        if tensor.dim() == 2:
            return tensor
        assert tensor.dim() == 3, f"Tensor shape {tensor.shape} not supported by the pooling op."
        ret = self.op(tensor, dim=1)
        assert not torch.any(ret != ret), "NaNs or inf in output of pooling op."
        return ret


def get_pooling_op(pooling_op_name: str) -> TorchPoolingOP:
    return TorchPoolingOP(pooling_op_name)
