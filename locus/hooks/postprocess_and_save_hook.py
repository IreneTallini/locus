import logging
import typing as t

import torch

from locus.datasets.packed_responses import PackedSink
from locus.hooks.responses_hook import ResponsesHook
from locus.utils.utils import join_module_spec, split_module_spec

from .pooling_ops import get_pooling_op


def pooling_mask(batch: dict) -> torch.Tensor:
    """(B, T) mask of the positions a capture pools: the attention mask, minus the first
    `prompt_len` real tokens of every row when the batch carries `prompt_len` (chat fits pool
    the response only; IMDb has no `prompt_len` and pools every real token).

    Rows are LEFT-padded (`get_model`), so the prompt starts at the first real token, not at
    column 0."""
    attention_mask = batch["attention_mask"]
    if "prompt_len" not in batch:
        return attention_mask
    response_mask = attention_mask.clone()
    for i, pl in enumerate(batch["prompt_len"]):
        real = attention_mask[i].nonzero()
        start = int(real[0]) if len(real) else 0
        response_mask[i, : start + int(pl)] = 0
        assert bool(response_mask[i].any()), f"sample {i}: no response tokens left after masking prompt_len={pl}"
    return response_mask


class PostprocessAndSaveHook(ResponsesHook):
    """Pool the captured tensor of a module over its tokens and hand every pooled sample to the
    pass's `PackedSink`. `mode` per_head captures the o_proj INPUT (the concatenated head
    outputs); layerwise captures the module output, or its input when `use_inputs`."""

    def __init__(
        self,
        module_name: str,
        pooling_op_names: list[str],
        sink: PackedSink | None,
        mode: str = "layerwise",
        num_heads: int | None = None,
        use_inputs: bool = False,
    ):
        super().__init__()
        self.module_name = module_name
        self.pooling_ops = torch.nn.ModuleList([get_pooling_op(name) for name in pooling_op_names])
        self.sink = sink
        self.batch_idx = None
        self.batch = None
        self.use_inputs = use_inputs
        assert mode in ("per_head", "layerwise"), mode
        self.is_per_head = mode == "per_head"
        self.num_heads = num_heads

    def update(self, batch_idx: int, batch: dict) -> None:
        self.batch_idx = batch_idx
        self.batch = batch

    def save(self, module_name: str, output: torch.Tensor) -> None:
        """Pool `output` (B, T, D) with every pooling op and add the rows to the sink."""
        attention_mask = pooling_mask(self.batch)
        output = output.detach()
        for pooling_op in self.pooling_ops:
            pooled_output = pooling_op(output.clone(), attention_mask=attention_mask)
            if self.sink is None:
                continue
            for sample_index in range(len(pooled_output)):
                self.sink.add(
                    self.batch["subset"][sample_index],
                    module_name,
                    pooling_op.name,
                    self.batch["id"][sample_index],
                    pooled_output[sample_index],
                )

    def __call__(self, module, input, output) -> None:
        assert self.batch is not None, "Must call update() with a batch and batch_idx."
        x = input if self.use_inputs or self.is_per_head else output

        def _hook(module_name: str, x: t.Any):
            base, idx = split_module_spec(module_name)
            if isinstance(x, torch.Tensor):
                self.save(join_module_spec(base, 0 if idx is None else idx), x)
            elif isinstance(x, (list, tuple)):
                if idx is not None:
                    _hook(module_name, x[idx])
                else:
                    for i in range(len(x)):
                        _hook(join_module_spec(base, i), x[i])
            else:
                logging.warning(f"Found {type(x)} in {self.module_name}")

        _hook(self.module_name, x)
