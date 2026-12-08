import gc
import os
import typing as t
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from locus.utils.utils import get_device


def get_model(
    model_path: str | Path,
    seq_len: int,
    dtype: t.Any = None,
    device: str = None,
    device_map: str | None = None,
    **kwargs,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a Hugging Face causal LM and its tokenizer, set up for left-padded batches.

    The model cache is `$HF_HUB_CACHE` (required); `$HF_TOKEN` is passed for gated repos.
    Tokenizer: `model_max_length = seq_len` (so `truncation=True` cuts at `seq_len`),
    left padding (batched generation appends at the end of each row), and BOS reused as pad
    when the tokenizer ships none (Llama-3.1, Mistral; no new token, padded positions are
    hidden by the attention mask). `generation_config.pad_token_id` follows the tokenizer.

    `device_map` ("auto") shards a model too large for one GPU; otherwise the model is loaded
    on `device`. Extra keyword arguments (the rest of a model config block) are ignored.
    """
    cache_dir = Path(os.environ["HF_HUB_CACHE"]).absolute()
    hf_token = os.environ.get("HF_TOKEN")
    if device is None:
        device = get_device()
    dmap = device_map if device_map is not None else device
    if dtype is None:
        dtype = torch.get_default_dtype()

    # Return the VRAM of the previous stage's model to the driver before this load, so
    # accelerate sees the real free memory and does not offload part of the model.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    full_model_path = cache_dir / model_path
    if full_model_path.exists():
        model_path = full_model_path
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, cache_dir=cache_dir, device_map=device, dtype=dtype, force_download=False, token=hf_token
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, cache_dir=cache_dir, device_map=dmap, force_download=False, torch_dtype=dtype, token=hf_token
    )

    assert seq_len > 0, f"{model_path}: seq_len must be positive, got {seq_len}"
    tokenizer.model_max_length = seq_len
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        assert tokenizer.bos_token is not None, f"{model_path}: no pad and no bos token"
        tokenizer.pad_token = tokenizer.bos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer
