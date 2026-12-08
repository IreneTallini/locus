import numpy as np
import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer


@torch.no_grad()
def perplexity_batch(
    sentences: list[str],
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: str,
    max_context_length: int | None = 128,
    max_generation_length: int | None = 50,
    autoregressive: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(summed token NLL, number of scored tokens) per sentence."""
    fn = _autoregressive_perplexity_batch if autoregressive else _parallel_perplexity_batch
    return fn(
        sentences=sentences,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_context_length=max_context_length,
        max_generation_length=max_generation_length,
    )


@torch.no_grad()
def _autoregressive_perplexity_batch(
    sentences: list[str],
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: str,
    max_context_length: int | None = 128,
    max_generation_length: int | None = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One forward pass per predicted token: the hook steers the last position of every
    prefix, as it does during generation."""
    truncation = max_context_length is not None
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    tok = tokenizer(
        text=sentences,
        return_tensors="pt",
        truncation=truncation,
        padding=truncation,
        max_length=max_generation_length,
        add_special_tokens=True,
    ).to(device)
    tokenizer.padding_side = padding_side

    offset = 1
    input_ids = tok["input_ids"]
    attention_mask = tok["attention_mask"]
    lengths = attention_mask.sum(-1)
    nll_sum = torch.zeros(attention_mask.shape[0], device=device, dtype=torch.float32)
    n_tokens = torch.zeros_like(nll_sum)
    for ctx_len in range(1, lengths.max() - 1):
        mask = ctx_len < lengths - 1
        _input_ids = input_ids[mask][:, : (offset + ctx_len)]
        _attention_mask = attention_mask[mask][:, : (offset + ctx_len)]
        logits = model(input_ids=_input_ids, attention_mask=_attention_mask).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, -1],
            input_ids[mask][:, (offset + ctx_len)].reshape(-1),
            reduction="none",
        )
        nll_sum[mask] += loss
        n_tokens[mask] += 1
    return nll_sum, n_tokens


@torch.no_grad()
def _parallel_perplexity_batch(
    sentences: list[str],
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: str,
    max_context_length: int | None = 128,
    max_generation_length: int | None = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One teacher-forced forward pass per batch."""
    truncation = max_context_length is not None
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    tok = tokenizer(
        text=sentences,
        return_tensors="pt",
        truncation=truncation,
        padding=True,
        add_special_tokens=True,
        max_length=max_generation_length,
    ).to(device)
    tokenizer.padding_side = padding_side
    logits = model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        tok["input_ids"][:, 1:].reshape(-1),
        reduction="none",
    )
    nll_sum = (tok["attention_mask"][:, 1:] * loss.view(logits.shape[0], -1)).sum(-1)
    n_tokens = tok["attention_mask"][:, 1:].sum(-1)
    return nll_sum, n_tokens


def measure_perplexity(
    continuations: torch.utils.data.DataLoader | list[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    device: str = None,
    batch_size: int | None = 128,
    autoregressive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-passage summed token NLL and scored-token count of `continuations` (float64 arrays)."""
    nll, ntok = [], []
    if isinstance(continuations, list):
        continuations = torch.utils.data.DataLoader(
            dataset=continuations, batch_size=batch_size, shuffle=False, num_workers=0
        )
    for c in tqdm(continuations):
        nll_batch, ntok_batch = perplexity_batch(
            sentences=c, model=model, tokenizer=tokenizer, device=device, autoregressive=autoregressive
        )
        nll.append(nll_batch)
        ntok.append(ntok_batch)

    def _np(xs):
        return torch.cat(xs).detach().to(device=torch.device("cpu"), dtype=torch.float64).numpy()

    return _np(nll), _np(ntok)


def pooled_perplexity(nll_sum: np.ndarray, n_tokens: np.ndarray) -> float:
    """Corpus-level PPL exp(sum NLL / sum tokens) over every scored token."""
    assert nll_sum.shape == n_tokens.shape and nll_sum.ndim == 1, (nll_sum.shape, n_tokens.shape)
    total = float(n_tokens.sum())
    assert total > 0, "no scored token"
    return float(np.exp(nll_sum.sum() / total))
