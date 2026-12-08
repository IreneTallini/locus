"""Chat-fit samples (prompt + assistant response) for instruct models.

Format `ff2`, the only one implemented:

* The prompt (user turn plus the assistant generation header) and the full chat text are
  tokenized jointly with `add_special_tokens=False`; the response is everything after the
  prompt tokens, and `prompt_len` leading tokens are masked out of the pooled mean.
* The template's trailing end-of-turn tokens (Mistral `</s>`, Llama `<|eot_id|>`, ...) are
  dropped from the response, so no end token enters the pooled mean.
* `response_max_tokens` crops the response (in response-token space).
* `pool_region="prompt"` returns the prompt tokens only with `prompt_len = 0`.

An over-long sample raises instead of being truncated: the fit never sees a cut response.
"""

import logging

import transformers

logger = logging.getLogger(__name__)

FIT_FORMATS = ("ff2",)
POOL_REGIONS = ("response", "prompt")


def _special_token_ids(tokenizer: transformers.PreTrainedTokenizer) -> set[int]:
    """Registered special ids plus the template-only control tokens that appear in
    `added_tokens_decoder` (Llama's `<|eot_id|>`, Qwen's `<|im_end|>`)."""
    ids = set(int(i) for i in tokenizer.all_special_ids)
    for tid, tok in tokenizer.added_tokens_decoder.items():
        if tok.special:
            ids.add(int(tid))
    return ids


def strip_end_of_turn(tokenizer: transformers.PreTrainedTokenizer, response_ids: list[int]) -> list[int]:
    """Drop the trailing special and whitespace-only tokens of a chat-rendered assistant turn."""
    special = _special_token_ids(tokenizer)
    out = list(response_ids)
    while out and (out[-1] in special or tokenizer.decode([out[-1]]).strip() == ""):
        out.pop()
    return out


def render_chat_fit_texts(tokenizer: transformers.PreTrainedTokenizer, messages: list[dict]) -> tuple[str, str]:
    """`(prompt_text, full_text)` of a conversation ending in an assistant turn, with
    `full_text.startswith(prompt_text)` guaranteed.

    `prompt_text` is the template of the non-assistant turns with `add_generation_prompt`
    (what the evaluators feed the model), `full_text` the same plus the assistant turn. Some
    templates (Mistral v0.3) splice the system prompt into the last user turn only when it is
    the final message; the assistant turn is then rendered from the system-free conversation
    and appended to the system-bearing prompt.
    """
    assert messages and messages[-1]["role"] == "assistant", "last message must be the assistant turn"
    non_assistant = [m for m in messages if m["role"] != "assistant"]
    prompt_text = tokenizer.apply_chat_template(non_assistant, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        nosys = [m for m in messages if m["role"] != "system"]
        p2 = tokenizer.apply_chat_template(
            [m for m in nosys if m["role"] != "assistant"], tokenize=False, add_generation_prompt=True
        )
        f2 = tokenizer.apply_chat_template(nosys, tokenize=False, add_generation_prompt=False)
        assert f2.startswith(p2), (
            f"chat template of {tokenizer.name_or_path} does not render the prompt as a prefix of the conversation"
        )
        full_text = prompt_text + f2[len(p2):]
    return prompt_text, full_text


def build_fit_sample(
    tokenizer: transformers.PreTrainedTokenizer,
    prompt_text: str,
    full_text: str,
    *,
    sample_id,
    response_max_tokens: int | None = None,
    pool_region: str = "response",
    fit_format: str = "ff2",
) -> tuple[dict, int]:
    """One chat-fit sample: `({"input_ids", "attention_mask"}, prompt_len)`.

    Raises ValueError on an over-long sample, an empty response, or a tokenizer that merges
    tokens across the prompt / response boundary (the response text must then be fixed
    upstream; there is no fallback)."""
    assert fit_format in FIT_FORMATS, f"unknown fit_format {fit_format!r} (known: {FIT_FORMATS})"
    assert pool_region in POOL_REGIONS, f"unknown pool_region {pool_region!r} (known: {POOL_REGIONS})"
    assert response_max_tokens is None or int(response_max_tokens) > 0, response_max_tokens
    max_len = int(tokenizer.model_max_length)

    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    assert len(prompt_ids) > 0, f"fit sample {sample_id}: empty prompt"
    if pool_region == "prompt":
        if len(prompt_ids) > max_len:
            raise ValueError(f"fit sample {sample_id}: prompt is {len(prompt_ids)} tokens > seq_len {max_len}")
        return {"input_ids": prompt_ids, "attention_mask": [1] * len(prompt_ids)}, 0

    assert full_text.startswith(prompt_text), f"fit sample {sample_id}: render both texts with render_chat_fit_texts()"
    full_ids = list(tokenizer(full_text, add_special_tokens=False)["input_ids"])
    n_p = len(prompt_ids)
    if full_ids[:n_p] != prompt_ids:
        raise ValueError(
            f"fit sample {sample_id}: the prompt tokens are not a prefix of the joint tokenization "
            f"(tokenizer={tokenizer.name_or_path}); the response starts with {full_text[len(prompt_text):][:20]!r}"
        )
    resp = strip_end_of_turn(tokenizer, full_ids[n_p:])
    if not resp:
        raise ValueError(f"fit sample {sample_id} has no response tokens after removing the end-of-turn")
    if response_max_tokens is not None:
        resp = resp[: int(response_max_tokens)]
    ids = prompt_ids + resp
    if len(ids) > max_len:
        raise ValueError(
            f"fit sample {sample_id} is {len(ids)} tokens (prompt {n_p}, response {len(resp)}) > seq_len "
            f"{max_len}. Raise model.seq_len or lower response_max_tokens."
        )
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}, n_p
