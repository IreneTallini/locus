from collections import defaultdict

import torch
import transformers


class DictCollatorWithPadding(transformers.DataCollatorWithPadding):
    """Pad `input_ids` / `attention_mask` into a batch (Hugging Face padding); every other
    field is collected into a list."""

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, return_tensors: str = "pt", pad_to_multiple_of: int = 2, **kwargs):
        super().__init__(tokenizer=tokenizer, return_tensors=return_tensors, pad_to_multiple_of=pad_to_multiple_of, **kwargs)
        self.tensor_set = {"input_ids", "attention_mask"}

    def __call__(self, batch: list) -> dict[str, torch.Tensor | list]:
        ret = defaultdict(list)
        tensors = []
        meta_set = set(batch[0].keys()) - self.tensor_set
        for sample in batch:
            tensors.append({k: sample[k] for k in self.tensor_set})
            for k in meta_set:
                ret[k].append(sample[k])
        ret.update(transformers.DataCollatorWithPadding.__call__(self, tensors))
        return ret
