"""MMLU of the steered model through lm-evaluation-harness (`cfg.eval.mmlu`)."""

import logging
import pickle
from pathlib import Path

import torch
from lm_eval import evaluator
from lm_eval.models import huggingface as lm_eval_hf
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from omegaconf import DictConfig

from locus.evaluations.common import load_steered_model
from locus.utils.run_state import RunArtifacts

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class SteeredHFLM(HFLM):
    """HFLM whose forward passes tell the steering hooks where each row ends.

    lm-eval scores log-likelihoods on RIGHT-padded batches without an attention mask, while
    `hook.position: last` edits column -1 of the tensor the hook sees. `pad_and_concat` is the
    one place that sees the unpadded rows: it is wrapped to record their lengths, and
    `_model_call` hands `length - 1` per row to the hooks (the last context token, whose logits
    score the continuation). The batch-size probe (all-ones rows, no padding) gets the full
    length of every row. The hooks refuse a forward without indices, so a code path that
    bypasses `pad_and_concat` raises.
    """

    def __init__(self, *args, hooks, **kwargs):
        super().__init__(*args, **kwargs)
        self._steer_hooks = hooks
        self._row_lengths: list[int] | None = None
        assert lm_eval_hf.pad_and_concat.__module__ == "lm_eval.models.utils", lm_eval_hf.pad_and_concat
        self._orig_pad_and_concat = lm_eval_hf.pad_and_concat
        lm_eval_hf.pad_and_concat = self._pad_and_concat
        for h in self._steer_hooks:
            h.require_last_index = True

    def close(self) -> None:
        lm_eval_hf.pad_and_concat = self._orig_pad_and_concat
        for h in self._steer_hooks:
            h.require_last_index = False
            h.last_index = None

    def _pad_and_concat(self, max_length, tensors, padding_side="right"):
        assert padding_side == "right", padding_side
        assert self._row_lengths is None, "pad_and_concat called twice before _model_call"
        self._row_lengths = [int(t.shape[0]) for t in tensors]
        assert max(self._row_lengths) == int(max_length), (self._row_lengths, max_length)
        return self._orig_pad_and_concat(max_length, tensors, padding_side=padding_side)

    def _model_call(self, inps, attn_mask=None, labels=None):
        assert attn_mask is None and labels is None, "causal backend only"
        batch, length = inps.shape
        if self._row_lengths is None:
            assert bool((inps == 1).all()), "forward without pad_and_concat that is not the batch-size probe"
            lengths = [length] * batch
        else:
            lengths = self._row_lengths
            self._row_lengths = None
            assert len(lengths) == batch and max(lengths) == length, (lengths, inps.shape)
        last = torch.tensor(lengths, device=inps.device) - 1
        for h in self._steer_hooks:
            h.last_index = last
        try:
            return super()._model_call(inps)
        finally:
            for h in self._steer_hooks:
                h.last_index = None


def evaluate(cfg: DictConfig, art: RunArtifacts) -> dict:
    """Run the harness on `cfg.eval.mmlu.tasks` with the steered model (`fast`: 2 items per
    task, 2 bootstrap iterations)."""
    eval_cfg = cfg.eval.mmlu
    model, tokenizer, model_with_hooks = load_steered_model(cfg, art, with_device=False)
    model_with_hooks({
        "input_ids": torch.ones(1, 1, device=model.device, dtype=torch.long),
        "attention_mask": torch.ones(1, 1, device=model.device, dtype=torch.long),
    })
    assert str(cfg.hook.position) == "last", cfg.hook.position
    # batch_size must be set on the LM instance: simple_evaluate ignores its own argument when
    # an instance is passed.
    lm = SteeredHFLM(model, tokenizer=tokenizer, batch_size=eval_cfg.batch_size, hooks=model_with_hooks.hooks)
    tasks = list(eval_cfg.tasks)
    logger.info(f"lm-eval simple_evaluate: tasks={tasks} num_fewshot={eval_cfg.num_fewshot}")
    try:
        results = evaluator.simple_evaluate(
            lm,
            tasks=tasks,
            num_fewshot=eval_cfg.num_fewshot,
            limit=2 if cfg.fast else eval_cfg.limit,
            bootstrap_iters=2 if cfg.fast else eval_cfg.bootstrap_iters,
            random_seed=eval_cfg.rs,
            numpy_random_seed=eval_cfg.nrs,
            torch_random_seed=eval_cfg.trs,
            device=cfg.device,
            batch_size=eval_cfg.batch_size,
            cache_requests=True,
        )
    finally:
        lm.close()
    return results


def run_eleuther_eval(cfg: DictConfig, art: RunArtifacts) -> None:
    """Write the harness results, per-item samples included, to
    `evaluate_eleuther/<eval.mmlu.output_name>.pkl` (scripts/run_classify.py splits the items
    into validation / test from them)."""
    eval_cfg = cfg.eval.mmlu
    results = evaluate(cfg, art)
    output_path = Path(cfg.results_dir) / Path(__file__).stem
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / f"{eval_cfg.output_name}.pkl"
    with out_file.open("wb") as fp:
        pickle.dump(results, fp)
    logger.info(f"Saved eleuther eval results to {out_file}")
    results.pop("samples")
    logger.info(f"{cfg.model.model_path}, limit: {eval_cfg.limit}, num_fewshot: {eval_cfg.num_fewshot}")
    logger.info(make_table(results))
    if "groups" in results:
        logger.info(make_table(results, "groups"))
