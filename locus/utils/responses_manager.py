import logging
from pathlib import Path

import torch
from omegaconf import DictConfig
from tqdm import tqdm

from locus.datasets import get_dataloader, get_dataset
from locus.datasets.packed_responses import PackedSink, packed_has_layers
from locus.hooks import PostprocessAndSaveHook
from locus.hooks.postprocess_and_save_hook import pooling_mask
from locus.models.get_model import get_model
from locus.models.model_with_hooks import ModelWithHooks
from locus.utils.path_utils import build_responses_path
from locus.utils.run_state import CaptureSpec

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def extract_responses(cfg: DictConfig, spec: CaptureSpec, *, output_path: str | Path) -> Path:
    """Run one activation-extraction pass and return its responses directory
    (`<output_path>/responses/<spec.response_type>/`). Every stage (EVR, RMS statistics,
    strength, SMH, probes, fit) captures through this function; `spec` says what the pass
    varies against `cfg`."""
    ResponsesManager(cfg, spec, output_path=output_path).compute_responses()
    return build_responses_path(output_path, spec.response_type)


def layer_responses_exist(path: Path, subsets: list[str], pooling_op: str) -> bool:
    """True if the packed file under `path` holds `pooling_op` rows of at least one
    `model.layers.*` module for every subset (not just a `model.norm` capture)."""
    if not packed_has_layers(path, subsets, pooling_op):
        logger.info(f"No packed layer responses (pooling={pooling_op}) for {subsets} under {path}")
        return False
    return True


class ResponsesManager:
    """Loads the model, hooks the requested modules with `PostprocessAndSaveHook` and iterates
    over the fit split, writing the pooled responses of every module as one
    `<output_path>/responses/<type>/packed.pt` (rows in canonical id order)."""

    def __init__(self, cfg: DictConfig, spec: CaptureSpec, output_path: str | Path) -> None:
        self.cfg = cfg
        self.spec = spec
        self.output_path = build_responses_path(output_path, spec.response_type)
        self.pooling_op = str(spec.pooling_op or cfg.capture.pooling_op)
        self.mode = str(spec.mode or cfg.hook.mode)
        assert isinstance(spec.use_inputs, bool), spec
        assert not (spec.use_inputs and self.mode == "per_head"), spec
        self.use_inputs = spec.use_inputs
        self.balanced = bool(cfg.capture.balanced if spec.balanced is None else spec.balanced)
        self.max_batches = cfg.capture.max_batches if spec.max_batches is None else spec.max_batches

        assert cfg.device != "cuda" or torch.cuda.is_available()
        logger.info("Loading model to extract responses.")
        module, self.tokenizer = get_model(device=cfg.device, **cfg.model)
        self.model = ModelWithHooks(module=module, device=cfg.device)
        regexes = list(spec.modules) if spec.modules is not None else list(cfg.model.module_names)
        self.module_names = self.model.find_module_names(self.model.module, regexes)
        self.set_dataloader()

    def set_dataloader(self) -> None:
        """The fit-split dataloader of `cfg.task`."""
        task = self.cfg.task
        train_dataset, collate_fn = get_dataset(
            name=task.dataset,
            datasets_folder=Path(self.cfg.data_dir),
            split="train",
            subsets=list(task.src_subsets + task.dst_subsets),
            tokenizer=self.tokenizer,
            **task.dataset_params,
        )
        self.dataloader = get_dataloader(
            train_dataset,
            batch_size=self.cfg.capture.batch_size,
            num_workers=self.cfg.capture.num_workers,
            collate_fn=collate_fn,
            drop_last=False,
            shuffle=self.cfg.capture.shuffle,
            balanced=self.balanced,
            seed=self.cfg.seed,
        )
        for batch in self.dataloader:
            logger.info(f"Dataloader batch keys: {batch.keys()}")
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    logger.info(f"{key}: shape={value[0].shape}, dtype={value[0].dtype}")
                else:
                    logger.info(f"{key}: {value[0]}")
            break

    def _set_hooks(self, module_names: list[str]) -> None:
        """One saving hook per module, all writing into one sink."""
        self.sink = PackedSink()
        hook_fns = [
            PostprocessAndSaveHook(
                module_name=module_name,
                pooling_op_names=[self.pooling_op],
                sink=self.sink,
                mode=self.mode,
                num_heads=int(self.cfg.model.num_attention_heads),
                use_inputs=self.use_inputs,
            )
            for module_name in module_names
        ]
        self.model.remove_hooks()
        self.model.register_hooks(hook_fns)

    def _log_pooled_tokens(self, batch: dict, n_samples: int = 3) -> None:
        """Log exactly which tokens this capture pools for the first samples of the first
        batch (the mask of `pooling_mask`, decoded) plus the last token."""
        input_ids = batch["input_ids"]
        has_prompt = "prompt_len" in batch
        mask = pooling_mask(batch).bool()
        lines = [
            f"[pooled tokens] capture={self.output_path.name} pooling={self.pooling_op} "
            f"batch={tuple(input_ids.shape)} prompt_len={'yes' if has_prompt else 'no'}"
        ]
        for i in range(min(n_samples, input_ids.shape[0])):
            pooled = input_ids[i][mask[i]].tolist()
            last_tok = int(input_ids[i][-1])
            text = self.tokenizer.decode(pooled)
            lines.append(
                f"  sample id={batch['id'][i]} subset={batch['subset'][i]} "
                f"pooled_tokens={len(pooled)} last_token={last_tok!r}->{self.tokenizer.decode([last_tok])!r} "
                f"text={text[:300]!r}{'...' if len(text) > 300 else ''}"
            )
        logger.info("\n".join(lines))

    def compute_responses(self) -> Path:
        """Iterate over the fit dataloader (at most `max_batches` batches) and write the
        pooled responses of every module into `<output_path>/packed.pt`."""
        self._set_hooks(self.module_names)
        logger.info(f"Computing responses for {len(self.module_names)} modules.")
        logger.debug("\n".join(self.module_names))
        max_batches = (
            len(self.dataloader) if self.max_batches is None else min(len(self.dataloader), int(self.max_batches))
        )
        iloader = iter(self.dataloader)
        for idx in tqdm(range(max_batches), desc="Computing responses"):
            batch = next(iloader)
            if idx == 0:
                self._log_pooled_tokens(batch)
            with torch.no_grad():
                self.model.update_hooks(batch_idx=idx, batch=batch)
                self.model(batch)
        self.sink.flush(self.output_path)
        return self.output_path
