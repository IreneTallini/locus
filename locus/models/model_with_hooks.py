import logging
import re
from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.hooks import RemovableHandle

from locus.hooks import InterventionHook
from locus.hooks.responses_hook import ResponsesHook
from locus.utils.utils import is_module_name_in_regex, spec_regex, split_module_spec

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

HookType = InterventionHook | ResponsesHook
HookList = list[HookType] | None


class ModelWithHooks:
    """A causal LM with forward hooks (capture or steering) on named sub-modules."""

    def __init__(self, module: torch.nn.Module, hooks: HookList = None, device: str = None) -> None:
        self.hooks: HookList = hooks if hooks is not None else []
        self.module = module
        self._forward_hook_handles: list[RemovableHandle] = []
        self.device = device

    @staticmethod
    def find_module_names(model: torch.nn.Module, regex_list: list[str]) -> list[str]:
        """Module specs of `model` matching any regex (`is_module_name_in_regex`), in
        `named_modules` order."""
        names = []
        for module_name, _ in model.named_modules():
            if module_name == "":
                continue
            for match in is_module_name_in_regex(module_name, regex_list):
                if match not in names:
                    names.append(match)
        return names

    def find_module_state_paths(self, path: Path, regex_list: list[str]) -> list[Path]:
        """`*.statedict` files under `path` whose stem matches a regex; every one must name a
        module of the model."""
        patterns = [spec_regex(p) for p in regex_list]
        ret = [p for p in Path(path).glob("*.statedict") if any(re.fullmatch(pat, p.stem) for pat in patterns)]
        module_bases = {split_module_spec(m)[0] for m in self.find_module_names(self.module, regex_list)}
        for state_path in ret:
            assert split_module_spec(state_path.stem)[0] in module_bases, f"{state_path} names no module of the model"
        logger.info(f"Found {len(ret)} state dicts in {path}")
        return ret

    def register_hooks(self, hooks=None):
        """Register the forward hooks (`hooks`, or the ones given at construction) on their
        modules."""
        if hooks is not None:
            assert len(self.hooks) == 0, "Hooks already registered"
            self.hooks = hooks
        logger.info(f"Registering {len(self.hooks)} hooks.")
        self._forward_hook_handles = []
        module_dict = dict(self.module.named_modules())
        for hook in self.hooks:
            base_module_name = split_module_spec(hook.module_name)[0]
            if base_module_name in module_dict:
                self._forward_hook_handles.append(module_dict[base_module_name].register_forward_hook(hook))

    def remove_hooks(self):
        logger.info(f"Removing {len(self.hooks)} hooks.")
        for h in self._forward_hook_handles:
            h.remove()
        self._forward_hook_handles = []
        self.hooks = []

    def load_hooks_from_folder(
        self, folder: Path, module_names: list[str], make_hook: Callable[[str], InterventionHook]
    ) -> HookList:
        """One hook per `<folder>/<module>.statedict` matching `module_names`
        (`make_hook(module_name)`, see `locus.hooks.factory.build_hook`), state loaded."""
        assert len(self.hooks) == 0, "Trying to overwrite existing hooks!"
        state_paths = self.find_module_state_paths(path=Path(folder), regex_list=module_names)
        self.hooks = []
        for state_path in state_paths:
            hook = make_hook(str(Path(state_path).stem))
            hook.from_state_path(state_path)
            self.hooks.append(hook)
        logger.info(f"Loaded {len(state_paths)}/{len(list(Path(folder).glob('*.statedict')))} hooks from {folder}")
        assert len(self.hooks) > 0, f"No hooks loaded from {folder}!"
        return self.hooks

    def update_hooks(self, *args, **kwargs):
        assert len(self.hooks) > 0
        for hook in self.hooks:
            hook.update(*args, **kwargs)

    def __call__(self, batch):
        """Forward `input_ids` / `attention_mask` of `batch` through the model."""
        return self.module(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=batch["attention_mask"].to(self.device),
        )
