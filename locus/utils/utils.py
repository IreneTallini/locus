import logging
import re

import numpy as np
import torch

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def seed_all(seed=42):
    """Seed torch (CPU and CUDA) and numpy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def split_module_spec(name: str) -> tuple[str, int | None]:
    """Split a module spec into (base module name, tensor index).

    A module name may carry a `:N` suffix selecting the N-th tensor of the module's input /
    output tuple (`model.layers.3.self_attn.o_proj:0`). The suffix is part of the name
    everywhere (statedict filenames, packed responses, regexes) and this is the only parser:
    `"foo.bar:1" -> ("foo.bar", 1)`, `"foo.bar" -> ("foo.bar", None)`.
    """
    m = re.fullmatch(r"(.*?)(?::([0-9]+))?", name)
    base, idx = m.group(1), m.group(2)
    return base, (int(idx) if idx is not None else None)


def join_module_spec(base: str, idx: int | None) -> str:
    """Inverse of `split_module_spec`."""
    return base if idx is None else f"{base}:{idx}"


def spec_regex(pattern: str) -> str:
    """Widen a regex on base module names so it also matches any `:N` suffix; a pattern that
    already pins an index is returned unchanged."""
    return pattern if split_module_spec(pattern)[1] is not None else f"{pattern}(:[0-9]+)?"


def is_module_name_in_regex(module_name: str, regex_list: list[str]) -> list[str]:
    """Module specs (name plus tensor index) that `module_name` yields under the regexes.

    Base names are regex-matched; the `:N` index must agree when both sides carry one and is
    taken from whichever side has it:

        module_name="foo.bar",   regex=".*bar"   -> ["foo.bar"]
        module_name="foo.bar",   regex=".*bar:0" -> ["foo.bar:0"]
        module_name="foo.bar:1", regex=".*bar"   -> ["foo.bar:1"]
        module_name="foo.bar:0", regex=".*bar:1" -> []
    """
    name_base, name_idx = split_module_spec(module_name)
    ret = []
    for regex in regex_list:
        pat_base, pat_idx = split_module_spec(regex)
        if name_idx is not None and pat_idx is not None and name_idx != pat_idx:
            continue
        if re.fullmatch(pat_base, name_base) is not None:
            ret.append(join_module_spec(name_base, name_idx if name_idx is not None else pat_idx))
    return list(dict.fromkeys(ret))


def get_device(as_str: bool = False) -> torch.device:
    """cuda > mps > cpu."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    return device if as_str else torch.device(device)
