"""Packed activation responses: one file per extraction pass, rows in a canonical order.

Every extraction pass (`ResponsesManager.compute_responses`) writes a single
`<run>/responses/<type>/packed.pt`::

    {"format": 1,
     "subsets": {subset: {module_spec: {pooling: {"ids": list[str], "responses": Tensor[N, ...]}}}}}

`module_spec` is the hooked module name with its tensor index (`model.layers.3.self_attn.o_proj:0`,
`model.norm:0`), `ids` the integer dataset indices as strings, `responses` the captured dtype.
Rows inside a leaf are in ascending integer id; readers concatenate subsets in the order the
caller lists them, so no fit or score depends on how the filesystem lists files.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
PACKED_NAME = "packed.pt"
LAYER_MODULE_REGEX = r"model\.layers\.(\d+)\..*"
O_PROJ_MODULE_REGEX = r"model\.layers\.(\d+)\.self_attn\.o_proj:0"

_LAYER_IDX = re.compile(r"model\.layers\.(\d+)\.")


def canonical_key(sid: str) -> int:
    return int(sid)


def layer_index(module_spec: str) -> int:
    m = _LAYER_IDX.search(module_spec)
    assert m, f"no layer index in module {module_spec!r}"
    return int(m.group(1))


def atomic_save(obj, path: Path) -> None:
    """`torch.save` to a temp file next to `path`, then `os.replace`: a crashed write never
    leaves a partial file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        os.chmod(tmp, 0o644 & ~_umask())  # mkstemp creates 0600
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _leaf_from_rows(rows: list[tuple[str, torch.Tensor]]) -> dict:
    rows = sorted(rows, key=lambda r: canonical_key(r[0]))
    ids = [r[0] for r in rows]
    assert len(set(ids)) == len(ids), f"duplicate sample ids in leaf: {len(ids) - len(set(ids))}"
    return {"ids": ids, "responses": torch.stack([r[1] for r in rows])}


class PackedSink:
    """In-memory accumulator the save hooks of one extraction pass write into. `flush` sorts
    every leaf into canonical order and writes the packed file, merging into an existing one
    (a leaf captured again replaces the old one)."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str], list[tuple[str, torch.Tensor]]] = defaultdict(list)

    def add(self, subset: str, module_spec: str, pooling: str, sample_id: int, row: torch.Tensor) -> None:
        assert isinstance(sample_id, int), f"sample id must be an int, got {sample_id!r}"
        self._rows[(str(subset), module_spec, pooling)].append((str(sample_id), row.detach().cpu()))

    def __len__(self) -> int:
        return sum(len(v) for v in self._rows.values())

    def flush(self, responses_dir: Path) -> Path:
        path = Path(responses_dir) / PACKED_NAME
        assert self._rows, "flush with no captured rows"
        packed = {"format": FORMAT_VERSION, "subsets": {}}
        if path.exists():
            packed = load_packed_file(path)
            logger.info(f"Merging new captures into existing {path}")
        for (subset, module, pooling), rows in self._rows.items():
            packed["subsets"].setdefault(subset, {}).setdefault(module, {})[pooling] = _leaf_from_rows(rows)
        atomic_save(packed, path)
        n_leaves = sum(len(p) for s in packed["subsets"].values() for p in s.values())
        logger.info(f"Wrote {path}: {len(self)} rows into {len(self._rows)} leaves ({n_leaves} total)")
        self._rows.clear()
        return path


def load_packed_file(path: Path) -> dict:
    packed = torch.load(path, weights_only=False, map_location="cpu")
    assert isinstance(packed, dict) and packed["format"] == FORMAT_VERSION, f"{path}: not a packed responses file"
    return packed


class PackedResponses:
    """Read side of a packed file. Every accessor returns rows in canonical order, subsets
    concatenated in the caller's order."""

    def __init__(self, packed: dict, path: Path | None = None) -> None:
        self._subsets: dict = packed["subsets"]
        self.path = path

    @classmethod
    def load(cls, responses_dir: Path) -> PackedResponses | None:
        path = Path(responses_dir) / PACKED_NAME
        if not path.exists():
            return None
        return cls(load_packed_file(path), path)

    def matching_modules(self, subsets: list[str], module_regex: str, pooling: str) -> list[str]:
        """Module specs matching `module_regex` (fullmatch) that carry `pooling` in EVERY
        listed subset, sorted."""
        pat = re.compile(module_regex)
        common: set[str] | None = None
        for subset in subsets:
            here = {m for m, pools in self._subsets.get(subset, {}).items() if pat.fullmatch(m) and pooling in pools}
            common = here if common is None else common & here
        return sorted(common or [])

    def has(self, subsets: list[str], module_regex: str, pooling: str) -> bool:
        return bool(subsets) and bool(self.matching_modules(subsets, module_regex, pooling))

    def leaf(self, subset: str, module_spec: str, pooling: str) -> dict:
        try:
            return self._subsets[subset][module_spec][pooling]
        except KeyError:
            raise KeyError(f"no rows for subset={subset!r} module={module_spec!r} pooling={pooling!r} in {self.path}") from None

    def rows(
        self, subsets: list[str], module_spec: str, pooling: str, max_per_subset: int = -1
    ) -> tuple[list[str], torch.Tensor, list[str]]:
        """`(ids, responses, subset_of_row)` of the listed subsets, in caller order.
        `max_per_subset > 0` keeps the first that many canonical rows of EACH subset."""
        ids: list[str] = []
        parts: list[torch.Tensor] = []
        owners: list[str] = []
        for subset in subsets:
            leaf = self.leaf(subset, module_spec, pooling)
            n = len(leaf["ids"]) if max_per_subset <= 0 else min(max_per_subset, len(leaf["ids"]))
            ids.extend(leaf["ids"][:n])
            parts.append(leaf["responses"][:n])
            owners.extend([subset] * n)
        return ids, torch.cat(parts), owners

    def rows_by_layer(
        self, subsets: list[str], pooling: str, module_regex: str = O_PROJ_MODULE_REGEX, max_per_subset: int = -1
    ) -> dict[int, tuple[list[str], torch.Tensor, list[str]]]:
        """`rows` of every module matching `module_regex`, keyed by layer index (exactly one
        matching module per layer)."""
        out = {}
        for module in self.matching_modules(subsets, module_regex, pooling):
            layer = layer_index(module)
            assert layer not in out, f"two modules of layer {layer} match {module_regex!r}"
            out[layer] = self.rows(subsets, module, pooling, max_per_subset)
        return out


def packed_has_modules(responses_dir: Path, subsets: list[str], module_regexes: list[str], pooling: str) -> bool:
    """True if the packed file under `responses_dir` holds `pooling` rows of a module matching
    EACH regex in EVERY subset."""
    packed = PackedResponses.load(responses_dir)
    if packed is None:
        return False
    return all(packed.has(subsets, rx, pooling) for rx in module_regexes)


def packed_has_layers(responses_dir: Path, subsets: list[str], pooling: str) -> bool:
    """True if every subset has `pooling` rows of at least one decoder-layer module."""
    return packed_has_modules(responses_dir, subsets, [LAYER_MODULE_REGEX], pooling)
