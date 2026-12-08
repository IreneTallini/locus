import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from locus.datasets.labels import label_src_dst_subsets
from locus.datasets.packed_responses import PackedResponses, packed_has_modules
from locus.hooks.factory import build_hook
from locus.utils.method_schema import subspace_fit_enabled
from locus.utils.path_utils import build_interventions_path, build_responses_path
from locus.utils.per_head_utils import (
    apply_per_head_subspace_decomposition,
    apply_subspace_decomposition,
    extract_layer_idx,
    load_preln_responses,
)
from locus.utils.responses_manager import extract_responses, layer_responses_exist
from locus.utils.run_state import CaptureSpec, RunArtifacts
from locus.utils.utils import spec_regex

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class AtonceEstimator:
    """Fit every hooked module from one activation-extraction pass over the fit corpus:
    `fit` writes the pooled responses under `<results_dir>/responses/steering/`, then fits one
    hook per module from them and saves `<results_dir>/interventions/<module>.statedict`.

    `cfg` is the root run config; `art` the artifacts `pipeline.main` resolved (the scores file
    the hooks select on, the RMS statistics of the subspace projection).
    """

    def __init__(self, cfg: DictConfig, art: RunArtifacts):
        self.cfg = cfg
        self.art = art
        self.results_dir = cfg.results_dir
        self.output_path = build_interventions_path(self.results_dir)
        self._fit_cache: dict = {}

    @property
    def subsets(self) -> list[str]:
        return list(self.cfg.task.src_subsets) + list(self.cfg.task.dst_subsets)

    @property
    def pooling_op(self) -> str:
        return str(self.cfg.capture.pooling_op)

    def _learn_intervention(self, module_name: str):
        """Fit and save the hook of one module from the packed steering responses."""
        ids, x, owners = self.packed.rows(self.subsets, module_name, self.pooling_op)
        data_subset = label_src_dst_subsets(
            {"responses": x.float().numpy(), "id": np.asarray(ids), "subset": np.asarray(owners)},
            src_subset=self.cfg.task.src_subsets,
            dst_subset=self.cfg.task.dst_subsets,
            balanced=True,
            seed=self.cfg.seed,
        )
        z = torch.tensor(data_subset["responses"])
        y = torch.tensor(data_subset["label"]).to(torch.bool)
        if subspace_fit_enabled(self.cfg):
            z = self._project_onto_subspace(z, data_subset, module_name)
        hook = build_hook(self.cfg, self.art, module_name)
        hook.fit(responses=z, labels=y)
        self.output_path.mkdir(exist_ok=True, parents=True)
        hook.save_state_dict(state_path=self.output_path / (module_name + ".statedict"))
        logger.info(f"Saved intervention for module {module_name} to {self.output_path / (module_name + '.statedict')}")

    def _cached(self, name: str, load):
        """Artifacts shared by every module's fit (RMS statistics, pre-norm map), loaded once."""
        if name not in self._fit_cache:
            self._fit_cache[name] = load()
            logger.info(f"Loaded {name}")
        return self._fit_cache[name]

    def _project_onto_subspace(self, z: torch.Tensor, data_subset: dict, module_name: str) -> torch.Tensor:
        """SOMP projection of the fit responses onto the property-aligned subspace
        (`method.subspace_fit.n_atoms` atoms). per_head: the head-level dictionaries of the
        RMS statistics; layerwise: the unembedding dictionary with the per-sample RMS of the
        final-norm inputs. Same shape as `z`."""
        rms_stats_path = self.art.rms_stats_path
        assert rms_stats_path is not None, "RunArtifacts.rms_stats_path must be set for subspace_fit"
        rms_stats = self._cached("rms_stats", lambda: torch.load(rms_stats_path, weights_only=False))
        k = int(self.cfg.method.subspace_fit.n_atoms)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"subspace projection: {k} atoms, hook.mode={self.cfg.hook.mode}, responses {tuple(z.shape)}")

        if self.cfg.hook.mode == "per_head":
            effective_dicts = rms_stats["effective_dicts"]  # (L, H, V, head_dim)
            num_heads, head_dim = rms_stats["num_heads"], rms_stats["head_dim"]
            layer_idx = extract_layer_idx(module_name)
            assert z.shape[1] == num_heads * head_dim, (z.shape, num_heads, head_dim)
            z_proj, fit_atoms = apply_per_head_subspace_decomposition(
                responses=z, effective_dict=effective_dicts[layer_idx], num_heads=num_heads, head_dim=head_dim,
                k=k, device=device, return_atoms=True,
            )
            self._log_fit_subspace_atoms(module_name, layer_idx, fit_atoms, rms_stats, rms_stats_path)
        else:
            dictionary = F.normalize(rms_stats["unembedding_filtered"].float(), dim=-1)
            preln_responses_path = build_responses_path(self.results_dir, "rms")
            subsets, pooling_op = self.subsets, self.pooling_op
            preln_map = self._cached("preln_map", lambda: load_preln_responses(preln_responses_path, subsets, pooling_op))
            preln = torch.stack([preln_map[sid] for sid in data_subset["id"]])
            z_proj = apply_subspace_decomposition(
                responses=z, preln_responses=preln, gamma=rms_stats["gamma"], dictionary=dictionary, k=k, device=device
            )
        assert z_proj.shape == z.shape, (z_proj.shape, z.shape)
        return z_proj

    def _log_fit_subspace_atoms(self, module_name, layer_idx, fit_atoms, rms_stats, rms_stats_path) -> None:
        """Record the atoms SOMP selected for each head of this module in
        `<interventions>/fit_subspace_atoms.json` (diagnostic; nothing reads it back)."""
        word_indices = rms_stats["word_indices"]
        words = json.loads(Path(rms_stats_path).with_suffix(".words.json").read_text())
        heads = {
            str(h): [{"idx": a, "token_id": int(word_indices[a]), "word": words[a]} for a in atoms]
            for h, atoms in enumerate(fit_atoms)
        }
        out = self.output_path / "fit_subspace_atoms.json"
        data = json.loads(out.read_text()) if out.exists() else {}
        data[module_name] = {"layer": int(layer_idx), "heads": heads}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1, ensure_ascii=False))

    def _ensure_rms_responses(self) -> None:
        """The final-norm inputs of the fit samples, needed by the layerwise projection."""
        if not (subspace_fit_enabled(self.cfg) and self.cfg.hook.mode == "layerwise"):
            return
        rms_responses_path = build_responses_path(self.results_dir, "rms")
        if packed_has_modules(rms_responses_path, self.subsets, [r"model\.norm:0"], self.pooling_op):
            logger.info(f"RMS responses already exist at {rms_responses_path}")
            return
        extract_responses(
            self.cfg,
            CaptureSpec("rms", modules=["model.norm"], balanced=False, use_inputs=True, mode="layerwise"),
            output_path=self.results_dir,
        )

    def fit(self) -> None:
        """Capture the steering responses (reused if present) and fit every hooked module."""
        subsets, pooling_op = self.subsets, self.pooling_op
        responses_path = build_responses_path(self.results_dir, "steering")
        if layer_responses_exist(responses_path, subsets, pooling_op):
            logger.info(f"Reusing steering responses at {responses_path}")
        else:
            responses_path = extract_responses(self.cfg, CaptureSpec("steering"), output_path=self.results_dir)
        self._ensure_rms_responses()
        self.packed = PackedResponses.load(responses_path)
        assert self.packed is not None, f"no packed responses under {responses_path}"
        module_names: list[str] = []
        for pattern in self.cfg.model.module_names:
            for m in self.packed.matching_modules(subsets, spec_regex(pattern), pooling_op):
                if m not in module_names:
                    module_names.append(m)
        assert module_names, f"no module of {responses_path} matches {list(self.cfg.model.module_names)}"
        for module_name in module_names:
            self._learn_intervention(module_name=module_name)
