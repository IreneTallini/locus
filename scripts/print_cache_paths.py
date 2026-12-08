"""Print the $DATA_DIR cache paths a pipeline run with the given Hydra overrides uses, so the
launchers never re-implement the cache hashes in bash:

    DATA_DIR=locus-data python scripts/print_cache_paths.py model=... task=... hook.mode=per_head
    -> {"word_list": ..., "evr": ..., "rms": ..., "probe_last": ..., "smh": ...}
"""

import importlib.util
import json
import os
import sys

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# cache_paths.py on its own: importing the `locus.utils` package would load torch.
_spec = importlib.util.spec_from_file_location(
    "cache_paths", os.path.join(os.path.dirname(__file__), "..", "locus", "utils", "cache_paths.py")
)
cache_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cache_paths)

OmegaConf.register_new_resolver(name="dtype", resolver=lambda dtype: hydra.utils.get_object(dtype), replace=True)


def main(overrides: list[str]) -> None:
    assert "DATA_DIR" in os.environ, "set DATA_DIR"
    os.environ.setdefault("OUTPUT_DIR", "/tmp")
    config_dir = os.path.join(os.path.dirname(__file__), "..", "locus", "configs")
    with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base="1.3"):
        cfg = compose(config_name="text_generation", overrides=overrides)
    word_list = cache_paths.resolve_word_list(cfg)
    assert word_list.exists(), f"word list not found: {word_list}"
    paths = {
        "word_list": word_list,
        "evr": cache_paths.evr_scores_path(cfg),
        "rms": cache_paths.rms_stats_path(cfg),
        "probe_last": cache_paths.probe_scores_path(cfg, "last"),
        "smh": cache_paths.smh_scores_path(cfg),
    }
    print(json.dumps({k: str(v) for k, v in paths.items()}))


if __name__ == "__main__":
    main(sys.argv[1:])
