import json
import logging
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from locus.evaluations.common import compute_wiki_ppl, load_steered_model
from locus.utils.run_state import RunArtifacts

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
os.environ["TOKENIZERS_PARALLELISM"] = "False"


def measure_perplexity_wikipedia(cfg: DictConfig, art: RunArtifacts) -> dict[str, float]:
    """Wikipedia perplexity of the steered model (`cfg.eval.ppl`), written to
    `evaluate_perplexity_wikipedia/perplexity_wikipedia_summary.json`."""
    output_path = Path(cfg.results_dir) / Path(__file__).stem
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(OmegaConf.to_yaml(cfg.eval.ppl))
    model, tokenizer, _ = load_steered_model(cfg, art)
    results = compute_wiki_ppl(model, tokenizer, cfg)
    (output_path / "perplexity_wikipedia_summary.json").write_text(json.dumps(results))
    logger.info(f"Saved perplexity summary to {output_path / 'perplexity_wikipedia_summary.json'}")
    return results
