import logging
import os

from omegaconf import DictConfig, OmegaConf

from locus.estimators.intervention_estimator import AtonceEstimator
from locus.utils import utils
from locus.utils.run_state import RunArtifacts

os.environ["TOKENIZERS_PARALLELISM"] = "False"

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def learn_intervention(cfg: DictConfig, art: RunArtifacts) -> AtonceEstimator:
    """Fit the interventions of `cfg` (scores / RMS statistics in `art`)."""
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg, resolve=False)}")
    utils.seed_all(cfg.seed)
    estimator = AtonceEstimator(cfg, art)
    estimator.fit()
    return estimator
