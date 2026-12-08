"""OmegaConf resolvers of the configs (`${dtype:torch.bfloat16}`). Registered by every entry
point before composing a config."""

import hydra
from omegaconf import OmegaConf


def register() -> None:
    OmegaConf.register_new_resolver(
        name="dtype", resolver=lambda dtype: hydra.utils.get_object(dtype), replace=True
    )
