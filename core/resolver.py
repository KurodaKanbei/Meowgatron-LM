"""Resolve YAML into the small set of configuration objects used by Meow."""

from dataclasses import asdict, replace
from pathlib import Path

from omegaconf import OmegaConf

from core.config import ExperimentConfig

OmegaConf.register_resolver("meow.mul", lambda left, right: left * right)


def load_config(path: str | Path, overrides=()) -> ExperimentConfig:
    path = Path(path).expanduser().resolve()
    merged = OmegaConf.merge(
        OmegaConf.structured(ExperimentConfig),
        OmegaConf.load(path),
        OmegaConf.from_dotlist(list(overrides)),
    )
    config = OmegaConf.to_object(merged)
    if config.training.recompute not in ("none", "full", "selective"):
        raise ValueError("training.recompute must be none, full or selective")
    if set(config.training.recompute_modules) - {"attention", "norm", "mlp_act", "mlp"}:
        raise ValueError(
            "training.recompute_modules supports attention, norm, mlp_act and mlp"
        )

    def absolute_path(value):
        return str((path.parent / Path(value).expanduser()).resolve())

    return replace(
        config,
        data=replace(config.data, root=absolute_path(config.data.root)),
        output_root=absolute_path(config.output_root),
        checkpoint=replace(
            config.checkpoint,
            resume=(
                absolute_path(config.checkpoint.resume)
                if config.checkpoint.resume is not None
                else None
            ),
        ),
    )


def config_to_yaml(config: ExperimentConfig) -> str:
    return OmegaConf.to_yaml(OmegaConf.create(asdict(config)))
