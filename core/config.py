"""Model, data, training and parallel configuration."""

from dataclasses import dataclass, field

from omegaconf import MISSING


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50_257
    hidden_size: int = 128
    num_heads: int = 4
    head_dim: int = MISSING
    mlp_hidden_size: int = 512
    max_seq_len: int = 128
    num_layers: int = 1


@dataclass(frozen=True)
class TrainConfig:
    max_steps: int | None = 100
    precision: str = "fp32"
    log_interval: int = 10
    max_grad_norm: float = 1.0
    recompute: str = "none"
    recompute_modules: list[str] = field(
        default_factory=lambda: ["attention", "mlp_act"]
    )


@dataclass(frozen=True)
class DistributedConfig:
    data_parallel_size: int = 1
    pipeline_layout: list[int] = field(default_factory=lambda: [1])
    virtual_pipeline_size: int = 1
    tensor_parallel_size: int = 1
    overlap_p2p: bool = False
    vocab_parallel: bool = False


@dataclass(frozen=True)
class CheckpointConfig:
    interval: int | None = None
    resume: str | None = None


@dataclass(frozen=True)
class DataConfig:
    root: str = "../data"
    prefix: str = "fineweb-edu-10bt/tokens"
    micro_batch_size: int = 4
    global_batch_size: int = 4
    num_workers: int = 0


@dataclass(frozen=True)
class OptimizerConfig:
    lr: float = 0.0003
    weight_decay: float = 0.0


@dataclass(frozen=True)
class TensorBoardConfig:
    enabled: bool = True
    flush_secs: int = 10


@dataclass(frozen=True)
class ExperimentConfig:
    device: str = "npu:0"
    seed: int = 42
    output_root: str = "../runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    tensorboard: TensorBoardConfig = field(default_factory=TensorBoardConfig)
