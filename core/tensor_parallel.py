"""Tensor parallelism primitives and model sharding for Meow."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from core.distributed import tensor_parallel_group


def _sharded_parameter(weight: torch.Tensor) -> nn.Parameter:
    parameter = nn.Parameter(weight.detach().clone())
    parameter._tp_sharded = True
    return parameter


def is_tp_sharded(parameter: nn.Parameter) -> bool:
    return getattr(parameter, "_tp_sharded", False)


class _CopyToTensorParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden):
        return hidden

    @staticmethod
    def backward(ctx, gradient):
        gradient = gradient.contiguous()
        dist.all_reduce(gradient, group=tensor_parallel_group())
        return gradient


class _ReduceFromTensorParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden):
        hidden = hidden.contiguous()
        dist.all_reduce(hidden, group=tensor_parallel_group())
        return hidden

    @staticmethod
    def backward(ctx, gradient):
        return gradient


class ColumnParallelLinear(nn.Module):
    """Linear layer sharded along its output dimension across the TP group."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = _sharded_parameter(weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(_CopyToTensorParallelRegion.apply(hidden), self.weight)


class RowParallelLinear(nn.Module):
    """Linear layer sharded along its input dimension with TP output reduction."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = _sharded_parameter(weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return _ReduceFromTensorParallelRegion.apply(F.linear(hidden, self.weight))


class VocabParallelEmbedding(nn.Module):
    """Token embedding sharded along the vocabulary dimension across TP."""

    def __init__(self, weight: torch.Tensor, vocab_start: int):
        super().__init__()
        self.num_embeddings, self.embedding_dim = weight.shape
        self.vocab_start = vocab_start
        self.vocab_end = vocab_start + self.num_embeddings
        self.weight = _sharded_parameter(weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids < self.vocab_start) | (input_ids >= self.vocab_end)
        local_ids = (input_ids - self.vocab_start).masked_fill(mask, 0)
        output = F.embedding(local_ids, self.weight)
        output = output.masked_fill(mask.unsqueeze(-1), 0.0)
        if torch.is_autocast_enabled(output.device.type):
            output = output.to(torch.get_autocast_dtype(output.device.type))
        return _ReduceFromTensorParallelRegion.apply(output)


def shard_model_for_tp(model: nn.Module, tp_rank: int, tp_size: int) -> None:
    """Shard a CPU-initialized Meow model in place for tensor parallelism."""
    vocab_size = model.token_embedding.num_embeddings
    if vocab_size % tp_size:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be divisible by tensor_parallel_size ({tp_size})"
        )
    vocab_chunk = vocab_size // tp_size
    vocab_start = tp_rank * vocab_chunk
    vocab_end = vocab_start + vocab_chunk
    model.token_embedding = VocabParallelEmbedding(
        model.token_embedding.weight[vocab_start:vocab_end], vocab_start
    )
    model.lm_head.weight = model.token_embedding.weight
    model.lm_head.out_features = vocab_chunk

    for layer in model.layers:
        attention = layer.attention
        if attention.num_heads % tp_size:
            raise ValueError(
                f"num_heads ({attention.num_heads}) must be divisible by "
                f"tensor_parallel_size ({tp_size})"
            )
        local_heads = attention.num_heads // tp_size
        head_start = tp_rank * local_heads
        head_end = head_start + local_heads
        qkv_weight = attention.qkv.weight.reshape(
            3, attention.num_heads, attention.head_dim, -1
        )
        qkv_shard = (
            qkv_weight[:, head_start:head_end, :, :]
            .contiguous()
            .reshape(3 * local_heads * attention.head_dim, -1)
        )
        attention.num_heads = local_heads
        attention.qkv = ColumnParallelLinear(qkv_shard)
        proj_start = head_start * attention.head_dim
        proj_end = head_end * attention.head_dim
        attention.proj = RowParallelLinear(
            attention.proj.weight[:, proj_start:proj_end]
        )

        mlp = layer.mlp
        mlp_hidden = mlp.up.out_features
        if mlp_hidden % tp_size:
            raise ValueError(
                f"mlp_hidden_size ({mlp_hidden}) must be divisible by "
                f"tensor_parallel_size ({tp_size})"
            )
        mlp_chunk = mlp_hidden // tp_size
        mlp_start = tp_rank * mlp_chunk
        mlp_end = mlp_start + mlp_chunk
        mlp.up = ColumnParallelLinear(mlp.up.weight[mlp_start:mlp_end])
        mlp.down = RowParallelLinear(mlp.down.weight[:, mlp_start:mlp_end])
