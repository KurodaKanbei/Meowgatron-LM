"""Data, pipeline and tensor parallel groups plus fixed gradient buckets."""

import os
from contextlib import contextmanager
from functools import partial

import torch
import torch.distributed as dist
from torch import nn

from core.device import setup_device

_data_parallel_group = None
_pipeline_group = None
_tensor_parallel_group = None
_model_parallel_group = None
_embedding_group = None
_vocab_group = None
_vocab_ranks = []
_vocab_weight_groups = []
_pipeline_ranks = []
_pipeline_size = 1
_tensor_parallel_size = 1


class GradientBucket:
    def __init__(self, parameters):
        self.parameters = parameters
        self.buffer = torch.zeros(
            sum(parameter.numel() for parameter in parameters),
            dtype=torch.float32,
            device=parameters[0].device,
        )
        offset = 0
        for parameter in parameters:
            parameter.grad = self.buffer[offset : offset + parameter.numel()].view_as(
                parameter
            )
            offset += parameter.numel()
        self.ready = 0
        self.work = None


class DataParallel(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.dp_size = data_parallel_size()
        self.sync_gradients = True
        self.next_bucket = 0
        self.buckets = []
        src = rank() % model_parallel_size()
        for parameter in module.parameters():
            dist.broadcast(parameter.detach(), src=src, group=data_parallel_group())

        parameters = []
        numel = 0
        # Meow's backward reaches the last layers first and tied embedding last.
        for parameter in reversed(list(module.parameters())):
            parameters.append(parameter)
            numel += parameter.numel()
            if numel * 4 >= 25 * 1024 * 1024:
                self.buckets.append(GradientBucket(parameters))
                parameters = []
                numel = 0
        if parameters:
            self.buckets.append(GradientBucket(parameters))
        for bucket in self.buckets:
            for parameter in bucket.parameters:
                parameter.register_post_accumulate_grad_hook(
                    partial(self._gradient_ready, bucket=bucket)
                )

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def zero_grad_buffer(self):
        for bucket in self.buckets:
            bucket.buffer.zero_()
            bucket.ready = 0
            bucket.work = None
        self.next_bucket = 0

    @contextmanager
    def no_sync(self):
        self.sync_gradients = False
        try:
            yield
        finally:
            self.sync_gradients = True

    def _gradient_ready(self, parameter, bucket):
        if not self.sync_gradients:
            return
        bucket.ready += 1
        # All ranks issue collectives in the same bucket order.
        while self.next_bucket < len(self.buckets):
            bucket = self.buckets[self.next_bucket]
            if bucket.ready != len(bucket.parameters):
                break
            bucket.buffer.div_(self.dp_size)
            bucket.work = dist.all_reduce(
                bucket.buffer, group=data_parallel_group(), async_op=True
            )
            self.next_bucket += 1

    def finish_grad_sync(self):
        for bucket in self.buckets:
            bucket.work.wait()


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def tensor_parallel_group():
    return _tensor_parallel_group


def tensor_parallel_size():
    return _tensor_parallel_size


def tensor_parallel_rank():
    return rank() % _tensor_parallel_size


def model_parallel_group():
    return _model_parallel_group


def model_parallel_size():
    return _pipeline_size * _tensor_parallel_size


def data_parallel_group():
    return _data_parallel_group


def data_parallel_size():
    return world_size() // model_parallel_size()


def data_parallel_rank():
    return rank() // model_parallel_size()


def pipeline_group():
    return _pipeline_group


def pipeline_size():
    return _pipeline_size


def pipeline_rank():
    return (rank() // _tensor_parallel_size) % _pipeline_size


def pipeline_ranks():
    return _pipeline_ranks


def embedding_group():
    return _embedding_group


def vocab_group():
    return _vocab_group


def vocab_ranks():
    return _vocab_ranks


def vocab_weight_groups():
    return _vocab_weight_groups


def setup_parallel(
    size=1, vocab_parallel=False, tensor_parallel_size=1, data_parallel_size=None
):
    global _data_parallel_group, _pipeline_group, _tensor_parallel_group
    global _model_parallel_group, _embedding_group
    global _vocab_group, _vocab_ranks, _vocab_weight_groups
    global _pipeline_ranks, _pipeline_size, _tensor_parallel_size
    if size < 1 or tensor_parallel_size < 1:
        raise ValueError("pipeline_size and tensor_parallel_size must be positive")
    mp = size * tensor_parallel_size
    dp = world_size() // mp if data_parallel_size is None else data_parallel_size
    if dp < 1 or world_size() != dp * mp:
        raise ValueError(
            f"World size ({world_size()}) must equal "
            f"DP * PP * TP ({dp} * {size} * {tensor_parallel_size})"
        )
    _pipeline_size = size
    _tensor_parallel_size = tensor_parallel_size
    _data_parallel_group = _pipeline_group = _tensor_parallel_group = None
    _model_parallel_group = _embedding_group = _vocab_group = None
    _vocab_ranks = []
    _vocab_weight_groups = []
    _pipeline_ranks = [rank()]
    if mp == 1:
        return

    me = rank()

    def global_rank(dp_i, pp_i, tp_i):
        return (dp_i * size + pp_i) * tensor_parallel_size + tp_i

    def new_group(rank_lists):
        selected, selected_ranks = None, []
        for ranks in rank_lists:
            group = dist.new_group(ranks)
            if me in ranks:
                selected, selected_ranks = group, ranks
        return selected, selected_ranks

    if dp > 1:
        _data_parallel_group, _ = new_group(
            [global_rank(dp_i, pp_i, tp_i) for dp_i in range(dp)]
            for pp_i in range(size)
            for tp_i in range(tensor_parallel_size)
        )

    if tensor_parallel_size > 1:
        _tensor_parallel_group, _ = new_group(
            [global_rank(dp_i, pp_i, tp_i) for tp_i in range(tensor_parallel_size)]
            for dp_i in range(dp)
            for pp_i in range(size)
        )

    if size > 1:
        pp_groups = [
            [global_rank(dp_i, pp_i, tp_i) for pp_i in range(size)]
            for dp_i in range(dp)
            for tp_i in range(tensor_parallel_size)
        ]
        _pipeline_group, _pipeline_ranks = new_group(pp_groups)
        if vocab_parallel:
            for ranks in pp_groups:
                for peer in range(1, size):
                    shared_group = dist.new_group([ranks[0], ranks[peer]])
                    if me in (ranks[0], ranks[peer]):
                        _vocab_weight_groups.append((peer, shared_group))
        else:
            _embedding_group, _ = new_group(
                [ranks[0], ranks[-1]] for ranks in pp_groups
            )

    mp_groups = [
        [
            global_rank(dp_i, pp_i, tp_i)
            for pp_i in range(size)
            for tp_i in range(tensor_parallel_size)
        ]
        for dp_i in range(dp)
    ]
    if size == 1:
        _model_parallel_group = _tensor_parallel_group
    elif tensor_parallel_size == 1:
        _model_parallel_group = _pipeline_group
    else:
        _model_parallel_group, _ = new_group(mp_groups)

    if vocab_parallel:
        _vocab_group, _vocab_ranks = new_group(mp_groups)

    # Initialize communicators before P2P or collective operations use them.
    if _pipeline_group is not None:
        dist.barrier(group=_pipeline_group)
    if _tensor_parallel_group is not None:
        dist.barrier(group=_tensor_parallel_group)


def setup_distributed(
    name,
    pipeline_size=1,
    vocab_parallel=False,
    tensor_parallel_size=1,
    data_parallel_size=None,
):
    kind = name.split(":", 1)[0]
    if "LOCAL_RANK" in os.environ and kind != "cpu":
        name = f"{kind}:{os.environ['LOCAL_RANK']}"
    device = setup_device(name)
    if "RANK" in os.environ:
        dist.init_process_group(
            backend={"cpu": "gloo", "cuda": "nccl", "npu": "hccl"}[kind]
        )
    setup_parallel(
        pipeline_size, vocab_parallel, tensor_parallel_size, data_parallel_size
    )
    return device


def wrap_model(model):
    if data_parallel_size() == 1:
        return model
    return DataParallel(model)


def unwrap_model(model):
    return model.module if isinstance(model, DataParallel) else model
