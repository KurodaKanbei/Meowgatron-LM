"""Model chunks and forward/backward execution for PP and VPP."""

from collections import deque
from contextlib import nullcontext
from itertools import accumulate

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from core.distributed import (
    DataParallel,
    embedding_group,
    pipeline_group,
    pipeline_rank,
    pipeline_ranks,
    pipeline_size,
    unwrap_model,
)
from core.virtual_pipeline import run_vpp


class PipelineStage(nn.Module):
    def __init__(self, model, stage_index, layout, chunks=1, overlap_p2p=False):
        super().__init__()
        self.is_first = stage_index == 0
        pp = len(layout) // chunks
        self.is_last = stage_index == pp - 1
        self.hidden_size = model.token_embedding.embedding_dim
        self.overlap_p2p = overlap_p2p
        boundaries = list(accumulate(layout, initial=0))
        self.chunk_layers = [
            range(boundaries[i], boundaries[i + 1])
            for i in range(stage_index, len(layout), pp)
        ]
        if self.is_first:
            self.token_embedding = model.token_embedding
            self.position_embedding = model.position_embedding
        # Keep global layer numbers in checkpoint keys.
        self.layers = nn.ModuleDict(
            {
                str(index): model.layers[index]
                for indices in self.chunk_layers
                for index in indices
            }
        )
        if self.is_last:
            self.final_norm = model.final_norm
            self.lm_head = model.lm_head

    @property
    def shared_weight(self):
        if self.is_first:
            return self.token_embedding.weight
        if self.is_last:
            return self.lm_head.weight
        return None

    def forward(self, hidden, chunk=0):
        if self.is_first and chunk == 0:
            positions = torch.arange(hidden.size(1), device=hidden.device)
            hidden = self.token_embedding(hidden) + self.position_embedding(positions)
        for index in self.chunk_layers[chunk]:
            hidden = self.layers[str(index)](hidden)
        if self.is_last and chunk == len(self.chunk_layers) - 1:
            hidden = self.lm_head(self.final_norm(hidden))
        return hidden


def sync_shared_gradients(model):
    """Embedding and LM head contribute to the same optimizer update."""
    weight = unwrap_model(model).shared_weight
    if weight is not None:
        dist.all_reduce(weight.grad, group=embedding_group())


def pipeline_step(model, microbatches, device, precision):
    """Run forward/backward for one update, leaving gradient sync to the caller."""
    stage = unwrap_model(model)
    index = pipeline_rank()
    ranks = pipeline_ranks()
    count = len(microbatches)
    shape = (*microbatches[0][0].shape, stage.hidden_size)
    chunks = len(stage.chunk_layers)
    pending = [deque() for _ in range(chunks)]
    step_loss = torch.zeros((), device=device)

    def communicate(send=None, receive=False, forward=True):
        # Pair the opposing directions before waiting; send-then-recv can deadlock.
        operations = []
        if send is not None:
            peer = ranks[index + (1 if forward else -1)]
            operations.append(
                dist.P2POp(dist.isend, send.detach(), peer, group=pipeline_group())
            )
        incoming = None
        if receive:
            peer = ranks[index + (1 if forward else -1)]
            incoming = torch.empty(shape, dtype=torch.float32, device=device)
            operations.append(
                dist.P2POp(dist.irecv, incoming, peer, group=pipeline_group())
            )
        if operations:
            for work in dist.batch_isend_irecv(operations):
                work.wait()
        return incoming

    def forward(microbatch, hidden, chunk=0):
        nonlocal step_loss
        inputs, targets = microbatches[microbatch]
        if stage.is_first and chunk == 0:
            hidden = inputs.to(device)
        else:
            hidden.requires_grad_()
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=precision == "bf16",
        ):
            output = model(hidden, chunk)
        if stage.is_last and chunk == chunks - 1:
            targets = targets.to(device)
            loss = F.cross_entropy(output.float().flatten(0, 1), targets.flatten())
            step_loss += loss.detach()
            output = loss / count
        pending[chunk].append((hidden, output))
        return output

    def backward(microbatch, gradient, chunk=0):
        hidden, output = pending[chunk].popleft()
        context = (
            model.no_sync()
            if isinstance(model, DataParallel) and microbatch < count - 1
            else nullcontext()
        )
        with context:
            torch.autograd.backward(output, gradient)
        return None if stage.is_first and chunk == 0 else hidden.grad

    if chunks > 1:
        run_vpp(
            forward,
            backward,
            ranks,
            pipeline_group(),
            index,
            chunks,
            count,
            shape,
            device,
            stage.overlap_p2p,
        )
        return step_loss

    warmup = min(pipeline_size() - index - 1, count)
    for microbatch in range(warmup):
        hidden = communicate(receive=not stage.is_first, forward=False)
        output = forward(microbatch, hidden)
        communicate(send=output)

    remaining = count - warmup
    hidden = (
        communicate(receive=not stage.is_first, forward=False) if remaining else None
    )
    for microbatch in range(remaining):
        output = forward(microbatch + warmup, hidden)
        gradient = communicate(
            send=None if stage.is_last else output,
            receive=not stage.is_last,
        )
        input_gradient = backward(microbatch, gradient)
        hidden = communicate(
            send=input_gradient,
            receive=not stage.is_first and microbatch < remaining - 1,
            forward=False,
        )

    for microbatch in range(remaining, count):
        gradient = communicate(receive=not stage.is_last)
        input_gradient = backward(microbatch, gradient)
        communicate(send=input_gradient, forward=False)
    return step_loss
