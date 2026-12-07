"""Model chunks and forward/backward execution for PP and VPP."""

from collections import deque
from contextlib import nullcontext
from itertools import accumulate

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from core.distributed import (
    data_parallel_size,
    embedding_group,
    pipeline_group,
    pipeline_rank,
    pipeline_ranks,
    pipeline_size,
    rank,
    tensor_parallel_group,
    tensor_parallel_rank,
    tensor_parallel_size,
    unwrap_model,
    vocab_group,
    vocab_ranks,
    vocab_weight_groups,
)
from core.model import embed_tokens, rms_norm
from core.virtual_pipeline import run_vpp
from core.vocab_parallel import vocab_parallel_loss


class PipelineStage(nn.Module):
    def __init__(
        self,
        model,
        stage_index,
        layout,
        chunks=1,
        overlap_p2p=False,
        vocab_parallel=False,
    ):
        super().__init__()
        self.is_first = stage_index == 0
        pp = len(layout) // chunks
        self.is_last = stage_index == pp - 1
        self.hidden_size = model.token_embedding.embedding_dim
        self.overlap_p2p = overlap_p2p
        self.vocab_parallel = vocab_parallel
        tp_vocab_size = model.token_embedding.num_embeddings
        tp_vocab_start = getattr(model.token_embedding, "vocab_start", 0)
        sub_start = tp_vocab_size * stage_index // pp if vocab_parallel else 0
        sub_end = (
            tp_vocab_size * (stage_index + 1) // pp if vocab_parallel else tp_vocab_size
        )
        self.vocab_start = tp_vocab_start + sub_start
        self._head_vocab_size = sub_end - sub_start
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
        if vocab_parallel and not self.is_first:
            model.lm_head.weight = nn.Parameter(
                model.lm_head.weight[sub_start:sub_end].detach().clone()
            )
            model.lm_head.out_features = sub_end - sub_start
            self.lm_head = model.lm_head
        elif self.is_last:
            self.lm_head = model.lm_head

    @property
    def shared_weight(self):
        if self.is_first:
            return self.token_embedding.weight
        if self.is_last or self.vocab_parallel:
            return self.lm_head.weight
        return None

    @property
    def head_weight(self):
        if self.is_first:
            return self.token_embedding.weight[: self._head_vocab_size]
        return self.lm_head.weight

    def forward(self, hidden, chunk=0):
        if self.is_first and chunk == 0:
            hidden = embed_tokens(self.token_embedding, self.position_embedding, hidden)
        for index in self.chunk_layers[chunk]:
            hidden = self.layers[str(index)](hidden)
        if self.is_last and chunk == len(self.chunk_layers) - 1:
            hidden = rms_norm(self.final_norm, hidden)
            if not self.vocab_parallel and tensor_parallel_size() == 1:
                hidden = self.lm_head(hidden)
        return hidden


def sync_shared_gradients(model):
    """Embedding and LM head contribute to the same optimizer update."""
    stage = unwrap_model(model)
    weight = stage.shared_weight
    if stage.vocab_parallel:
        for peer, group in vocab_weight_groups():
            gradient = weight.grad
            if stage.is_first:
                start = weight.size(0) * peer // pipeline_size()
                end = weight.size(0) * (peer + 1) // pipeline_size()
                gradient = gradient[start:end]
            dist.all_reduce(gradient, group=group)
        return
    if weight is not None:
        dist.all_reduce(weight.grad, group=embedding_group())


def pipeline_step(model, microbatches, device, precision):
    """Run forward/backward for one update, leaving gradient sync to the caller."""
    stage = unwrap_model(model)
    index = pipeline_rank()
    ranks = pipeline_ranks()
    count = len(microbatches)
    shape = (*microbatches[0][0].shape, stage.hidden_size)
    activation_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    chunks = len(stage.chunk_layers)
    pending = [deque() for _ in range(chunks)]
    step_loss = torch.zeros((), device=device)
    head_inputs = {}
    decoder_gradients = {}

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
            incoming = torch.empty(shape, dtype=activation_dtype, device=device)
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
            hidden = inputs.to(device, non_blocking=True)
        else:
            hidden.requires_grad_()
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=precision == "bf16",
        ):
            output = model(hidden, chunk)
            if stage.is_last and chunk == chunks - 1:
                if stage.vocab_parallel:
                    head_inputs[microbatch] = output.detach()
                else:
                    targets = targets.to(device, non_blocking=True)
                    loss = (
                        vocab_parallel_loss(
                            output,
                            stage.head_weight,
                            targets,
                            stage.vocab_start,
                            tensor_parallel_group(),
                        )
                        if tensor_parallel_size() > 1
                        else F.cross_entropy(
                            output.float().flatten(0, 1), targets.flatten()
                        )
                    )
                    if tensor_parallel_rank() == 0:
                        step_loss += loss.detach()
                    output = loss / count
        pending[chunk].append((hidden, output))
        return output

    def backward(microbatch, gradient, chunk=0):
        hidden, output = pending[chunk].popleft()
        if stage.vocab_parallel and stage.is_last and chunk == chunks - 1:
            gradient = decoder_gradients.pop(microbatch)
        context = (
            model.no_sync()
            if data_parallel_size() > 1 and microbatch < count - 1
            else nullcontext()
        )
        with context:
            torch.autograd.backward(output, gradient)
        return None if stage.is_first and chunk == 0 else hidden.grad

    def loss_forward_backward(microbatch):
        nonlocal step_loss
        src = vocab_ranks()[-1]
        saved = head_inputs.pop(microbatch) if stage.is_last else None
        hidden = (
            saved
            if rank() == src
            else torch.empty(shape, dtype=activation_dtype, device=device)
        )
        dist.broadcast(hidden, src=src, group=vocab_group())
        hidden.requires_grad_()
        targets = microbatches[microbatch][1].to(device, non_blocking=True)
        context = (
            model.no_sync()
            if data_parallel_size() > 1 and (stage.is_first or microbatch < count - 1)
            else nullcontext()
        )
        with context:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ):
                loss = vocab_parallel_loss(
                    hidden, stage.head_weight, targets, stage.vocab_start, vocab_group()
                )
            (loss / count).backward()
        if stage.is_last:
            if tensor_parallel_rank() == 0:
                step_loss += loss.detach()
            decoder_gradients[microbatch] = hidden.grad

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
            loss=loss_forward_backward if stage.vocab_parallel else None,
            dtype=activation_dtype,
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
