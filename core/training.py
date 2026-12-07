"""Native training with gradient accumulation, DP and update-boundary checkpoints."""

import time
from contextlib import nullcontext
from itertools import islice

import torch
import torch.distributed as dist
from torch.nn import functional as F

from core.checkpoint import save_checkpoint
from core.config import TrainConfig
from core.device import synchronize
from core.distributed import (
    data_parallel_size,
    model_parallel_group,
    model_parallel_size,
    pipeline_rank,
    pipeline_size,
    rank,
    tensor_parallel_group,
    tensor_parallel_rank,
    tensor_parallel_size,
    unwrap_model,
    world_size,
)
from core.pipeline import pipeline_step, sync_shared_gradients
from core.tensor_parallel import is_tp_sharded
from core.vocab_parallel import vocab_parallel_loss


def _native_step(model, microbatches, device, precision):
    step_loss = torch.zeros((), device=device)
    tp_enabled = tensor_parallel_size() > 1
    unwrapped = unwrap_model(model)
    for micro_step, (inputs, targets) in enumerate(microbatches):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        sync_context = (
            model.no_sync()
            if data_parallel_size() > 1 and micro_step < len(microbatches) - 1
            else nullcontext()
        )
        with sync_context:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ):
                if tp_enabled:
                    hidden = model(inputs, return_hidden=True)
                    loss = vocab_parallel_loss(
                        hidden,
                        unwrapped.lm_head.weight,
                        targets,
                        unwrapped.token_embedding.vocab_start,
                        tensor_parallel_group(),
                    )
                else:
                    logits = model(inputs)
                    loss = F.cross_entropy(
                        logits.float().flatten(0, 1), targets.flatten()
                    )
            (loss / len(microbatches)).backward()
        if tensor_parallel_rank() == 0:
            step_loss += loss.detach()
        del loss
    return step_loss


def _gradient_norm(model):
    # Count each logical weight once across PP tied copies and TP replicated weights.
    stage = unwrap_model(model)
    duplicate = (
        stage.shared_weight if pipeline_size() > 1 and pipeline_rank() != 0 else None
    )
    include_replicated = tensor_parallel_rank() == 0
    squared = torch.stack(
        [
            p.grad.norm().square()
            for p in model.parameters()
            if p is not duplicate and (include_replicated or is_tp_sharded(p))
        ]
    ).sum()
    if model_parallel_size() > 1:
        dist.all_reduce(squared, group=model_parallel_group())
    return squared.sqrt()


def train(
    model,
    dataloader,
    optimizer,
    config: TrainConfig,
    device: torch.device,
    writer=None,
    checkpoint_path=None,
    gradient_accumulation_steps=1,
    checkpoint_interval=None,
    progress=None,
):
    progress = (
        dict(progress) if progress is not None else {"steps": 0, "tokens_seen": 0}
    )
    model.train()
    synchronize(device)
    started = time.perf_counter()
    initial_steps = progress["steps"]
    initial_tokens = progress["tokens_seen"]
    first_loss = None
    final_loss = None
    iteration_seconds = 0.0
    interval_seconds = 0.0
    interval_steps = 0
    interval_tokens = 0
    last_saved_step = None
    dataset = getattr(dataloader, "dataset", None)
    batches = iter(dataloader)

    while config.max_steps is None or progress["steps"] < config.max_steps:
        iteration_started = time.perf_counter()
        microbatches = list(islice(batches, gradient_accumulation_steps))
        ready = len(microbatches) == gradient_accumulation_steps
        if world_size() > 1:
            all_ready = torch.tensor(int(ready), dtype=torch.int32, device=device)
            dist.all_reduce(all_ready, op=dist.ReduceOp.MIN)
            ready = bool(all_ready.item())
        if not ready:
            break
        if data_parallel_size() > 1:
            model.zero_grad_buffer()
        else:
            optimizer.zero_grad(set_to_none=True)
        if pipeline_size() > 1:
            step_loss = pipeline_step(model, microbatches, device, config.precision)
        else:
            step_loss = _native_step(model, microbatches, device, config.precision)
        step_samples = (
            sum(inputs.size(0) for inputs, _ in microbatches) * data_parallel_size()
        )
        step_tokens = sum(targets.numel() for _, targets in microbatches)
        if data_parallel_size() > 1:
            model.finish_grad_sync()
        if pipeline_size() > 1:
            sync_shared_gradients(model)
        grad_norm = None
        if config.max_grad_norm > 0:
            grad_norm = _gradient_norm(model)
            coefficient = (config.max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
            torch._foreach_mul_([p.grad for p in model.parameters()], coefficient)
        optimizer.step()
        if hasattr(dataset, "advance"):
            dataset.advance(step_samples)
        # Accelerator operations are asynchronous; time completed work.
        synchronize(device)
        duration = time.perf_counter() - iteration_started

        if world_size() > 1:
            dist.all_reduce(step_loss)
            slowest = torch.tensor(duration, device=device)
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            duration = slowest.item()
        final_loss = (
            step_loss / (gradient_accumulation_steps * data_parallel_size())
        ).item()
        step_tokens *= data_parallel_size()
        progress["steps"] += 1
        progress["tokens_seen"] += step_tokens
        steps = progress["steps"]
        iteration_seconds += duration
        interval_seconds += duration
        interval_steps += 1
        interval_tokens += step_tokens
        if first_loss is None:
            first_loss = final_loss
        if (
            steps == initial_steps + 1
            or steps % config.log_interval == 0
            or steps == config.max_steps
        ):
            iteration_ms = 1000 * interval_seconds / interval_steps
            tokens_per_second = interval_tokens / interval_seconds
            if rank() == 0:
                print(
                    f"step={steps:04d} loss={final_loss:.6f} "
                    f"iteration_time_ms={iteration_ms:.2f} "
                    f"tokens_per_second={tokens_per_second:.1f}",
                    flush=True,
                )
            if grad_norm is None and (model_parallel_size() > 1 or writer is not None):
                grad_norm = _gradient_norm(model)
            if writer is not None:
                for name, value in {
                    "train/loss": final_loss,
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/grad_norm": grad_norm,
                    "train/tokens_seen": progress["tokens_seen"],
                    "perf/tokens_per_second": tokens_per_second,
                    "perf/iteration_time_ms": iteration_ms,
                }.items():
                    writer.add_scalar(name, value, steps)
            interval_seconds = 0.0
            interval_steps = 0
            interval_tokens = 0
        if (
            checkpoint_path is not None
            and checkpoint_interval is not None
            and steps % checkpoint_interval == 0
        ):
            save_checkpoint(checkpoint_path, model, optimizer, dataset, progress)
            last_saved_step = steps

    del batches
    if checkpoint_path is not None and last_saved_step != progress["steps"]:
        save_checkpoint(checkpoint_path, model, optimizer, dataset, progress)
    synchronize(device)
    elapsed = time.perf_counter() - started
    steps_this_run = progress["steps"] - initial_steps
    tokens_this_run = progress["tokens_seen"] - initial_tokens
    return {
        **progress,
        "steps_this_run": steps_this_run,
        "tokens_this_run": tokens_this_run,
        "first_loss": first_loss,
        "final_loss": final_loss,
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_this_run / elapsed,
        "iteration_time_ms": (
            1000 * iteration_seconds / steps_this_run if steps_this_run else 0.0
        ),
    }
