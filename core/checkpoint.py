"""Save an optimizer-update boundary and restore its next input on every rank."""

from pathlib import Path

import torch
import torch.distributed as dist

from core.distributed import (
    data_parallel_rank,
    model_parallel_size,
    pipeline_rank,
    rank,
    tensor_parallel_rank,
    tensor_parallel_size,
    unwrap_model,
    world_size,
)


def _checkpoint_file(path, step=None):
    path = Path(path)
    if model_parallel_size() == 1:
        if step is not None:
            return path.with_name(f"{path.stem}-step-{step}{path.suffix}")
        return path
    if step is None and (path / "latest").is_file():
        step = int((path / "latest").read_text())
    if step is not None:
        path = path / f"step-{step}"
    name = (
        f"stage-{pipeline_rank()}.pt"
        if tensor_parallel_size() == 1
        else f"stage-{pipeline_rank()}-tp-{tensor_parallel_rank()}.pt"
    )
    return path / name


def save_checkpoint(path, model, optimizer, dataset, progress):
    """DP shares one copy; each (PP, TP) shard writes its own state."""
    root = Path(path)
    if data_parallel_rank() == 0:
        path = _checkpoint_file(root, progress["steps"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(".tmp")
        torch.save(
            {
                "model": unwrap_model(model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "progress": progress,
                "data": dataset.state_dict(),
            },
            temporary_path,
        )
        temporary_path.replace(path)
        if model_parallel_size() == 1:
            latest = root.with_suffix(".tmp")
            latest.hardlink_to(path)
            latest.replace(root)
    if world_size() > 1:
        dist.barrier()
    if model_parallel_size() > 1:
        if rank() == 0:
            latest = root / "latest"
            temporary = root / "latest.tmp"
            temporary.write_text(str(progress["steps"]))
            temporary.replace(latest)
        dist.barrier()


def load_checkpoint(path, model, optimizer, dataset):
    """Restore existing Parameters, including the shared embedding/LM head."""
    checkpoint = torch.load(
        _checkpoint_file(path), map_location="cpu", weights_only=True
    )
    unwrap_model(model).load_state_dict(checkpoint["model"])
    # Native load_state_dict moves AdamW moments to each Parameter's device.
    optimizer.load_state_dict(checkpoint["optimizer"])
    dataset.load_state_dict(checkpoint["data"])
    return checkpoint["progress"]
