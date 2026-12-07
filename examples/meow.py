"""Train Meow on a local FineWeb-Edu dataset."""

import argparse
import importlib.metadata
import json
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from core.checkpoint import load_checkpoint
from core.data import DistributedSequentialSampler, TokenDataset
from core.distributed import (
    data_parallel_rank,
    data_parallel_size,
    model_parallel_size,
    pipeline_rank,
    pipeline_size,
    rank,
    setup_distributed,
    tensor_parallel_rank,
    tensor_parallel_size,
    world_size,
    wrap_model,
)
from core.model import Meow
from core.pipeline import PipelineStage
from core.resolver import config_to_yaml, load_config
from core.tensor_parallel import shard_model_for_tp
from core.training import train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/meow.yaml"),
        help="experiment YAML (default: configs/meow.yaml)",
    )
    parser.add_argument(
        "overrides", nargs="*", metavar="key=value", help="optional YAML overrides"
    )
    args = parser.parse_args(argv)
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path, args.overrides)
    layout = config.distributed.pipeline_layout
    if sum(layout) != config.model.num_layers or any(n < 1 for n in layout):
        raise ValueError(
            "pipeline_layout must contain positive layer counts summing to num_layers"
        )
    chunks = config.distributed.virtual_pipeline_size
    if len(layout) % chunks:
        raise ValueError(
            "pipeline_layout must specify one chunk per rank for every VPP round"
        )
    dp = config.distributed.data_parallel_size
    pp = len(layout) // chunks
    tp = config.distributed.tensor_parallel_size
    if config.distributed.vocab_parallel and (pp < 2 or chunks < 2):
        raise ValueError("vocab_parallel requires multiple PP ranks and VPP chunks")
    device = setup_distributed(
        config.device, pp, config.distributed.vocab_parallel, tp, dp
    )
    try:
        run_experiment(config_path, config, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_experiment(config_path, config, device):
    local_batch = config.data.micro_batch_size * data_parallel_size()
    if config.data.global_batch_size % local_batch:
        raise ValueError("GBS must be a multiple of per-rank MBS * DP world size")
    data_root = Path(config.data.root)
    data_prefix = data_root / config.data.prefix
    dataset = TokenDataset(data_prefix, config.model.max_seq_len)
    torch.manual_seed(config.seed)
    model = Meow(
        config.model,
        recompute=config.training.recompute,
        recompute_modules=config.training.recompute_modules,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if tensor_parallel_size() > 1:
        shard_model_for_tp(model, tensor_parallel_rank(), tensor_parallel_size())
    if pipeline_size() > 1:
        model = PipelineStage(
            model,
            pipeline_rank(),
            config.distributed.pipeline_layout,
            config.distributed.virtual_pipeline_size,
            config.distributed.overlap_p2p,
            config.distributed.vocab_parallel,
        )
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), **asdict(config.optimizer), foreach=False, fused=False
    )

    output = [None]
    if rank() == 0:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
        output[0] = str(Path(config.output_root) / f"{config_path.stem}-{timestamp}")
        Path(output[0]).mkdir(parents=True, exist_ok=False)
    if world_size() > 1:
        dist.broadcast_object_list(output, src=0)
    output_dir = Path(output[0])
    resolved_yaml = config_to_yaml(config)
    run = {
        "config": asdict(config),
        "config_source": str(config_path),
        "device": str(device),
        "world_size": world_size(),
        "data_parallel_size": data_parallel_size(),
        "pipeline_size": pipeline_size(),
        "tensor_parallel_size": tensor_parallel_size(),
        "parameter_dtype": "float32",
        "torch_version": torch.__version__,
        "data_prefix": str(data_prefix),
        "data_dtype": dataset.index.dtype.name,
        "data_docs": dataset.index.num_docs,
        "data_tokens": dataset.index.num_tokens,
        "data_order": "MMIDIDX sequential packed stream, sample i goes to rank i % DP",
        "parameters": parameter_count,
    }
    meta_path = dataset.index.bin_path.with_suffix(".json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        run["data_files"] = meta.get("source_files")
    manifest_path = dataset.index.bin_path.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        run["dataset_revision"] = manifest.get("revision")
    if device.type == "npu":
        run["torch_npu_version"] = importlib.metadata.version("torch_npu")
    progress = None
    if config.checkpoint.resume is not None:
        progress = load_checkpoint(config.checkpoint.resume, model, optimizer, dataset)
    sampler = DistributedSequentialSampler(
        dataset, rank=data_parallel_rank(), world_size=data_parallel_size()
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.data.micro_batch_size,
        sampler=sampler,
        num_workers=config.data.num_workers,
        pin_memory=device.type != "cpu",
        prefetch_factor=2 if config.data.num_workers > 0 else None,
        drop_last=True,
    )
    model = wrap_model(model)
    if rank() == 0:
        (output_dir / "resolved.yaml").write_text(resolved_yaml, encoding="utf-8")
        (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        print(
            f"Meow | {run['parameters']:,} parameters | {device}"
            f" | {config.training.precision} | dp={data_parallel_size()}"
            f" | pp={pipeline_size()} | tp={tensor_parallel_size()}"
            f" | recompute={config.training.recompute}"
            f" | mbs={config.data.micro_batch_size} | gbs={config.data.global_batch_size}"
        )
    writer_context = nullcontext(None)
    if config.tensorboard.enabled and rank() == 0:
        from torch.utils.tensorboard import SummaryWriter

        writer_context = SummaryWriter(
            log_dir=str(output_dir / "tensorboard"),
            flush_secs=config.tensorboard.flush_secs,
        )
    with writer_context as writer:
        if writer is not None:
            writer.add_text("config/resolved", f"```yaml\n{resolved_yaml}```", 0)
        result = train(
            model,
            dataloader,
            optimizer,
            config.training,
            device,
            writer,
            checkpoint_path=output_dir
            / ("checkpoint" if model_parallel_size() > 1 else "checkpoint.pt"),
            checkpoint_interval=config.checkpoint.interval,
            gradient_accumulation_steps=config.data.global_batch_size // local_batch,
            progress=progress,
        )
    run["result"] = result
    if rank() == 0:
        (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        print(f"Finished at step {result['steps']}; artifacts: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
