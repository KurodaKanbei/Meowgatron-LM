from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from core.config import ModelConfig, TrainConfig
from core.distributed import (
    data_parallel_rank,
    pipeline_rank,
    setup_parallel,
    tensor_parallel_rank,
    wrap_model,
)
from core.model import Meow
from core.pipeline import PipelineStage
from core.tensor_parallel import shard_model_for_tp
from core.training import train

MODEL = ModelConfig(
    vocab_size=32,
    hidden_size=32,
    num_heads=4,
    head_dim=8,
    mlp_hidden_size=128,
    max_seq_len=8,
    num_layers=4,
)
MICROBATCHES = 4


def _input_batches(dp):
    inputs = torch.arange(MICROBATCHES * 2 * dp * 8).reshape(-1, 8)
    return (inputs + torch.arange(inputs.size(0))[:, None]) % MODEL.vocab_size


def _tp_worker(
    rank,
    tp,
    layout,
    dp,
    recompute,
    recompute_modules,
    chunks,
    overlap,
    vocab,
    max_grad_norm,
    rendezvous,
    output,
):
    torch.set_num_threads(1)
    pp = len(layout) // chunks
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=dp * pp * tp,
        timeout=timedelta(seconds=60),
    )
    try:
        setup_parallel(pp, vocab, tp)
        torch.manual_seed(31)
        model = Meow(
            replace(MODEL, num_layers=sum(layout)),
            recompute=recompute,
            recompute_modules=recompute_modules,
        )
        shard_model_for_tp(model, tensor_parallel_rank(), tp)
        if pp > 1:
            model = PipelineStage(
                model,
                pipeline_rank(),
                layout,
                chunks,
                overlap,
                vocab,
            )
        unwrapped = model
        model = wrap_model(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        dataloader = [
            (batch, (batch + 3) % MODEL.vocab_size)
            for step in range(2)
            for batch in _input_batches(dp)
            .roll(step, dims=1)[data_parallel_rank() :: dp]
            .split(2)
        ]
        writer_context = (
            SummaryWriter(log_dir=str(Path(output) / "tensorboard"))
            if rank == 0
            else nullcontext(None)
        )
        with writer_context as writer:
            result = train(
                model,
                dataloader,
                optimizer,
                TrainConfig(max_steps=2, log_interval=1, max_grad_norm=max_grad_norm),
                torch.device("cpu"),
                writer,
                gradient_accumulation_steps=MICROBATCHES,
            )
        torch.save(
            {
                "model": unwrapped.state_dict(),
                "gradients": {
                    name: parameter.grad
                    for name, parameter in unwrapped.named_parameters()
                },
                "loss": torch.tensor(result["final_loss"]),
            },
            Path(output) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _expected_shard(name, tensor, tp_rank, tp, pp_rank, pp, vocab):
    vocab_chunk = MODEL.vocab_size // tp
    tp_vocab = slice(tp_rank * vocab_chunk, (tp_rank + 1) * vocab_chunk)
    if name == "token_embedding.weight":
        return tensor[tp_vocab]
    if name == "lm_head.weight":
        sharded = tensor[tp_vocab]
        if vocab and pp > 1:
            sub_start = vocab_chunk * pp_rank // pp
            sub_end = vocab_chunk * (pp_rank + 1) // pp
            return sharded[sub_start:sub_end]
        return sharded
    if name.endswith(".attention.qkv.weight"):
        local_heads = MODEL.num_heads // tp
        head_slice = slice(tp_rank * local_heads, (tp_rank + 1) * local_heads)
        return (
            tensor.reshape(3, MODEL.num_heads, MODEL.head_dim, -1)[:, head_slice]
            .contiguous()
            .reshape(3 * local_heads * MODEL.head_dim, -1)
        )
    if name.endswith(".attention.proj.weight"):
        width = (MODEL.num_heads // tp) * MODEL.head_dim
        return tensor[:, tp_rank * width : (tp_rank + 1) * width]
    if name.endswith(".mlp.up.weight"):
        width = MODEL.mlp_hidden_size // tp
        return tensor[tp_rank * width : (tp_rank + 1) * width]
    if name.endswith(".mlp.down.weight"):
        width = MODEL.mlp_hidden_size // tp
        return tensor[:, tp_rank * width : (tp_rank + 1) * width]
    return tensor


@pytest.mark.parametrize(
    "tp,layout,dp,recompute,recompute_modules,chunks,overlap,vocab,max_grad_norm",
    [
        pytest.param(
            2, [4], 2, "none", ("attention",), 1, False, False, 0.25, id="tp2-dp2-clip"
        ),
        pytest.param(
            2,
            [1, 1, 1, 1],
            1,
            "selective",
            ("attention",),
            2,
            True,
            False,
            0.25,
            id="tp2-pp2-vpp-overlap",
        ),
        pytest.param(
            2,
            [1, 1, 1, 1],
            1,
            "selective",
            ("attention",),
            2,
            True,
            True,
            0.25,
            id="tp2-pp2-vpp-vocab",
        ),
        pytest.param(
            2,
            [4],
            1,
            "selective",
            ("attention", "norm", "mlp_act"),
            1,
            False,
            False,
            0.25,
            id="tp2-selective-recompute",
        ),
    ],
)
def test_tensor_parallel_matches_unpartitioned_updates(
    tmp_path,
    monkeypatch,
    tp,
    layout,
    dp,
    recompute,
    recompute_modules,
    chunks,
    overlap,
    vocab,
    max_grad_norm,
):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    pp = len(layout) // chunks
    mp.spawn(
        _tp_worker,
        args=(
            tp,
            layout,
            dp,
            recompute,
            recompute_modules,
            chunks,
            overlap,
            vocab,
            max_grad_norm,
            str(tmp_path / "rendezvous"),
            str(tmp_path),
        ),
        nprocs=dp * pp * tp,
    )

    torch.manual_seed(31)
    reference = Meow(replace(MODEL, num_layers=sum(layout)))
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
    reference_norms = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        inputs = _input_batches(dp).roll(step, dims=1)
        for data_rank in range(dp):
            local_loss = 0.0
            for batch in inputs[data_rank::dp].split(2):
                loss = F.cross_entropy(
                    reference(batch).flatten(0, 1),
                    ((batch + 3) % MODEL.vocab_size).flatten(),
                )
                (loss / (MICROBATCHES * dp)).backward()
                local_loss += loss.detach() / MICROBATCHES
            losses.append(local_loss)
        norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), max_grad_norm)
        assert norm.item() > max_grad_norm
        reference_norms.append(norm.item())
        optimizer.step()

    ref_weights = reference.state_dict()
    ref_grads = {
        name: parameter.grad for name, parameter in reference.named_parameters()
    }
    expected_loss = sum(losses) / dp

    events = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    actual_norms = [event.value for event in events.Scalars("train/grad_norm")]
    torch.testing.assert_close(
        torch.tensor(actual_norms),
        torch.tensor(reference_norms),
        rtol=1e-5,
        atol=1e-6,
    )

    for rank in range(dp * pp * tp):
        actual = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        tp_rank = rank % tp
        pp_rank = (rank // tp) % pp
        torch.testing.assert_close(actual["loss"], expected_loss, rtol=1e-5, atol=1e-6)
        for name, weight in actual["model"].items():
            expected = _expected_shard(
                name, ref_weights[name], tp_rank, tp, pp_rank, pp, vocab
            )
            torch.testing.assert_close(weight, expected, rtol=1e-5, atol=1e-6)
        for name, gradient in actual["gradients"].items():
            ref_name = "token_embedding.weight" if name == "lm_head.weight" else name
            expected = _expected_shard(
                name, ref_grads[ref_name], tp_rank, tp, pp_rank, pp, vocab
            )
            torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-6)


def _bf16_dtype_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        setup_parallel(size=1, vocab_parallel=False, tensor_parallel_size=2)
        torch.manual_seed(7)
        model = Meow(replace(MODEL, num_layers=2), recompute="none")
        shard_model_for_tp(model, tensor_parallel_rank(), 2)
        block_dtypes = []
        model.layers[0].register_forward_hook(
            lambda _m, _in, out: block_dtypes.append(str(out.dtype))
        )
        comm_dtypes = []
        original_all_reduce = dist.all_reduce

        def recorded_all_reduce(tensor, *args, **kwargs):
            comm_dtypes.append((tuple(tensor.shape), str(tensor.dtype)))
            return original_all_reduce(tensor, *args, **kwargs)

        with patch.object(dist, "all_reduce", recorded_all_reduce):
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            batch = _input_batches(1)[:2]
            dataloader = [(batch, (batch + 3) % MODEL.vocab_size)]
            train(
                model,
                dataloader,
                optimizer,
                TrainConfig(max_steps=1, precision="bf16", max_grad_norm=1.0),
                torch.device("cpu"),
            )

        grad_dtypes = sorted({str(p.grad.dtype) for p in model.parameters()})
        torch.save(
            {
                "block_dtypes": block_dtypes,
                "comm_dtypes": comm_dtypes,
                "grad_dtypes": grad_dtypes,
            },
            Path(output) / f"bf16_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_bf16_residual_stream_and_tp_allreduce_dtypes(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    mp.spawn(
        _bf16_dtype_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
    )
    record = torch.load(tmp_path / "bf16_rank0.pt", weights_only=True)
    assert record["block_dtypes"] == ["torch.bfloat16"]
    # 1 embedding + 2 layers * (2 fwd + 2 bwd) + 1 LM head dX = 10 collectives.
    activation_comms = [
        dtype for shape, dtype in record["comm_dtypes"] if shape == (2, 8, 32)
    ]
    assert len(activation_comms) == 10
    assert set(activation_comms) == {"torch.bfloat16"}
    ce_stats_comms = [
        dtype for shape, dtype in record["comm_dtypes"] if shape == (2, 2, 8)
    ]
    assert ce_stats_comms == ["torch.float32"]
    assert record["grad_dtypes"] == ["torch.float32"]
