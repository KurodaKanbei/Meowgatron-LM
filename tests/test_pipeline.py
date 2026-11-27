from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from core.config import ModelConfig
from core.distributed import (
    data_parallel_rank,
    pipeline_rank,
    setup_parallel,
    wrap_model,
)
from core.model import Meow
from core.pipeline import PipelineStage, pipeline_step, sync_shared_gradients
from core.virtual_pipeline import run_vpp, schedule

MODEL = ModelConfig(
    vocab_size=32,
    hidden_size=32,
    num_heads=4,
    head_dim=8,
    mlp_hidden_size=128,
    max_seq_len=8,
    num_layers=6,
)
MICROBATCHES = 4


def test_vpp_rejects_uneven_microbatch_groups():
    with pytest.raises(ValueError, match="11 microbatches.*2 rounds"):
        schedule(4, 2, 11)


@pytest.mark.parametrize("overlap", [False, True])
def test_rank_one_f3_waits_only_for_its_input(monkeypatch, overlap):
    sends, receives = {}, {}
    before_b0 = set()

    def post(operations):
        # The accelerator backend can return one Work for the whole batch.
        work = Mock()
        work.is_completed.return_value = False
        for op, tensor in operations:
            if op is dist.isend:
                sends[tensor.item()] = work
            else:
                receives[tensor] = work
        return [work]

    def forward(batch, incoming, chunk):
        if batch == 2 and chunk == 0:
            assert (incoming in before_b0) == overlap
        if batch == 3 and chunk == 0:
            assert receives[incoming].wait.called
            # Activation 2's send is independent of F3/C0's input.
            assert sends[2].wait.called == (not overlap)
        return torch.tensor(4 * chunk + batch)

    def backward(batch, incoming, chunk):
        if batch == 0 and chunk == 1:
            before_b0.update(receives)
        return torch.tensor(-1)

    monkeypatch.setattr(dist, "P2POp", lambda op, tensor, peer, group: (op, tensor))
    monkeypatch.setattr(dist, "batch_isend_irecv", post)
    run_vpp(forward, backward, [0, 1], None, 1, 2, 4, (), "cpu", overlap)
    assert all(work.wait.called for work in receives.values())


@pytest.mark.parametrize("overlap", [False, True])
def test_rank_zero_f2_receive_and_wait_order(monkeypatch, overlap):
    receives, sends = {}, {}
    before_b1 = set()

    def post(operations):
        work = Mock()
        work.is_completed.return_value = False
        for op, tensor in operations:
            if op is dist.irecv:
                receives[tensor] = work
            else:
                sends[tensor.item()] = work
        return [work]

    def forward(batch, incoming, chunk):
        if batch == 2 and chunk == 1:
            assert (incoming in before_b1) == overlap
            assert receives[incoming].wait.called
            assert sends[-6].wait.called == (not overlap)
            assert (receives[incoming] is sends[-6]) == (not overlap)
        return torch.tensor(4 * chunk + batch)

    def backward(batch, incoming, chunk):
        if batch == 1 and chunk == 1:
            before_b1.update(receives)
        return torch.tensor(-(4 * chunk + batch + 1))

    monkeypatch.setattr(dist, "P2POp", lambda op, tensor, peer, group: (op, tensor))
    monkeypatch.setattr(dist, "batch_isend_irecv", post)
    run_vpp(forward, backward, [0, 1], None, 0, 2, 4, (), "cpu", overlap)
    for work in [*receives.values(), *sends.values()]:
        work.wait.assert_called_once()


def input_batches(dp):
    inputs = torch.arange(MICROBATCHES * 2 * dp * 8).reshape(-1, 8)
    return (inputs + torch.arange(inputs.size(0))[:, None]) % MODEL.vocab_size


def pipeline_worker(rank, layout, dp, recompute, chunks, overlap, rendezvous, output):
    torch.set_num_threads(1)
    pp = len(layout) // chunks
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=pp * dp,
        timeout=timedelta(seconds=60),
    )
    try:
        setup_parallel(pp)
        torch.manual_seed(31)
        stage = PipelineStage(
            Meow(MODEL, recompute, recompute_modules=("attention", "norm", "mlp_act")),
            pipeline_rank(),
            layout,
            chunks,
            overlap,
        )
        model = wrap_model(stage)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        events = []
        stage.register_forward_hook(lambda *_: events.append("F"))
        for indices in stage.chunk_layers:
            stage.layers[
                str(indices.start)
            ].attention_norm.weight.register_post_accumulate_grad_hook(
                lambda _: events.append("B")
            )
        for step in range(2):
            events.clear()
            inputs = input_batches(dp).roll(step, dims=1)[data_parallel_rank() :: dp]
            microbatches = [
                (batch, (batch + 3) % MODEL.vocab_size) for batch in inputs.split(2)
            ]
            if dp > 1:
                model.zero_grad_buffer()
            else:
                optimizer.zero_grad(set_to_none=True)
            loss = pipeline_step(model, microbatches, torch.device("cpu"), "fp32")
            if dp > 1:
                model.finish_grad_sync()
            sync_shared_gradients(model)
            optimizer.step()
        torch.save(
            {
                "model": stage.state_dict(),
                "gradients": {
                    name: parameter.grad for name, parameter in stage.named_parameters()
                },
                "loss": loss / MICROBATCHES,
                "events": events,
            },
            Path(output) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "layout,dp,recompute,chunks,overlap",
    [
        ([1, 5], 1, "full", 1, False),
        ([1, 2, 2, 1], 1, "selective", 1, False),
        ([1, 5], 2, "none", 1, False),
        ([1, 2, 2, 1], 2, "selective", 2, True),
        ([1, 2, 2, 1], 2, "selective", 2, False),
    ],
)
def test_pipeline_matches_unpartitioned_updates(
    tmp_path, monkeypatch, layout, dp, recompute, chunks, overlap
):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    pp = len(layout) // chunks
    mp.spawn(
        pipeline_worker,
        args=(
            layout,
            dp,
            recompute,
            chunks,
            overlap,
            str(tmp_path / "rendezvous"),
            str(tmp_path),
        ),
        nprocs=pp * dp,
    )
    torch.manual_seed(31)
    model = Meow(MODEL)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        inputs = input_batches(dp).roll(step, dims=1)
        for data_rank in range(dp):
            local_loss = 0.0
            for batch in inputs[data_rank::dp].split(2):
                loss = F.cross_entropy(
                    model(batch).flatten(0, 1),
                    ((batch + 3) % MODEL.vocab_size).flatten(),
                )
                (loss / (MICROBATCHES * dp)).backward()
                local_loss += loss.detach() / MICROBATCHES
            losses.append(local_loss)
        optimizer.step()
    reference_weights = model.state_dict()
    reference_gradients = {
        name: parameter.grad for name, parameter in model.named_parameters()
    }
    for rank in range(pp * dp):
        actual = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        owners = [i % pp for i, size in enumerate(layout) for _ in range(size)]
        expected_layers = {i for i, owner in enumerate(owners) if owner == rank % pp}
        saved_layers = {
            int(k.split(".")[1]) for k in actual["model"] if k.startswith("layers.")
        }
        assert saved_layers == expected_layers
        for name, weight in actual["model"].items():
            torch.testing.assert_close(
                weight, reference_weights[name], rtol=1e-5, atol=1e-6
            )
        for name, gradient in actual["gradients"].items():
            if name == "lm_head.weight":
                name = "token_embedding.weight"
            torch.testing.assert_close(
                gradient, reference_gradients[name], rtol=1e-5, atol=1e-6
            )
        stage_index = rank % pp
        if stage_index == pp - 1:
            torch.testing.assert_close(actual["loss"], losses[rank // pp])
        outstanding = 0
        peak = 0
        for event in actual["events"]:
            outstanding += 1 if event == "F" else -1
            peak = max(peak, outstanding)
        assert outstanding == 0
        assert actual["events"].count("F") == chunks * MICROBATCHES
        if chunks == 1:
            assert peak == min(pp - stage_index, MICROBATCHES)
