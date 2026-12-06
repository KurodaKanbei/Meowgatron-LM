import copy
import json
import struct
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from core.config import ModelConfig, TrainConfig
from core.data import DistributedSequentialSampler, TokenDataset, prepare_dataset
from core.model import Meow
from core.training import train


def test_mmididx_prepare_and_dataloader_match_online_packing(tmp_path):
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "<|endoftext|>": 1, "a": 2, "b": 3, "c": 4, "d": 5},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    pq.write_table(pa.table({"text": ["a b c", "d"]}), tmp_path / "a.parquet")
    (tmp_path / "b.jsonl").write_text(
        json.dumps({"text": "a b c d"}) + "\n", encoding="utf-8"
    )

    output = tmp_path / "tokens"
    metadata = prepare_dataset(
        [tmp_path / "b.jsonl", tmp_path / "a.parquet"],
        tokenizer_path,
        output,
        workers=2,
    )
    assert metadata["dtype"] == "uint16"
    assert metadata["num_docs"] == 3
    assert metadata["num_tokens"] == 11

    raw_idx = output.with_suffix(".idx").read_bytes()
    assert raw_idx[:9] == b"MMIDIDX\x00\x00"
    version, dtype_code, seq_count, doc_count = struct.unpack_from("<QBQQ", raw_idx, 9)
    assert (version, dtype_code, seq_count, doc_count) == (1, 8, 3, 4)
    lengths = np.frombuffer(raw_idx, dtype="<i4", count=3, offset=34)
    pointers = np.frombuffer(raw_idx, dtype="<i8", count=3, offset=34 + 12)
    assert lengths.tolist() == [4, 2, 5]
    assert pointers.tolist() == [0, 8, 12]

    dataset = TokenDataset(output, seq_len=3)

    stream = torch.tensor([2, 3, 4, 1, 5, 1, 2, 3, 4, 5, 1])
    assert len(dataset) == 3
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=DistributedSequentialSampler(dataset),
        num_workers=2,
    )
    samples = [(x.squeeze(0), y.squeeze(0)) for x, y in loader]
    assert len(samples) == 3
    torch.testing.assert_close(torch.cat([x for x, _ in samples]), stream[:9])
    torch.testing.assert_close(torch.cat([y for _, y in samples]), stream[1:10])

    # Advancing cursor and reloading resumes at the exact committed sample index.
    dataset.advance(1)
    saved = dataset.state_dict()
    reloaded = TokenDataset(output, seq_len=3)
    reloaded.load_state_dict(saved)
    resumed = [
        (x.squeeze(0), y.squeeze(0))
        for x, y in DataLoader(
            reloaded,
            batch_size=1,
            sampler=DistributedSequentialSampler(reloaded),
            num_workers=2,
        )
    ]
    assert len(resumed) == 2
    for (x, y), (expected_x, expected_y) in zip(resumed, samples[1:], strict=True):
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(y, expected_y)


def small_model():
    return Meow(
        ModelConfig(
            vocab_size=8,
            hidden_size=24,
            num_heads=2,
            head_dim=12,
            mlp_hidden_size=48,
            max_seq_len=8,
            num_layers=2,
        )
    )


def optimizer_for(model):
    return torch.optim.AdamW(
        model.parameters(), lr=0.01, weight_decay=0.0, foreach=False, fused=False
    )


def test_native_training_learns_a_repeating_token_sequence():
    torch.manual_seed(42)
    model = small_model()
    optimizer = optimizer_for(model)
    inputs = (torch.arange(8).repeat(162, 1) + torch.arange(162)[:, None]) % 8
    targets = (inputs + 1) % 8
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    result = train(
        model,
        loader,
        optimizer,
        TrainConfig(max_steps=None, log_interval=40),
        torch.device("cpu"),
        gradient_accumulation_steps=2,
    )
    assert result["steps"] == 40
    assert result["final_loss"] < 0.2 * result["first_loss"]
    assert result["tokens_seen"] == 40 * 4 * 8
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    for state in optimizer.state.values():
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32

    reference = small_model()
    accumulated = copy.deepcopy(reference)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    accumulated_optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.01)
    reference_loss = F.cross_entropy(
        reference(inputs[:4]).flatten(0, 1), targets[:4].flatten()
    )
    reference_loss.backward()
    reference_optimizer.step()
    result = train(
        accumulated,
        [(inputs[:2], targets[:2]), (inputs[2:4], targets[2:4])],
        accumulated_optimizer,
        TrainConfig(max_steps=1, max_grad_norm=0),
        torch.device("cpu"),
        gradient_accumulation_steps=2,
    )
    assert abs(result["first_loss"] - reference_loss.item()) < 1e-6
    for parameter, expected in zip(accumulated.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(parameter, expected, rtol=1e-5, atol=1e-7)


def test_bf16_uses_fp32_parameters_gradients_and_optimizer_state():
    torch.manual_seed(23)
    reference = small_model()
    model = copy.deepcopy(reference)
    inputs = torch.arange(8).repeat(2, 1)
    targets = (inputs + 1) % 8
    reference_loss = F.cross_entropy(reference(inputs).flatten(0, 1), targets.flatten())
    reference_loss.backward()
    reference_gradients = torch.cat(
        [parameter.grad.flatten() for parameter in reference.parameters()]
    )

    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model(inputs).dtype == torch.bfloat16
    optimizer = optimizer_for(model)
    result = train(
        model,
        [(inputs, targets)] * 2,
        optimizer,
        TrainConfig(max_steps=1, precision="bf16", max_grad_norm=0),
        torch.device("cpu"),
    )
    assert result["steps"] == 1
    assert abs(result["first_loss"] - reference_loss.item()) < 0.01
    gradients = torch.cat(
        [parameter.grad.flatten() for parameter in model.parameters()]
    )
    relative_error = (
        gradients - reference_gradients
    ).norm() / reference_gradients.norm()
    assert relative_error < 0.03
    for parameter in model.parameters():
        assert parameter.dtype == parameter.grad.dtype == torch.float32
        assert torch.isfinite(parameter.grad).all()
        state = optimizer.state[parameter]
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32


@pytest.mark.parametrize("max_grad_norm", [0.0, 0.25, 1000.0])
def test_gradient_clipping_matches_native_adam_update_and_logs_preclip_norm(
    max_grad_norm,
):
    torch.manual_seed(23)
    reference = small_model()
    model = copy.deepcopy(reference)
    inputs = torch.arange(8).repeat(4, 1)
    targets = (inputs + 1) % 8
    loss = F.cross_entropy(reference(inputs).flatten(0, 1), targets.flatten())
    loss.backward()
    reference_norm = torch.nn.utils.clip_grad_norm_(
        reference.parameters(), max_grad_norm if max_grad_norm > 0 else float("inf")
    )
    reference_optimizer = optimizer_for(reference)
    reference_optimizer.step()

    writer = Mock()
    optimizer = optimizer_for(model)
    train(
        model,
        [(inputs[:2], targets[:2]), (inputs[2:], targets[2:])],
        optimizer,
        TrainConfig(max_steps=1, max_grad_norm=max_grad_norm),
        torch.device("cpu"),
        writer,
        gradient_accumulation_steps=2,
    )
    for actual, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    logged = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
    torch.testing.assert_close(logged["train/grad_norm"], reference_norm)
