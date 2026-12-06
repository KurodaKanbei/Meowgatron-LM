import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from core.data import prepare_dataset

ROOT = Path(__file__).resolve().parents[1]


def make_experiment(tmp_path):
    shards = tmp_path / "data/fineweb-edu-10bt/sample/10BT"
    shards.mkdir(parents=True)
    texts = [
        " ".join("abcdef"[(i + offset) % 6] for i in range(length))
        for offset, length in enumerate((81, 75, 90))
    ]
    # 249 tokens including EOS -> 31 samples of length 8. With GBS=8,
    # rank 0 can form a fourth local update but rank 1 cannot: both must stop at 3.
    pq.write_table(
        pa.table({"text": texts[:2]}), shards / "a.parquet", row_group_size=1
    )
    pq.write_table(pa.table({"text": texts[2:]}), shards / "b.parquet")
    tokenizer_dir = tmp_path / "data/tokenizers/gpt2"
    tokenizer_dir.mkdir(parents=True)
    tokenizer = Tokenizer(
        models.WordLevel(
            {
                "[UNK]": 0,
                "<|endoftext|>": 1,
                **{c: i + 2 for i, c in enumerate("abcdef")},
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    prepare_dataset(
        [shards],
        tokenizer_path,
        tmp_path / "data/fineweb-edu-10bt/tokens",
        workers=1,
    )
    config = tmp_path / "meow.yaml"
    config.write_text("""device: cpu
seed: 31
data:
  root: data
  prefix: fineweb-edu-10bt/tokens
  micro_batch_size: 2
  global_batch_size: 8
  num_workers: 2
model:
  vocab_size: 8
  hidden_size: 256
  num_heads: 4
  head_dim: 64
  mlp_hidden_size: 1024
  max_seq_len: 8
  num_layers: 12
training:
  max_steps: null
  log_interval: 1
checkpoint:
  interval: 2
tensorboard:
  enabled: true
""")
    return config


def run_entry(
    config, output, world, layout, recompute="none", max_steps="null", resume=None
):
    command = [sys.executable, "-m"]
    if world > 1:
        command += [
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            "--module",
        ]
    command += [
        "examples.meow",
        "--config",
        str(config),
        f"output_root={output}",
        f"training.max_steps={max_steps}",
        f"distributed.pipeline_layout={layout}",
        f"training.recompute={recompute}",
    ]
    if resume is not None:
        command.append(f"checkpoint.resume={resume}")
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={
            **os.environ,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
        timeout=90,
    )
    assert result.returncode == 0, result.stdout
    return next(output.iterdir())


@pytest.mark.parametrize(
    "dp,layout,recompute,chunks,vocab",
    [
        (1, [12], "none", 1, False),
        (2, [12], "none", 1, False),
        (2, [5, 7], "selective", 1, False),
        (2, [2, 3, 4, 3], "selective", 2, False),
        pytest.param(
            2,
            [2, 3, 4, 3],
            "selective",
            2,
            True,
            id="vocab-vpp-dp-overlap",
        ),
    ],
)
def test_new_process_resume_matches_uninterrupted_training(
    tmp_path, dp, layout, recompute, chunks, vocab
):
    pp = len(layout) // chunks
    world = pp * dp
    config = make_experiment(tmp_path)
    if chunks > 1:
        with config.open("a") as out:
            out.write(
                f"distributed:\n  virtual_pipeline_size: {chunks}\n  overlap_p2p: true\n"
                f"  vocab_parallel: {str(vocab).lower()}\n"
            )
    full = run_entry(config, tmp_path / "full", world, layout, recompute)
    checkpoint = "checkpoint" if pp > 1 else "checkpoint.pt"
    for step in (2, 3):
        files = (
            [f"checkpoint/step-{step}/stage-{stage}.pt" for stage in range(pp)]
            if pp > 1
            else [f"checkpoint-step-{step}.pt"]
        )
        for name in files:
            saved = torch.load(full / name, weights_only=True)
            assert saved["progress"] == {"steps": step, "tokens_seen": step * 8 * 8}
    previous = "checkpoint/step-2" if pp > 1 else "checkpoint-step-2.pt"
    files = (
        [f"checkpoint/step-3/stage-{stage}.pt" for stage in range(pp)]
        if pp > 1
        else ["checkpoint-step-3.pt"]
    )
    for source in (previous, checkpoint):
        resumed = run_entry(
            config,
            tmp_path / f"resumed-{Path(source).name}",
            world,
            layout,
            recompute,
            resume=full / source,
        )
        for name in files:
            expected = torch.load(full / name, weights_only=True)
            actual = torch.load(resumed / name, weights_only=True)
            for key in ("model", "optimizer"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            for key in ("progress", "data"):
                assert actual[key] == expected[key]
            assert actual["progress"] == {"steps": 3, "tokens_seen": 3 * 8 * 8}
            assert actual["data"] == {"sample_index": 3 * 8}
