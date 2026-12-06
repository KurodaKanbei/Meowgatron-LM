"""Offline MMIDIDX (.bin/.idx) tokenization and mmap-backed DataLoader."""

import json
import multiprocessing
import os
import struct
from collections import deque
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset, Sampler

_INDEX_HEADER = b"MMIDIDX\x00\x00"
_INDEX_VERSION = 1
_HEADER_SIZE = len(_INDEX_HEADER) + 8 + 1 + 8 + 8
_PARQUET_GROUP_CHUNK = 8
_JSONL_LINE_CHUNK = 8_000

_CODE_TO_DTYPE = {
    1: np.uint8,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.float64,
    7: np.float32,
    8: np.uint16,
}
_DTYPE_TO_CODE = {np.dtype(dtype): code for code, dtype in _CODE_TO_DTYPE.items()}


def _prefix_paths(prefix: str | Path) -> tuple[Path, Path]:
    base = Path(prefix)
    if base.suffix in (".bin", ".idx"):
        base = base.with_suffix("")
    return base.with_suffix(".bin"), base.with_suffix(".idx")


class IndexedDatasetBuilder:
    """Stream tokenized documents to a standard MMIDIDX .bin/.idx pair."""

    def __init__(self, prefix: str | Path, dtype: np.dtype | type):
        self.bin_path, self.idx_path = _prefix_paths(prefix)
        self.dtype = np.dtype(dtype).newbyteorder("<")
        self._dtype_code = _DTYPE_TO_CODE[np.dtype(self.dtype.type)]
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        self._bin_tmp = self.bin_path.with_suffix(".bin.tmp")
        self._idx_tmp = self.idx_path.with_suffix(".idx.tmp")
        self._bin_file = self._bin_tmp.open("wb")
        self._length_chunks: list[np.ndarray] = []
        self.num_docs = 0
        self.num_tokens = 0

    def add_documents(self, tokens: np.ndarray, lengths: np.ndarray) -> None:
        if len(lengths) == 0:
            return
        self._bin_file.write(tokens.astype(self.dtype, copy=False).tobytes())
        self._length_chunks.append(lengths.astype("<i4", copy=False))
        self.num_docs += len(lengths)
        self.num_tokens += len(tokens)

    def finalize(self) -> tuple[Path, Path]:
        self._bin_file.close()
        lengths = (
            np.concatenate(self._length_chunks)
            if self._length_chunks
            else np.empty(0, dtype="<i4")
        )
        pointers = np.zeros(len(lengths), dtype="<i8")
        if len(lengths) > 1:
            np.cumsum(
                lengths[:-1].astype(np.int64) * self.dtype.itemsize, out=pointers[1:]
            )
        document_indices = np.arange(len(lengths) + 1, dtype="<i8")

        with self._idx_tmp.open("wb") as out:
            out.write(_INDEX_HEADER)
            out.write(
                struct.pack(
                    "<QBQQ",
                    _INDEX_VERSION,
                    self._dtype_code,
                    len(lengths),
                    len(document_indices),
                )
            )
            out.write(lengths.tobytes())
            out.write(pointers.tobytes())
            out.write(document_indices.tobytes())

        self._bin_tmp.replace(self.bin_path)
        self._idx_tmp.replace(self.idx_path)
        return self.bin_path, self.idx_path


class IndexedDataset:
    """Read-only mmap reader for an MMIDIDX .bin/.idx token corpus."""

    def __init__(self, prefix: str | Path):
        self.bin_path, self.idx_path = _prefix_paths(prefix)
        with self.idx_path.open("rb") as handle:
            header = handle.read(_HEADER_SIZE)
            if (
                len(header) != _HEADER_SIZE
                or header[: len(_INDEX_HEADER)] != _INDEX_HEADER
            ):
                raise ValueError(f"Invalid MMIDIDX header in {self.idx_path}")
            version, dtype_code, sequence_count, document_count = struct.unpack_from(
                "<QBQQ", header, len(_INDEX_HEADER)
            )
            if version != _INDEX_VERSION or dtype_code not in _CODE_TO_DTYPE:
                raise ValueError(
                    f"Unsupported MMIDIDX version={version} dtype_code={dtype_code}"
                )
            self.dtype = np.dtype(_CODE_TO_DTYPE[dtype_code]).newbyteorder("<")
            self.num_docs = max(0, document_count - 1)
            if sequence_count == 0:
                self.num_tokens = 0
            else:
                handle.seek(_HEADER_SIZE + (sequence_count - 1) * 4)
                (last_length,) = struct.unpack("<i", handle.read(4))
                handle.seek(
                    _HEADER_SIZE + sequence_count * 4 + (sequence_count - 1) * 8
                )
                (last_pointer,) = struct.unpack("<q", handle.read(8))
                self.num_tokens = last_pointer // self.dtype.itemsize + last_length

        expected_bin = self.num_tokens * self.dtype.itemsize
        actual_bin = self.bin_path.stat().st_size
        if actual_bin != expected_bin:
            raise ValueError(
                f"Token file size mismatch for {self.bin_path}: "
                f"{actual_bin} != {expected_bin}"
            )
        self._tokens: np.memmap | None = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_tokens"] = None
        return state

    @property
    def tokens(self) -> np.ndarray:
        if self._tokens is None:
            self._tokens = (
                np.memmap(
                    self.bin_path,
                    dtype=self.dtype,
                    mode="r",
                    shape=(self.num_tokens,),
                )
                if self.num_tokens
                else np.empty(0, dtype=self.dtype)
            )
        return self._tokens


class TokenDataset(Dataset):
    """Map-style packed token windows over an MMIDIDX .bin/.idx corpus."""

    def __init__(self, prefix: str | Path, seq_len: int):
        super().__init__()
        self.index = IndexedDataset(prefix)
        self.seq_len = seq_len
        self.num_samples = max(0, (self.index.num_tokens - 1) // seq_len)
        self.sample_index = 0

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        start = index * self.seq_len
        window = np.asarray(
            self.index.tokens[start : start + self.seq_len + 1], dtype=np.int64
        )
        tensor = torch.from_numpy(window)
        return tensor[:-1], tensor[1:]

    def advance(self, count: int) -> None:
        self.sample_index += count

    def state_dict(self) -> dict[str, int]:
        return {"sample_index": self.sample_index}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.sample_index = int(state["sample_index"])


class DistributedSequentialSampler(Sampler[int]):
    """Deterministic global sample stream partitioned as sample i -> DP rank i % DP."""

    def __init__(self, dataset: TokenDataset, rank: int = 0, world_size: int = 1):
        super().__init__()
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(
            range(
                self.dataset.sample_index + self.rank,
                len(self.dataset),
                self.world_size,
            )
        )

    def __len__(self) -> int:
        remaining = len(self.dataset) - self.dataset.sample_index - self.rank
        return max(0, (remaining + self.world_size - 1) // self.world_size)


_WORKER_TOKENIZER: Tokenizer | None = None
_WORKER_EOS_ID: int = 0
_WORKER_DTYPE: np.dtype = np.dtype("<u2")
_WORKER_TEXT_FIELD: str = "text"


def _init_worker(tokenizer_path: str, eos_id: int, dtype_str: str, text_field: str):
    global _WORKER_TOKENIZER, _WORKER_EOS_ID, _WORKER_DTYPE, _WORKER_TEXT_FIELD
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOKENIZER = Tokenizer.from_file(tokenizer_path)
    _WORKER_EOS_ID = eos_id
    _WORKER_DTYPE = np.dtype(dtype_str)
    _WORKER_TEXT_FIELD = text_field


def _encode_texts(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if not texts:
        return np.empty(0, dtype=_WORKER_DTYPE), np.empty(0, dtype="<i4")
    encodings = _WORKER_TOKENIZER.encode_batch(texts, add_special_tokens=False)
    lengths = np.fromiter(
        (len(encoded.ids) + 1 for encoded in encodings),
        dtype="<i4",
        count=len(encodings),
    )
    tokens = np.empty(int(lengths.sum(dtype=np.int64)), dtype=_WORKER_DTYPE)
    cursor = 0
    for encoded in encodings:
        ids = encoded.ids
        n = len(ids)
        tokens[cursor : cursor + n] = ids
        tokens[cursor + n] = _WORKER_EOS_ID
        cursor += n + 1
    return tokens, lengths


def _tokenize_parquet_groups(
    args: tuple[str, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    path, start_group, end_group = args
    table = pq.ParquetFile(path).read_row_groups(
        list(range(start_group, end_group)), columns=[_WORKER_TEXT_FIELD]
    )
    return _encode_texts(table.column(0).to_pylist())


def _tokenize_jsonl_lines(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return _encode_texts(
        [json.loads(line)[_WORKER_TEXT_FIELD] for line in lines if line.strip()]
    )


def _resolve_input_files(inputs: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        path = Path(item).expanduser().resolve()
        if path.is_dir():
            files.extend(
                p
                for p in path.iterdir()
                if p.is_file() and p.suffix in (".parquet", ".jsonl")
            )
        elif path.is_file() and path.suffix in (".parquet", ".jsonl"):
            files.append(path)
        else:
            raise ValueError(f"Expected .parquet/.jsonl file or directory: {path}")
    if not files:
        raise FileNotFoundError("No .parquet or .jsonl input files found")
    return sorted(files)


def _iter_tasks(files: list[Path]):
    for path in files:
        if path.suffix == ".parquet":
            num_groups = pq.ParquetFile(path).num_row_groups
            for start in range(0, num_groups, _PARQUET_GROUP_CHUNK):
                yield (
                    _tokenize_parquet_groups,
                    (str(path), start, min(start + _PARQUET_GROUP_CHUNK, num_groups)),
                )
        else:
            with path.open("r", encoding="utf-8") as handle:
                chunk: list[str] = []
                for line in handle:
                    if not line.strip():
                        continue
                    chunk.append(line)
                    if len(chunk) >= _JSONL_LINE_CHUNK:
                        yield (_tokenize_jsonl_lines, chunk)
                        chunk = []
                if chunk:
                    yield (_tokenize_jsonl_lines, chunk)


def prepare_dataset(
    inputs: Iterable[str | Path],
    tokenizer_path: str | Path,
    output_prefix: str | Path,
    *,
    text_field: str = "text",
    eos_token: str = "<|endoftext|>",
    workers: int | None = None,
) -> dict:
    """Tokenize sorted .parquet/.jsonl files into an MMIDIDX .bin/.idx pair."""
    files = _resolve_input_files(inputs)
    tokenizer_path = Path(tokenizer_path).expanduser().resolve()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"EOS token {eos_token!r} not found in {tokenizer_path}")
    vocab_size = tokenizer.get_vocab_size()
    dtype = np.dtype("<u2") if vocab_size < 65_500 else np.dtype("<i4")
    num_workers = max(
        1, workers if workers is not None else min(os.cpu_count() or 1, 32)
    )

    builder = IndexedDatasetBuilder(output_prefix, dtype)
    tasks = _iter_tasks(files)

    if num_workers == 1:
        _init_worker(str(tokenizer_path), eos_id, dtype.str, text_field)
        for fn, arg in tasks:
            builder.add_documents(*fn(arg))
    else:
        context = multiprocessing.get_context("spawn")
        max_in_flight = num_workers * 2
        pending = deque()
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(str(tokenizer_path), eos_id, dtype.str, text_field),
        ) as pool:
            for fn, arg in tasks:
                pending.append(pool.submit(fn, arg))
                if len(pending) >= max_in_flight:
                    builder.add_documents(*pending.popleft().result())
            while pending:
                builder.add_documents(*pending.popleft().result())

    bin_path, _ = builder.finalize()
    metadata = {
        "format": "MMIDIDX",
        "dtype": dtype.name,
        "vocab_size": vocab_size,
        "eos_token": eos_token,
        "eos_id": eos_id,
        "text_field": text_field,
        "num_docs": builder.num_docs,
        "num_tokens": builder.num_tokens,
        "source_files": [path.name for path in files],
    }
    meta_path = bin_path.with_suffix(".json")
    meta_tmp = bin_path.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_path)
    return metadata
