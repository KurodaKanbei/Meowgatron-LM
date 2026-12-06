# 数据准备

第一版使用 **FineWeb-Edu 的 sample-10BT** 与 **GPT-2 tokenizer**。
数据下载与分词都在训练之前一次性完成，运行实验时只通过 `mmap` 读取本地 `.bin`/`.idx` 文件。

## 来源与固定版本

| 内容 | 来源 | Revision |
|---|---|---|
| 英文预训练文本 | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| GPT-2 byte-level BPE | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |

sample-10BT 共 14 个 Parquet 分片，约 26.56 GiB，包含 9,672,101 篇文档。
GPT-2 原始词表大小为 50,257（`<|endoftext|>` ID 为 50,256）；默认配置 `configs/meow.yaml` 将模型 `vocab_size` 向上对齐到 128 的倍数 `50304`，数据文件里的真实 token ID 仍位于 `0..50256`。

数据许可、署名和适用条款见 FineWeb-Edu 数据卡；tokenizer 来源及许可见 GPT-2 模型卡。

## 下载与离线预处理

先安装下载工具，然后选择有足够容量的存储位置下载原始文本与 tokenizer：

```bash
python -m pip install huggingface_hub
export MEOWGATRON_DATA_ROOT=/path/to/meowgatron-data

hf download HuggingFaceFW/fineweb-edu \
  --repo-type dataset \
  --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
  --include 'sample/10BT/*.parquet' README.md \
  --local-dir "$MEOWGATRON_DATA_ROOT/fineweb-edu-10bt"

hf download openai-community/gpt2 \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --include tokenizer.json tokenizer_config.json vocab.json merges.txt README.md \
  --local-dir "$MEOWGATRON_DATA_ROOT/tokenizers/gpt2"
```

接着运行离线预处理脚本，把 `.parquet` 或 `.jsonl` 文本多进程分词为标准 **MMIDIDX** 格式的 `.bin` / `.idx` 文件：

```bash
python -m examples.prepare_data \
  --input "$MEOWGATRON_DATA_ROOT/fineweb-edu-10bt/sample/10BT" \
  --tokenizer "$MEOWGATRON_DATA_ROOT/tokenizers/gpt2/tokenizer.json" \
  --output "$MEOWGATRON_DATA_ROOT/fineweb-edu-10bt/tokens"
```

常用参数：`--input` 支持单个或多个 `.parquet`/`.jsonl` 文件或目录；`--text-field` 指定文本列名/键名（默认 `text`）；`--eos-token` 指定文档结尾追加的 EOS token（默认 `<|endoftext|>`）；`--workers` 指定并行分词进程数。预处理严格按输入文件名和文档顺序合并输出。

FineWeb-Edu sample-10BT 预处理后共 **9,672,101 篇文档、9,953,989,333 个 token**：
- `tokens.bin`：连续 token ID 数组（词表 `< 65500` 时自动使用 `uint16`，否则 `int32`），约 **18.54 GiB**；
- `tokens.idx`：标准 `MMIDIDX` 二进制文档索引（34 字节头 + `sequence_lengths`、`sequence_pointers`、`document_indices`），约 **185 MiB**；
- `tokens.json`：可选元信息（`dtype`、文档数、token 数、源文件列表）。

如果手里已经有符合 `MMIDIDX` 格式的 `.bin`/`.idx` 数据集，可直接将 YAML 中的 `data.prefix` 指向该前缀（支持相对 `data.root` 或绝对路径），不要求存在 `.json`。

默认 YAML 通过 `data.root: ${oc.env:MEOWGATRON_DATA_ROOT,../data}` 与 `data.prefix: fineweb-edu-10bt/tokens` 定位数据文件，预期目录结构如下：

```text
meowgatron-data/
├── fineweb-edu-10bt/
│   ├── sample/10BT/
│   │   ├── 000_00000.parquet
│   │   └── ...
│   ├── tokens.bin
│   ├── tokens.idx
│   └── tokens.json
└── tokenizers/gpt2/
    └── tokenizer.json
```

实验还会读取可选的 `tokens.json` 和 `manifest.json`，将源文件列表与 revision 记录到 `run.json`。

## 样本语义

1. 预处理按文件名排序读取 `.parquet`/`.jsonl`，保留文件内的文档顺序，用本地 tokenizer 编码 `text` 并在每篇文档末尾追加一个 EOS，连续写入 `tokens.bin`，同时在 `tokens.idx` 记录每篇文档的长度与字节偏移。
2. 训练时通过 `np.memmap` 只读映射 `tokens.bin`，同一节点上的多个 rank 和 DataLoader worker 共享 OS page cache，按样本编号 $i$ 直接切片长度为 `seq_len + 1` 的窗口 `tokens[i * seq_len : i * seq_len + seq_len + 1]`。
3. `inputs = window[:-1]`，`targets = window[1:]`，标签只在这里错位一次；相邻窗口前进 `seq_len` 个 token，保持预测目标连续。

窗口允许跨文档，EOS 标记边界；attention 使用普通 causal mask。
末尾不足一个窗口的 token 和不足一个完整 global batch 的样本不参与更新。
当前只准备训练数据，不划分 eval，不做 shuffle；默认通过 `data.num_workers: 2` 搭配 `pin_memory` 做后台异步预取。

DP 由 `DistributedSequentialSampler` 按全局样本编号分配：样本 `i` 交给 DP rank `i % DP`，同一条 PP 流水线的各 stage 读取相同样本；各 DP 副本合起来，一次更新与单卡消费完全相同的样本。

checkpoint 中的数据状态只保存一个全局整数 `sample_index`，仅在每次 `optimizer.step()` 真正提交后由主循环推进 `global_batch_size`，不受多 worker 提前预取影响；恢复时 `DistributedSequentialSampler` 从该 `sample_index` 继续切分样本，与连续训练逐样本一致。
