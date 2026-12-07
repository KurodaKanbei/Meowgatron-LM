<p align="center">
  <img src="assets/meowgatron.svg" alt="Meowgatron-LM，一只橘猫和一个小小的训练内核" width="900">
</p>

Meowgatron-LM 是一个从 PyTorch native 起步的大模型训练框架，希望为国产卡提供简洁、易用的开源训练实现。
同一份模型和训练代码运行在 NVIDIA GPU 与 Ascend NPU 上，用实验比较精度和性能。

我们遵循 **least necessary** 原则：只实现当前需要的能力，一点点做加法。

## 开始训练

默认配置训练约 0.91B 的 Meow Transformer，使用 FineWeb-Edu 10BT、GPT-2 tokenizer 和 bf16 混合精度。
模型、batch、学习率等配置都在 [configs/meow.yaml](configs/meow.yaml) 中调整。

使用 Python 3.10+，准备好对应设备的运行环境，选择一项安装：

```bash
# NVIDIA GPU
python -m pip install -e '.[cuda]'

# Ascend NPU（需要配套的 torch、torch_npu、CANN 与驱动）
python -m pip install -e '.[npu]'
```

按[数据准备](docs/data.md)下载语料和 tokenizer，指定数据目录并离线预处理为 `MMIDIDX` 格式的 `.bin`/`.idx` 文件（也支持直接复用已有的 `.bin`/`.idx` 数据集，将 `data.prefix` 指向对应前缀即可）：

```bash
export MEOWGATRON_DATA_ROOT=/path/to/meowgatron-data

python -m examples.prepare_data \
  --input "$MEOWGATRON_DATA_ROOT/fineweb-edu-10bt/sample/10BT" \
  --tokenizer "$MEOWGATRON_DATA_ROOT/tokenizers/gpt2/tokenizer.json" \
  --output "$MEOWGATRON_DATA_ROOT/fineweb-edu-10bt/tokens"
```

在 YAML 中设置 `device`，NVIDIA GPU 使用 `cuda:0`，Ascend NPU 使用 `npu:0`。默认八卡运行 TP2 × PP2 × DP2 + VPP2，开启 P2P overlap 与四卡词表并行（词表向上对齐到 `50304`），DataLoader 使用 `num_workers: 2` 异步预取。

```bash
torchrun --standalone --nproc_per_node=8 -m examples.meow --config configs/meow.yaml
```

单卡训练时把全部 16 层放在本卡。

```bash
python -m examples.meow --config configs/meow.yaml \
  distributed.data_parallel_size=1 'distributed.pipeline_layout=[16]' \
  distributed.virtual_pipeline_size=1 distributed.tensor_parallel_size=1 \
  distributed.overlap_p2p=false distributed.vocab_parallel=false
```

各进程按 `LOCAL_RANK` 绑定设备。
`global_batch_size = micro_batch_size × DP × 梯度累积次数`。

`data_parallel_size`、`tensor_parallel_size`、`pipeline_layout` 和 `virtual_pipeline_size` 分别配置 DP、TP、PP 各 chunk 层数和每卡 chunk 数，启动时校验 `DP × PP × TP == 总进程数`。
普通 PP4 设置为 `data_parallel_size: 2`（八卡）、`pipeline_layout: [4, 4, 4, 4]`、`virtual_pipeline_size: 1`、`tensor_parallel_size: 1`、`overlap_p2p: false` 和 `vocab_parallel: false`。

`recompute` 可选 `none`、逐层重算的 `full`，
或通过 `recompute_modules` 选择区域的 `selective`。可选 `attention`（attention core）、
`norm`（block 内两处 RMSNorm）、`mlp_act`（GELU）和 `mlp`（整个 MLP）。
可以组合；`mlp` 已包含 `mlp_act`。

续训沿用保存时的模型、batch 和并行配置，在 YAML 中填写 checkpoint 路径后，用相同命令启动：

```yaml
checkpoint:
  interval: 1000
  resume: /path/to/run/checkpoint
```

`interval` 按参数更新次数计数，设为 `null` 时仅在正常结束时保存；从头训练将 `resume` 设为 `null`。
每次保存都保留历史 checkpoint。模型并行（PP 或 TP）训练的 `resume` 指向 `checkpoint/` 时恢复最新一步，也可指定 `checkpoint/step-N/` 恢复历史步；单卡或纯 DP 对应 `checkpoint.pt` 和 `checkpoint-step-N.pt`。
恢复会新建输出目录，日志的 step 和累计 token 数接续原值。
`training.max_steps` 是累计更新终点，设为 `null` 时训练到数据耗尽。
数据分配与读取位置的恢复见[数据准备](docs/data.md#样本语义)。

用 TensorBoard 查看 loss、iteration time 和吞吐：

```bash
tensorboard --logdir runs
```
