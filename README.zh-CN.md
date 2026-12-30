# Lean Tensor Layout · NVFP4 缩放布局核验

把 TorchAO 的 NVFP4 缩放表交给 CUTLASS 批量矩阵运算前，逐项核对来源与读取地址。

[English](README.md) · [只检查形状](#没有权重也能检查形状) · [重新采集](#在-cpu-上重新采集) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **输入全 1 向量，192 行结果全部相同。换用接收方的缩放地址解码同一份 FP4 数据，却有 5,376 个系数改变。**

实测在 CPU 上对形状为 `[2, 96, 64]` 的张量运行 TorchAO 0.16.0，再调用 CUTLASS 4.2.0 的 C++ 主机端布局。两种排法均分配 1,024 个缩放字节，字节值之和均为 53,376。TorchAO 自己往返编解码也得到与未重排版本相同的全部系数。但把矩阵拼在一起再重排，会把第 2 个矩阵的首个缩放因子写到字节 **12**，接收方去字节 **512** 读取。

改成逐个矩阵重排后，384 个错位的有效缩放因子全部恢复。这组实验检验两套布局在指定接口上的兼容条件。没有运行 GPU 内核，也不据此认定任一上游库自身有缺陷。

## 离线复验

在仓库根目录使用 [Lean 4.35.0](lean-toolchain) 和 Python 3.10 以上版本。离线复验只依赖 Lean 发行版和 Python 标准库。

```sh
lake build
python3 -S scripts/verify.py examples/good.json

# 已证明的反例，预期退出 1
python3 -S scripts/verify.py examples/bad.json
```

| 记录 | B × N × K | 写入方式 | 改变的缩放因子 | 改变的系数 | 退出码 |
|---|---|---|---:|---:|---:|
| [基线](examples/baseline.json) | 2 × 128 × 64 | 合并矩阵 | 0 | 0 | 0 |
| [直接交接](examples/bad.json) | 2 × 96 × 64 | 合并矩阵 | 384 | 5,376 | 1 |
| [修正](examples/good.json) | 2 × 96 × 64 | 逐矩阵 | 0 | 0 | 0 |
| [K 跨两个瓦片](examples/alternate.json) | 1 × 33 × 80 | 合并矩阵 | 0 | 0 | 0 |

从反例的 `firstLive` 开始看。矩阵 1、第 0 行、第 0 组需要来源标签 385，实际从地址 512 读到第 32 行的标签 513。缩放编码从 56 变成 64，首个系数从 1 变成 2。`firstCoefficient1024` 中的 `[1, 0, 0, 1024, 2048]` 分别是矩阵、行、K 轴列号、原系数和实际系数。坐标从 0 起算，系数按 2⁻¹⁰ 为单位记录。

**全 1 输入为什么漏检？** 这组可重复生成的测试权重中，每个受影响的 16 元素块都有 14 个非零 FP4 数，正负抵消。零乘上不同的缩放值，结果仍然为零。未受影响的矩阵贡献 96 个非零行输出。[联合证明](tests/pair.lean.in)确认两份记录的 FP4 载荷、原缩放表和接收端地址完全一样。反例证书进一步证明全 1 输入的所有行结果相等，并推导出变化的系数总数。

## 没有权重也能检查形状

```sh
python3 -S scripts/shape.py 32 4096 4096
# 空间大小相同，读取地址冲突，预期退出 1
python3 -S scripts/shape.py 2 96 64
```

参数依次为批大小 B、每个矩阵行数 N、FP4 列数 K。每维取 1 到 2³¹ − 1 之间的整数，K 须被 16 整除。[布局定理](TensorLayout/Layout.lean)适用于任意正整数 B、N 和 K/16。

- 先将 B 和 N 合并再重排，恰好在 B = 1 或 N 是 128 的倍数时，保持每个有效缩放地址不变。
- 当地址有冲突，且 B × (向上取整到 128 倍数后的 N − N) < 128 时，仅检查分配大小会漏检。例如 B = 2、N = 96 时，每个矩阵差 32 行，合计差 64 行。

命令会调用 Lean 核验几何结论。可用 `--write NEW.lean` 保存证明。这里检查的是自然数地址公式，设备支持的维度、对齐、索引位宽以及实际内存内容还需另查。

## 保存和核对证书

```sh
work=$(mktemp -d)
python3 -S scripts/verify.py examples/good.json --write "$work/Good.lean"
python3 -S scripts/verify.py examples/good.json --verify "$work/Good.lean"
```

反例也支持这两个命令，均预期退出 1。退出码 0 表示满足交接约束，1 表示 Lean 已核验违例，2 表示输入、工具或证书错误。`verified: true` 说明 Lean 内核已核验证书，反例也可以为真。[核验器](scripts/verify.py)把原文件的 SHA-256 绑定到证明，重新生成证书并逐字节比较，只将新生成的代码交给 `lean --trust=0`。文件多一个换行，原证书就会失效。证书含有权重和缩放表，应按原数据的保密级别保存。

## 在 CPU 上重新采集

已在 Linux x86-64、Python 3.13、GCC 11.5 和以下锁定版本上实测。PyTorch 用 CPU 版本，NVIDIA 软件包只取 CUTLASS 与 CUDA 头文件。采集器跳过 TorchAO 的可选编译扩展，并检查安装版本及三个上游源文件的摘要。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-torch.txt
.venv/bin/python -m pip install --no-deps -r requirements-headers.txt
work=$(mktemp -d)
.venv/bin/python scripts/capture.py "$work/runs"
cmp examples/bad.json "$work/runs/bad.json"
```

[采集器](scripts/capture.py)调用 [TorchAO NVFP4Tensor](https://github.com/pytorch/ao/blob/v0.16.0/torchao/prototype/mx_formats/nvfp4_tensor.py#L125-L250) 的普通和重排路径，再把不同的来源编号交给 [to_blocked](https://github.com/pytorch/ao/blob/v0.16.0/torchao/prototype/mx_formats/utils.py#L32-L73)，逐字节核对标签与实际缩放表。[C++ 适配器](scripts/cutlass_sfb.cpp)调用 [Sm1xxBlockScaledConfig&lt;16&gt;::tile_atom_to_shape_SFB](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/detail/sm100_blockscaled_layout.hpp#L41-L98)，取操作数 B 的每个缩放组的地址，包括填充区，并核对组内 16 个位置都指向同一地址。最后 PyTorch 按这些地址读取缩放因子，调用普通路径解码相同的 FP4 载荷。

也可以提供自己导出的连续、小端 FP32 文件，维度顺序为 B × N × K。以下命令逐个矩阵重排。分配长度一致时，可换成 `--policy flat` 走 TorchAO 的三维转换路径。无法构造目标形状时，采集命令退出 2。

```sh
work=$(mktemp -d)
.venv/bin/python scripts/capture.py "$work/custom" --shape 2 96 64 \
  --policy batch --weights-f32 weights.f32
python3 -S scripts/verify.py "$work/custom/sample.json"
```

省略 `--weights-f32` 即产生固定测试权重。每份记录最多包含 8 个 512 字节的缩放瓦片。更大的矩阵可以先用形状命令检查，再根据边界取小规模样本重现。

## 证明范围

- [Layout](TensorLayout/Layout.lean) 证明补齐后的 B × N × (K/16) 坐标与每个物理字节一一对应。一个瓦片有 128 行、每行 4 个缩放值。相隔 32 行的四个四字节组组成一个连续的 16 字节段。
- [Audit](TensorLayout/Audit.lean) 和 [sound](TensorLayout.lean) 从逐坐标检查推导整个物理缓冲区的性质。有效位置必须同时满足来源标签正确、缩放字节正确。本项目额外要求填充区标签和字节都为零。即使缩放值重复，`Valid.flat_owners_iff` 仍能判定合并重排是否保留了来源。
- [Projection](TensorLayout/Projection.lean) 证明通过检查时，任意整数输入下每个系数和行点积相等。两端共用低半字节在先的 FP4 数据，采用 E2M1 与非负有限 E4M3 的精确乘积，未引入额外的全张量缩放。
- [Collision](TensorLayout/Collision.lean) 对所有错位组具有相同且和为零的 16 个 FP4 编码的情况，证明全 1 输入仍相等，并推导变化的系数总数。所有证书都检查缩放字节和及改变的缩放值个数。其他输入的附加诊断计数以生成的定理为准，没有对应定理的字段由 Python 计算。

其他导出器也可以生成[相同格式的记录](docs/format.md)。核验信任采集过程、整数解码、两次操作的来源及按标签重放时的数据流向。证明从量化后的字节开始，未覆盖 FP32 量化误差、实际设备访存、浮点累加舍入和模型端到端质量。填充要求属于本地交接约定。

运行 `scripts/check.sh` 可构建、运行 `leanchecker`、审计公理、核验正反证书和联合证明，并测试畸形输入和受控修改。`scripts/check.sh --live` 还会重新采集，比较 2,032 对 FP4 与缩放编码的解码结果，实测 368 次跨瓦片边界的 CPU 交接，并额外用 Lean 复验其中 11 次。上述组合中有 48 次布局不兼容。
