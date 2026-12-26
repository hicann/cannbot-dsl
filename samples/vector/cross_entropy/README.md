# Cross Entropy loss / LSE

Ascend 950PR&950DT系列产品（dav-3510）的逐行交叉熵前向和显式反向样例，使用 CANNBot-DSL SIMD 向量接口。

```python
from samples.vector.cross_entropy.cross_entropy import (
    cross_entropy_forward,
    cross_entropy_backward,
)

loss, lse = cross_entropy_forward(logits, target)
dlogits = cross_entropy_backward(logits, target, grad_loss, lse)
# 缓冲可复用时，直接覆盖传入的 logits
dlogits = cross_entropy_backward(logits, target, grad_loss, lse, inplace=True)
```

## 接口

```python
cross_entropy_forward(
    logits, target, *, ignore_index=-100, out=None, tile_size=16384, core_num=None
) -> (loss, lse)

cross_entropy_backward(
    logits, target, grad_loss, lse, *, ignore_index=-100,
    inplace=False, out=None, tile_size=16384, core_num=None
) -> dlogits
```

| 参数 | 形状 / 类型 | 说明 |
| --- | --- | --- |
| `logits` | `[N,V]`，BF16、FP16、FP32 | 连续 NPU 张量，V 在 `[1, 2**31-1]` |
| `target` | `[N]`，INT32、INT64 | 正确类别下标或 `ignore_index` |
| `loss` | `[N]`，FP32 | 每行交叉熵 |
| `lse` | `[N]`，FP32 | 每行 `log(sum(exp(logits)))`，供反向使用 |
| `grad_loss` | `[N]`，FP32 | 调用方提供的逐行上游梯度，可包含监督权重及归一化因子 |
| `dlogits` | 与 logits 同形状、同类型 | 对 logits 的梯度 |
| `out`（前向） | `(loss, lse)` | 可选，直接写入两个调用方缓冲 |
| `out`（反向） | 与 logits 同形状、同类型 | 可选，可完全同址复用 logits；部分重叠拒绝 |
| `inplace` | bool | 默认 false，true 时覆盖 logits；与反向 `out` 互斥 |
| `tile_size` | 64～16384 的 64 倍数 | 词表分块容量；FP32 自动限制到 8192 |
| `core_num` | 正整数或 None | 可选向量核上限，默认沿用当前设备 / stream 配额 |

所有张量位于同一设备。输入可以是具有非零 storage offset 的连续视图。N 可以为零。
调用使用当前设备 stream。输入需 detach，反向由调用方显式执行。

## 计算和存储

前向对每行词表分块扫描，FP32 维护在线最大值和指数和。新块最大值改变时，先按 `exp(old_max-new_max)` 缩放已有指数和，再合入当前块。全为 `-inf` 的块对指数和贡献为零。双缓冲提前搬入下一词表块，每行独立计算。前向分别写出 FP32 LSE 和 `(maximum-logits[target])+log(total)`，在 loss 中先消去 logits 的公共偏移，再加对数归一化项。

反向读取传入的 FP32 LSE，按 `(exp(logits-LSE)-one_hot(target))*grad_loss` 进行 FP32 计算，最后一次舍入到输出类型。它可以直接覆盖同址的 logits。忽略标签的 loss 和梯度为零，即使该行上游梯度是 NaN；LSE 仍照常计算。越界且非忽略标签的 loss 和梯度输出 NaN。

前向只分配两个 FP32 `[N]` 输出，不生成完整 `[N,V]` 的 log_prob 或 probability。设备中间值保存在固定容量 UB / 寄存器中。以 `[512,155648]` BF16 为例，完整 log_prob 为 152 MiB，LSE 为 2 KiB。

算子接收 logits，调用方负责其生命周期。需要省掉跨前反向保留 logits 时，外层保存 hidden states、投影权重、标签及 LSE，在反向重新计算 logits，再调用本样例的显式反向。

当前接口适用于无类别 weight、无 label smoothing、无 z-loss 的整数标签场景。输出逐行 loss，调用方完成 sum / mean 及词表并行通信。本样例使用独立 Python 函数，自动求导和 `torch.compile` 注册属于调用方集成工作。

## 测试

先按[环境准备](../../../docs/zh/guide/getting-started/environment.md)安装 CANN、CANNBot-DSL、PyTorch 和 TorchNPU。在仓库根目录运行

```bash
python3 -m pytest test/vector/cross_entropy/test_cross_entropy.py -x -q
python3 test/vector/cross_entropy/benchmark_cross_entropy.py \
    --rows 128 512 --vocab 155648 --output /tmp/cross_entropy_perf.json
# 只需 CPU PyTorch 和 NumPy，即可生成可分享的二进制 golden
python3 test/vector/cross_entropy/generate_golden.py /tmp/cross_entropy_golden
# 增加 BF16 的完整大词表用例
python3 test/vector/cross_entropy/generate_golden.py /tmp/cross_entropy_golden_large \
    --large-rows 128 512
```

精度测试使用固定 seed=42 的 CPU FP64 golden。覆盖三种浮点类型、两种标签类型、空 batch、单类别、非整块词表、大词表、忽略 / 越界标签、FP32 上游梯度、偏移 LSE、连续输出视图、原地反向及非法缓冲拒绝。loss / LSE 容限为绝对误差 `1e-4`，梯度容限见测试。

Golden 生成器输出原始输入、逐行 loss / LSE、FP32 上游梯度及 dlogits，并在 `manifest.json` 记录形状、类型和 SHA256。所有文件按小端行优先方式保存，BF16 使用 16 位原始位型。反向参考读取落盘的 FP32 LSE，从而检验显式反向接口的实际契约。

性能脚本需在空闲设备运行，记录 NPU event 的接口延迟中位数，包括可能的下发间隔。旧接口还输出完整 log_prob，两个接口的输出存储不同。CE-only 时间不包含 LM head、dHidden 或 dWeight GEMM。
