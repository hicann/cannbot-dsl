# 融合线性投影与交叉熵（Cube → Vector）

Ascend 950PR&950DT系列产品 CANNBot-DSL 样例：将 BF16 `X[M,H] @ W[V,H].T` 的投影 tile 直接交给逐行 CE。前向返回 FP32 loss/LSE；反向重算投影并返回 BF16 `dlogits`，无需落地 FP32 logits 矩阵。

## 算子介绍
有效行沿词表轴 `V` 归约：$z_{ij}=\sum_kX_{ik}W_{jk},\ L_i=\log\sum_je^{z_{ij}},\ \ell_i=L_i-z_{i,t_i},\ d_{ij}=g_i(e^{z_{ij}-L_i}-\mathbf1[j=t_i])$，其中 `t_i` 为标签、`g_i` 为上游梯度。

大词表以 `BM=128, BN=256, BK=128` 切块；Cube L0C 的 FP32 tile 经 Fixpipe 交给两块 Vector UB 轮转。前向累积分片 max/sum/目标 logit 并 finalize，反向重算 tile 写 `dlogits`。每个 Vector core 的交接环占 128 KiB UB，前向状态占 8 KiB、反向输出占 32 KiB（不含编译器临时空间）。M512/V155648 省去完整 logits 的逻辑写读共 608 MiB，并非实测 HBM 流量。小词表单分片不调用 finalize。

## 快速开始（仓库根目录，Ascend 950PR&950DT系列产品）

```bash
PYTHONPATH=samples/matmul/fused_linear_cross_entropy python3 - <<'PY'
import torch
import torch_npu
from fused_linear_cross_entropy import fused_linear_ce_forward, fused_linear_ce_backward
M, H, V = 32, 64, 256
x = torch.randn((M, H), dtype=torch.bfloat16, device="npu:0")
w = torch.randn((V, H), dtype=torch.bfloat16, device="npu:0")
target = torch.randint(V, (M,), device="npu:0").to(torch.int32)
target[0] = -100
mask = torch.ones(M, dtype=torch.uint8, device="npu:0")
mask[1] = 0
loss, lse = fused_linear_ce_forward(x, w, target, mask)
grad_loss = torch.full((M,), 1 / M, dtype=torch.float32, device="npu:0")
dlogits = fused_linear_ce_backward(x, w, target, grad_loss, lse, mask)
torch.npu.synchronize()
print(loss.shape, lse.shape, dlogits.shape)
PY
```
`fused_linear_ce_forward(x, weight, target, mask=None, *, ignore_index=-100)`：

| 参数/返回值 | shape | dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `x`、`weight` | `(M,H)`、`(V,H)` | BF16 | 连续且无需梯度的输入与权重 |
| `target` | `(M,)` | INT32/INT64 | 逐行标签 |
| `mask` | `(M,)` | bool/uint8 | 可选；0 跳过该行 |
| `ignore_index` | 标量 | 整数 | 默认 `-100`，跳过该标签 |
| `loss`、`lse` | 各 `(M,)` | FP32 | 逐行损失及 log-sum-exp，不做批量平均 |

`fused_linear_ce_backward(x, weight, target, grad_loss, lse, mask=None, *, ignore_index=-100)`：

| 参数/返回值 | shape | dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `x`、`weight`、`target`、`mask`、`ignore_index` | 见前向 | 见前向 | 与前向输入及语义相同 |
| `grad_loss` | `(M,)` | FP32 | 每行损失的上游梯度 |
| `lse` | `(M,)` | FP32 | 前向结果或外部提供的 LSE |
| `dlogits` | `(M,V)` | BF16 | 对 logits 的梯度，不计算 `dX/dW` |

所有张量须连续且同设备；`M/H/V` 分别至少为 `32/64/256` 且按此对齐。显式函数不注册 Torch autograd，`x/weight` 须 detached。`target=ignore_index` 或 `mask=0` 时 loss、`dlogits` 为 0，LSE 仍计算；其他越界标签产生 NaN。未验证非对齐尾块、FP16、类别权重、label smoothing、z-loss、词表并行及非有限 `x/weight`。

## 精度测试
仓库根目录执行：`python3 -m pytest test/matmul/fused_linear_cross_entropy/test_fused_linear_cross_entropy.py -x -q`

19 个参数化用例覆盖小词表 CPU FP64、大词表 NPU FP32 全量参考、INT32/INT64、mask/ignore/非法标签、外部 LSE、不均匀分片、L1 回退/H8192 流式 X、M928 环形缓冲，以及某模型 `(384/512,1024,155648)`、Llama 3.2 1B `(128,2048,128256)`、Qwen2.5 7B `(128,3584,152064)` 的几何形状；M128 是测试行数。

## 性能数据
950PR、CANN 9.2.1、CANNBot-DSL 0.8.4、PyTorch 2.11.0+cpu、TorchNPU 2.11.0.post3。最终源码 SHA256 `77c91e02e14b610523199f9b4735384ec43790a983ee5915d045d5e53462ca61` 的三轮交错 A/B 如下，单位 µs。

| `(M,H,V)` | 融合 F+B | 独立 F+B | 同轮节省 |
| :--- | ---: | ---: | ---: |
| `(384,1024,155648)` | 1441.7 | 2150.3 | **708.6** |
| `(512,1024,155648)` | 1876.8 | 2834.6 | **957.4** |

双方预编译后各预热 3 次、采集 15 次 NPU event 中位数，三轮交错；表中时间取三轮中位数，节省取同轮差值的中位数。API 计时含下发间隔、不含首编译或 `dX/dW`。独立基线为仓内 `fused_matmul` 内部类加 CE；表中 `V=155648` 超过其公开接口 `N≤16384` 的限制，故仅作内部类的同 shape 探索性对比。
