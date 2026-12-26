# Fused Linear Projection and Cross Entropy (Cube → Vector)

An Ascend 950PR&950DT series products CANNBot-DSL sample. The projection tiles of BF16 `X[M,H] @ W[V,H].T` are handed directly to row-wise CE. The forward returns FP32 loss/LSE, and the backward recomputes the projection and returns BF16 `dlogits`, with no need to materialize the FP32 logits matrix.

## Operator Introduction
Valid rows reduce along the vocabulary axis `V`: $z_{ij}=\sum_kX_{ik}W_{jk},\ L_i=\log\sum_je^{z_{ij}},\ \ell_i=L_i-z_{i,t_i},\ d_{ij}=g_i(e^{z_{ij}-L_i}-\mathbf1[j=t_i])$, where `t_i` is the label and `g_i` is the upstream gradient.

Large vocabularies are blocked with `BM=128, BN=256, BK=128`. The FP32 tiles of the Cube L0C are handed through Fixpipe to two Vector UBs in rotation. The forward accumulates shard max/sum/target logits and finalizes, and the backward recomputes tiles and writes `dlogits`. The handoff ring of each Vector core occupies 128 KiB of UB, the forward state occupies 8 KiB, and the backward output occupies 32 KiB (excluding compiler temporary space). M512/V155648 saves a total of 608 MiB of logical write/read of complete logits, which is not the measured HBM traffic. Small vocabularies with a single shard do not call finalize.

## Quick Start (Repository Root Directory, Ascend 950PR&950DT series products)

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
`fused_linear_ce_forward(x, weight, target, mask=None, *, ignore_index=-100)`:

| Parameter / Return Value | Shape | dtype | Description |
| :--- | :--- | :--- | :--- |
| `x`, `weight` | `(M,H)`, `(V,H)` | BF16 | Contiguous input and weight that do not require gradients |
| `target` | `(M,)` | INT32/INT64 | Row-wise labels |
| `mask` | `(M,)` | bool/uint8 | Optional; 0 skips the row |
| `ignore_index` | Scalar | Integer | Defaults to `-100` and skips the label |
| `loss`, `lse` | `(M,)` each | FP32 | Row-wise loss and log-sum-exp, without batch averaging |

`fused_linear_ce_backward(x, weight, target, grad_loss, lse, mask=None, *, ignore_index=-100)`:

| Parameter / Return Value | Shape | dtype | Description |
| :--- | :--- | :--- | :--- |
| `x`, `weight`, `target`, `mask`, `ignore_index` | See forward | See forward | Same as the forward inputs and semantics |
| `grad_loss` | `(M,)` | FP32 | Upstream gradient of each row loss |
| `lse` | `(M,)` | FP32 | Forward result or externally provided LSE |
| `dlogits` | `(M,V)` | BF16 | Gradient of logits, without computing `dX/dW` |

All tensors must be contiguous and on the same device. `M/H/V` must be at least `32/64/256` respectively and aligned accordingly. The explicit functions do not register Torch autograd, and `x/weight` must be detached. When `target=ignore_index` or `mask=0`, loss and `dlogits` are 0, and LSE is still computed. Other out-of-range labels produce NaN. Unaligned tail blocks, FP16, class weights, label smoothing, z-loss, vocabulary parallelism, and non-finite `x/weight` are not verified.

## Accuracy Testing
Run in the repository root directory: `python3 -m pytest test/matmul/fused_linear_cross_entropy/test_fused_linear_cross_entropy.py -x -q`

The 19 parameterized cases cover small-vocabulary CPU FP64, large-vocabulary NPU FP32 full reference, INT32/INT64, mask/ignore/invalid labels, external LSE, uneven shards, L1 fallback/H8192 streaming X, M928 ring buffers, and the geometries of a model `(384/512,1024,155648)`, Llama 3.2 1B `(128,2048,128256)`, and Qwen2.5 7B `(128,3584,152064)`. M128 is the tested row count.

## Performance Data
950PR, CANN 9.2.1, CANNBot-DSL 0.8.4, PyTorch 2.11.0+cpu, TorchNPU 2.11.0.post3. The three-round interleaved A/B of the final source SHA256 `77c91e02e14b610523199f9b4735384ec43790a983ee5915d045d5e53462ca61` is as follows, in µs.

| `(M,H,V)` | Fused F+B | Independent F+B | Same-Round Saving |
| :--- | ---: | ---: | ---: |
| `(384,1024,155648)` | 1441.7 | 2150.3 | **708.6** |
| `(512,1024,155648)` | 1876.8 | 2834.6 | **957.4** |

Both sides precompile and then warm up 3 times and collect the median of 15 NPU events, interleaved over three rounds. The times in the table take the median of the three rounds, and the savings take the median of the same-round differences. API timing includes the dispatch interval and excludes first compilation or `dX/dW`. The independent baseline is the internal class of the in-repo `fused_matmul` plus CE. The `V=155648` in the table exceeds the `N≤16384` limit of its public API, so it is only an exploratory same-shape comparison of the internal class.
