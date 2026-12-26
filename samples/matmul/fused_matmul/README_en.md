# Fused MatMul

This is a fused matrix multiplication operator implemented based on CANNBot-DSL, fusing Add / Mul / GELU / ReLU element-wise epilogues on top of the Cube matrix multiplication, supporting the fp32 output case, and targeting Ascend NPU.

The computation formula is as follows:

$$
C[M,N] = \mathrm{act}(A[M,K] @ B[N,K]^T + add[N]) * mul[N]
$$

Here, `act` ∈ {none, relu, gelu(tanh approximation)}, and `add` / `mul` are optional per-column vectors; the four fusion features can be combined arbitrarily. The numerical semantics are benchmarked against built-in `fused_matmul_gelu` (gelu-tanh constants 0.044715 / -1.5957691).

| Feature and Constraint | Description |
| :--------- | :--- |
| Data type | Inputs fp16/bf16; output is the same dtype as the input or fp32 (`out_dtype` case) |
| Fused epilogue | Add (per-column) / Mul (per-column) / GELU (tanh) / ReLU, in any combination |
| transpose | In-kernel supports only transpose_a=False and transpose_b=True |
| Inputs | 2D contiguous matrices, with add/mul as (N,) vectors |
| Shape range | M, N, and K are all 16~16384, supporting unaligned tail blocks |
| Multi-core parallelism | AIC sliding-window multi-core scheduling + AIV epilogue, in a single mixed kernel |
| Inter-core pipeline | The cv_ub cross-core RingBuffer selects 1/2 Buffers based on the UB capacity and passes FP32 intermediate results tile by tile |
| Supported architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

## Implementation Structure

Within a single mixed kernel, two paths are separated by host-side compilation-time `const_expr` (one copy of the code):

- **Cube path** (act∈{none,relu} and no mul): when add exists, copy through `GM → L1 → BIAS` and fuse the Bias at MMAD initialization; the result is output through `L0C → FIXPIPE (ReLU optional) → GM`.
- **Cube-Vector path** (GELU or mul): the AIC computes MMAD, hands over to the AIV through the cross-core UB RingBuffer (FP32, 1/2 Buffer) to perform `add → act → mul → cast`, and then writes GM.

The data flow of the Cube segment is GM → L1 (MTE2, nd2nz, L2 cache control) → L0A/L0B (MTE1) → MMAD (M) → L0C; the host-side `FusedMatmulTiling` reuses the `MatmulTiling` model, constrains the basic block by the Vector UB capacity (base_m≥32 and BM×BN≤UB budget), and corrects the inter-core load imbalance in tail rounds. For implementation details, see `fused_matmul.py`.

## Quick Start

```python
import torch
import torch_npu
from fused_matmul import fused_matmul

M, K, N = 1024, 1024, 1024
dtype = torch.float16

a = torch.randn(M, K, dtype=dtype).npu()      # (M, K)
b = torch.randn(N, K, dtype=dtype).npu()      # (N, K)
add = torch.randn(N, dtype=dtype).npu()       # (N,)
mul = torch.randn(N, dtype=dtype).npu()       # (N,)

# gelu(a @ b^T + add) * mul
c = fused_matmul(a, b, add=add, mul=mul, activation="gelu")

# fp32 output case
c32 = fused_matmul(a, b, activation="relu", out_dtype=torch.float32)
```

Parameters of `fused_matmul()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | (M, K) | fp16/bf16 | Left matrix |
| `b` | (N, K) | fp16/bf16 | Right matrix |
| `add` | (N,) | fp16/bf16 | Per-column addition term (optional) |
| `mul` | (N,) | fp16/bf16 | Per-column multiplication term (optional) |
| `activation` | - | - | `"none"` / `"relu"` / `"gelu"` (tanh approximation) |
| `out_dtype` | - | - | `None` (same as input) / `torch.float32` |
| Return value `c` | (M, N) | Same as input or fp32 | Fused computation result |

## Precision Test

The test code is located in `test/matmul/fused_matmul/test_fused_matmul.py`, driven by pytest. Run the following command:

```bash
pytest test/matmul/fused_matmul/test_fused_matmul.py -v
```

The 11 NPU precision cases are designed as 1 normal scenario (aligned), 2 network shapes (unaligned token counts), 6 typical shapes
(large-matrix M/N/K tail blocks, Add/Mul mixed with the input dtype, and small-size boundaries such as small M, short N, and single-tile tail blocks),
and 2 performance shapes, covering fused functions, FP16/BF16/FP32 outputs, and unaligned tail blocks; there are also 15 host-side cases
(tiling budget, precision assertions, and input validation).
The golden uses a standalone Torch FP64 implementation, and the precision standard is
`max(abs(actual - golden)) < 1e-2 * max(max(abs(golden)), 1.0)`.

## Performance Data

The performance comparison between the fused_matmul operator implemented based on CANNBot-DSL and built-in on some cases is as follows:

![fused_matmul_perf_compare](../../../docs/figures/fused_matmul.png)

Test conditions: Ascend 950PR&950DT series products, with FP16 input and output; with the same inputs, the sample uses AOT and built-in uses ACLGraph; L2 is cleared before each call, msprof collects Kernel Duration, and the median of 15 repetitions is taken.
