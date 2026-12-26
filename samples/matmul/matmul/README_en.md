# Matmul A16W16

This is a non-quantized matrix multiplication operator implemented based on CANNBot-DSL, supporting float16 and bfloat16 data types, targeting Ascend NPU. This directory contains two implementations: the basic scheduling and the Stream-K (DPSK) scheduling.

| Implementation | Python API | Description |
| :--- | :---------- | :--- |
| `matmul.py` | `matmul()` | Adaptive sliding-window multi-core scheduling |
| `matmul_streamk.py` | `matmul_streamk()` | DP + SK hybrid scheduling, suitable for small MN and large K scenarios |

## Basic Implementation

The computation formula is as follows:

$$
C[M,N] = A[M,K] @ B[N,K]^T
$$

| Feature and Constraint | Description |
| :--------- | :--- |
| Data type | float16, bfloat16 (A/B/C consistent) |
| transpose | Currently in-kernel supports only transpose_a=False and transpose_b=True |
| Inputs | 2D contiguous matrices |
| Multi-core parallelism | Adaptive sliding-window multi-core scheduling |
| L2 cache | Adaptively enabled or disabled based on matrix reuse |
| Supported architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

The operator derives baseM/baseN/baseK, L1/L0 partitioning, and double buffer parameters through host-side tiling, and the device kernel uses adaptive sliding-window multi-core scheduling + an L1/L0 ping-pong pipeline, with the data flow GM → L1 (MTE2) → L0A/L0B (MTE1) → MMAD (M) → L0C → GM (FIXPIPE). For implementation details, see `matmul.py`.

## Quick Start

```python
import torch
import torch_npu
from matmul import matmul

M, K, N = 1024, 1024, 1024
dtype = torch.float16

a = torch.randn(M, K, dtype=dtype).npu()   # (M, K)
b = torch.randn(N, K, dtype=dtype).npu()   # (N, K)

c = matmul(a, b, transpose_a=False, transpose_b=True)
```

Parameters of `matmul()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | (M, K) | float16/bfloat16 | Left matrix |
| `b` | (N, K) | float16/bfloat16 | Right matrix |
| `transpose_a` | - | bool | Whether the left matrix is transposed (currently in-kernel supports only False) |
| `transpose_b` | - | bool | Whether the right matrix is transposed (currently in-kernel supports only True) |
| Return value `c` | (M, N) | float16/bfloat16 | Matrix multiplication result, with the same dtype as the input |

## Precision Test

The test code is located in `test/matmul/matmul/test_matmul.py`, driven by pytest. Run the following command:

```bash
pytest test/matmul/matmul/test_matmul.py -v
```

It contains 6 shape groups × 2 dtypes = 12 cases, compared with the CPU golden (fp32 accumulation): 1 normal scenario group (aligned),
2 network shape groups (LLM linear layers, unaligned token counts), 2 typical shape groups (M/K/N tail blocks), and 1 performance shape group.

## Performance Data

The performance comparison between the matmul operator implemented based on CANNBot-DSL and the basic template of the built-in matmul operator in the CANN package on some cases is as follows:

![matmul_perf_compare](../../../figures/matmul.png)

## Stream-K Implementation

The Stream-K implementation uses DP + SK hybrid scheduling:

- **DP tiles** (tiles divisible by the core count): each AIC core independently computes the complete K dimension, and results are directly written back to output GM. The pure DP path enables slide window scheduling (WINDOW_LEN=4) and row reversal, so that adjacent cores share the same row of the B matrix, improving the L2 hit rate.
- **SK tiles** (tail tiles that cannot be divided evenly): split along the K dimension, with multiple AIC cores computing partial K segments respectively, and results written to workspace GM.
- **AIV reduce**: AIV cores read the partial sums of each K segment from the workspace, accumulate in fp32, cast back to the input dtype, and write back to output GM.

The data flow is GM → L1 (MTE2, nd2nz, L2 cache control) → L0A/L0B (MTE1) → MMAD (M) → L0C → GM (FIXPIPE). The AIV reduce data flow is workspace GM → UB (MTE3) → add (V) → cast → output GM (MTE3). For implementation details, see `matmul_streamk.py`.

| Feature and Constraint | Description |
| :--------- | :--- |
| Data type | float16, bfloat16 (A/B/C consistent) |
| transpose | Currently in-kernel supports only transpose_a=False and transpose_b=False |
| Inputs | 2D contiguous matrices |
| Multi-core parallelism | DP (Data Parallel) + SK (Split-K) hybrid scheduling |
| Scheduling strategy | AIC handles DP/SK tile computation, and AIV handles workspace reduce |
| L2 cache | Adaptively enabled or disabled based on matrix reuse |
| Sliding window | The pure DP path enables slide window + row reversal |
| Supported architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

### Quick Start

```python
import torch
import torch_npu
from matmul_streamk import matmul_streamk

M, K, N = 1024, 8192, 1024
dtype = torch.float16

a = torch.randn(M, K, dtype=dtype).npu()   # (M, K)
b = torch.randn(K, N, dtype=dtype).npu()   # (K, N)

c = matmul_streamk(a, b, transpose_a=False, transpose_b=False)
```

Parameters of `matmul_streamk()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | (M, K) | float16/bfloat16 | Left matrix |
| `b` | (K, N) | float16/bfloat16 | Right matrix |
| `transpose_a` | - | bool | Whether the left matrix is transposed (currently in-kernel supports only False) |
| `transpose_b` | - | bool | Whether the right matrix is transposed (currently in-kernel supports only False) |
| Return value `c` | (M, N) | float16/bfloat16 | Matrix multiplication result, with the same dtype as the input |

### Precision Test

The test code is located in `test/matmul/matmul/test_matmul_streamk.py`, driven by pytest. Run the following command:

```bash
pytest test/matmul/matmul/test_matmul_streamk.py -v
```

It contains 5 shape groups × 2 dtypes = 10 cases, compared with the CPU golden (fp32 accumulation): 1 normal scenario group (aligned),
1 network shape group (linear layers in the Decode stage), 2 typical shape groups (DP+SK hybrid scheduling, thin-and-long grids with N tail blocks),
and 1 performance shape group (large-K pure Stream-K). The precision tolerance is a relative error `< 1e-2 * max(|ref_max|, 1.0)`.

### Performance Data

The performance comparison between the `matmul_streamk` operator implemented based on CANNBotDSL and the built-in torch_npu matmul operator in the CANN package on 100 pure SK cases is as follows:

![matmul_streamk_perf_compare](../../../figures/matmul_streamk.png)

Test conditions: 100 pure Stream-K shapes (small MN and large K, with the MN tile count ≤ 16 and K ≥ 8192), msprof collects Task Duration (each shape repeated 10 times taking the min), with fp16 input and output.

| Speedup range | Case count |
| :--------- | :----: |
| < 0.8 | 4 |
| 0.8 ~ 0.9 | 11 |
| ≥ 0.9 | 85 |

DSL is faster than torch_npu on 42/100 cases, with a geomean speedup of 0.968. DSL has a significant advantage in small M+N scenarios (for example, M=37,N=32, up to 1.22x) and a disadvantage in degenerate shapes with M or N=1.
