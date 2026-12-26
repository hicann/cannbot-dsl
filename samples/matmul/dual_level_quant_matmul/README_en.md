# DualLevelQuantMatmul MXFP4

This is the dual-level scale MXFP4 matmul operator implemented based on CANNBot-DSL, targeting Ascend NPUs.
It uses ND input A and the FRACTAL_NZ weight B, and supports float16 and bfloat16 outputs with optional
float32 Bias.

## Operator Description

Every 32 FP4 data points along the K axis share one Level1 E8M0 Scale, and every 512 data points share one
Level0 FP32 Scale. The Cube uses the Level1 Scale to compute the FP32 partial result of each Level0 group,
and the Vector then applies the Level0 row and column scales, accumulates across groups, fuses Bias, and converts the output type.

$$
C = \sum_g ((A_g \cdot ScaleA1_g) @ (B_g \cdot ScaleB1_g)^T)
    \cdot ScaleA0_g \cdot ScaleB0_g + Bias
$$

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | A is a float4_e2m1fn_x2 ND Tensor; B is an int8 FRACTAL_NZ Tensor carrying FP4 bytes; the output is float16 or bfloat16 |
| Level0 Scale | ScaleA0 is `(M, ceil(K / 512))`, ScaleB0 is `(ceil(K / 512), N)`, and both are float32 |
| Level1 Scale | float8_e8m0fnu three-dimensional paired-scale Tensor, with the grouping axis length `ceil(K / 64)` and the last axis length 2 |
| transpose | Fixed FT layout: A is non-transposed and B is transposed |
| FP4 Packing | Each byte of the contiguous K axis stores two FP4 elements, and K must be even |
| Input | Two-dimensional A/B, two-dimensional Level0 Scale, and three-dimensional Level1 Scale Tensors |
| Bias | Optional one-dimensional float32 Bias with length N, fused in the Vector post-processing stage |
| Multi-core Parallelism | Adaptive sliding-window multi-core scheduling, edge basic block rebalancing, and final-round re-splitting |
| Cube/Vector Pipeline | FP32 partial results are handed to the Vector for accumulation through cross-core UB buffers, avoiding writing intermediate results back to GM |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

The data flow is `GM -> L1 -> L0A/L0B -> MMAD -> L0C -> UB -> GM`.
The GM -> L1 movement of B keeps the FRACTAL_NZ arrangement, and the Torch layer does not rearrange or pad user inputs.

## Quick Start

```python
import torch
import torch_npu

from dual_level_quant_matmul import npu_dual_level_quant_matmul

M, N, K = 256, 256, 1024
a = torch.randn(M, K, dtype=torch.float16, device="npu")
b = torch.randn(N, K, dtype=torch.float16, device="npu")
a_data, scale_a0, scale_a1 = torch_npu.npu_dynamic_dual_level_mx_quant(a)
b_data, scale_b0, scale_b1 = torch_npu.npu_dynamic_dual_level_mx_quant(b)
b_nz = torch_npu.npu_format_cast(b_data.view(torch.int8), 29)

c = npu_dual_level_quant_matmul(
    a_data.view(torch.float4_e2m1fn_x2),
    b_nz,
    scale_a0,
    scale_b0.T.contiguous(),
    scale_a1.view(torch.float8_e8m0fnu),
    scale_b1.view(torch.float8_e8m0fnu),
    output_dtype=torch.float16,
)
```

`29` denotes FRACTAL_NZ. B uses int8 as the byte container of NZ storage, and the data is still
E2M1 FP4, with the Kernel interpreting these bytes as the FP4 type. ND weights must be converted to NZ before calling.

Input/output description of `npu_dual_level_quant_matmul()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | (M, K / 2) | float4_e2m1fn_x2 | A, the left matrix, stored in ND; the shape is the physical packed shape |
| `b` | (N, K / 2) | int8 | B, the right matrix, stored in FRACTAL_NZ, carrying packed FP4 bytes |
| `scale_a0` | (M, ceil(K / 512)) | float32 | Level0 Scale of A |
| `scale_b0` | (ceil(K / 512), N) | float32 | Level0 Scale of B |
| `scale_a1` | (M, ceil(K / 64), 2) | float8_e8m0fnu | Level1 paired-scale of A |
| `scale_b1` | (N, ceil(K / 64), 2) | float8_e8m0fnu | Level1 paired-scale of B |
| `bias` | (N,) | float32 | Optional Bias |
| `output_dtype` | - | torch.dtype | Output type: float16 or bfloat16, default float16 |
| Return Value `c` | (M, N) | output_dtype | Matmul result after dual-level dequantization |

## Precision Testing

The test code resides in `test/matmul/dual_level_quant_matmul/test_dual_level_quant_matmul.py`,
driven by pytest, and runs in the repository root directory:

```bash
pytest test/matmul/dual_level_quant_matmul/test_dual_level_quant_matmul.py -v
```

The tests contain 12 precision test cases (6 groups of shapes × FP16 output / BF16 output + Bias): 1 group of normal scenarios (aligned),
2 network shapes (unaligned token counts), 2 typical shapes (N tail block and Scale K tail block), and 1 performance shape,
all using NZ weights.

## Performance Data

The following is the performance comparison of this Sample and the built-in `aclnnDualLevelQuantMatmulWeightNz` on some test cases. The test platform is Ascend 950PR&950DT series products, using MXFP4 inputs, NZ weights,
FP16/BF16 outputs, and optional Bias, covering aligned and unaligned Shapes.
Both use fixed-shape ACLGraph, with L2 cache clearing preparation before each call, 3 warmups
followed by 30 repetitions, taking the median of the msprof Kernel Task Duration; the figure excludes
compilation, Launch, Host synchronization, cache clearing, and input construction time.

![dual_level_quant_matmul_perf_compare](../../../docs/figures/dual_level_quant_matmul.png)
