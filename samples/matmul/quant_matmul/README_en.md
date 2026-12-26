# QuantBatchMatmul MX

This is the MX fully quantized matmul operator implemented based on CANNBot-DSL, which uniformly supports MXFP8 and MXFP4,
targeting Ascend NPUs. MXFP8 inputs support `float8_e4m3fn` and `float8_e5m2`, and MXFP4
inputs support `float4_e2m1fn_x2`; outputs support `float16`, `bfloat16`, and `float32`.

## Operator Description

Computation formula:

$$
C[M,N] = Dequant(A)[M,K] @ Dequant(B)[K,N]
$$

MXFP8 and MXFP4 both use one E8M0 Scale per 32 data points along the K axis. The public Scale
API groups every two adjacent scales into one pair, so the grouping axis length of scales is
`ceil(K / 64)`, and the last dimension is 2.

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | A/B are float8_e4m3fn, float8_e5m2, or float4_e2m1fn_x2; the output is float16, bfloat16, or float32 |
| Scale | ScaleA/ScaleB are float8_e8m0fnu three-dimensional paired-scale Tensors |
| transpose | Derives the four transposeA/transposeB combinations from the view shapes of A/B and scales |
| Input | Two-dimensional A/B and three-dimensional Scale Tensors |
| MXFP4 Packing | Each byte of the physically contiguous inner axis stores two FP4 elements; the packed inner axis must be even, and final-round load balancing only selects sub-blocks on whole-byte boundaries |
| Bias | Optional one-dimensional float32 Bias with length N |
| Tail Block | Supports M/N/K that are not integer multiples of basic blocks; Host Tiling balances the load of the final round and keeps the actual M/N/K |
| Multi-core Parallelism | Adaptive sliding-window multi-core scheduling |
| A Full Load | `AL1_FULL_LOAD`: A and ScaleA reside in L1 and are reused across multiple N Tiles, and B and ScaleB stream along K |
| Buffer | Selects data 2/3/4 Buffers by L1 capacity and the MTE2/Cube model; L0A/L0B use double buffering; L0C uses double buffering when capacity is sufficient |
| UnitFlag | Intermediate MMADs use UnitFlag 2, and the final MMAD and FixPipe use UnitFlag 3 |
| L2 cache | Adaptively enabled or disabled based on matrix reuse |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

The operator derives baseM/baseN/baseK, L1/L0 partitioning, and Buffer parameters through host-side tiling,
and the Device Kernel adopts adaptive sliding-window multi-core scheduling, AL1 full-load, and the L1/L0 ping-pong
pipeline, with the data flow GM -> L1 (MTE2) -> L0A/L0B (MTE1) -> MMAD -> L0C -> GM
(FIXPIPE). For the implementation, see `quant_batch_matmul_mx.py`.

## Quick Start

```python
import torch
import torch_npu

from quant_batch_matmul_mx import npu_quant_matmul

M, K, N = 256, 256, 256

a = torch.randn(M, K).to(torch.float8_e4m3fn).npu()  # (M, K)
b = torch.randn(N, K).to(torch.float8_e4m3fn).npu()  # (N, K)

# [M, ceil(K / 64), 2] is ScaleAND,
# [N, ceil(K / 64), 2] is ScaleBDN.
scale_a = torch.full((M, (K + 63) // 64, 2), 127, dtype=torch.uint8).npu()
scale_b = torch.full((N, (K + 63) // 64, 2), 127, dtype=torch.uint8).npu()
scale_a = scale_a.view(torch.float8_e8m0fnu)
scale_b = scale_b.view(torch.float8_e8m0fnu)

c = npu_quant_matmul(
    a,
    b,
    scale_a,
    scale_b,
    output_dtype=torch.float32,
)
```

Input/output description of `npu_quant_matmul()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | MXFP8: (M,K)/(K,M); MXFP4: (M,K/2)/(K,M/2) | float8_e4m3fn / float8_e5m2 / float4_e2m1fn_x2 | A, the left matrix; the MXFP4 shape is the physical packed shape |
| `b` | MXFP8: (N,K)/(K,N); MXFP4: (N,K/2)/(K,N/2) | float8_e4m3fn / float8_e5m2 / float4_e2m1fn_x2 | B, the right matrix; the MXFP4 shape is the physical packed shape |
| `scale_a` | (M, ceil(K / 64), 2) or (ceil(K / 64), M, 2) | float8_e8m0fnu | ScaleA of A, corresponding to ScaleAND/ScaleADN respectively |
| `scale_b` | (N, ceil(K / 64), 2) or (ceil(K / 64), N, 2) | float8_e8m0fnu | ScaleB of B, corresponding to ScaleBDN/ScaleBND respectively |
| `bias` | (N,) | float32 | Optional Bias |
| `output_dtype` | - | torch.dtype | Output type: float16, bfloat16, or float32 |
| Return Value `c` | (M, N) | output_dtype | Matmul result |

## Precision Testing

The test code resides in `test/matmul/quant_matmul/test_quant_batch_matmul_mx.py`, driven by pytest, and the run command is as follows:

```bash
pytest test/matmul/quant_matmul/test_quant_batch_matmul_mx.py -v
```

The tests contain 13 test cases (6 MXFP8 and 7 MXFP4), each group containing 1 normal scenario (aligned), 2 network shapes
(unaligned token counts), 2 typical shapes, and 1 performance shape; MXFP4 additionally has 1 TF-layout odd-K tail block
test case, covering the four layouts FT/FF/TT/TF, E4M3/E5M2 mixing, Bias, and float32/bfloat16/float16 outputs.

## Performance Data

The following is the performance comparison of this Sample and the built-in `npu_quant_matmul` (MX group quantization path) on some test cases. Cases cover multiple aligned and unaligned Shapes (7~43us),
MXFP8 E4M3 inputs, FF/FT/TF/TT layouts, and multiple output types.
AI Core Kernel Task Duration is collected with msprof, with 3 warmups followed by 15 repetitions per Shape taking the median; the figure excludes compilation, Launch, synchronization, and input construction time.

![quant_batch_matmul_mx_perf_compare](../../../figures/quant_batch_matmul_mx.png)

# QuantBatchMatmul HiFloat8 TT

This is the TT (per-tensor) quantized matmul operator implemented based on CANNBot-DSL, which focuses on demonstrating
HiFloat8 data matmul computation on the Cube, also supports INT8, FP8 E4M3FN, and
FP8 E5M2 inputs, and targets Ascend NPUs.

## Operator Description

Computation formula:

$$
C[M,N] = (scaleA \times scaleB) \times (A[M,K] @ B[K,N])
$$

TT quantization uses **one FP32 scalar Scale** for each of A and B: `scale_a` is ScaleA,
and `scale_b` is ScaleB. ScaleA/ScaleB are read from GM as Kernel Runtime parameters, the device side
computes `deqScale = scaleA * scaleB`, and then passes it to FIXPIPE through `deq_scale`; L0C
accumulated results complete dequantization when written back to GM.

### HiFloat8 Data Representation

HiFloat8 is an 8-bit floating-point data format supported by Ascend, which is not equivalent to
`torch.float8_e4m3fn` or `torch.float8_e5m2`. Torch currently has no corresponding native
`torch.dtype`, so A/B use `torch.int8` Tensors to store HiFloat8 encodings and set
`a_dtype=b_dtype=torch_npu.hifloat8`. The API passes the stored bytes to the Kernel as-is,
and `dtypes.hifloat8` tells the Cube to interpret them as HiFloat8. `a_dtype` and `b_dtype` must
be set together, and the storage types of A/B must both be INT8.

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | HiFloat8 uses INT8 storage and sets `a_dtype/b_dtype=torch_npu.hifloat8`; native INT8 or E4M3FN/E5M2 (the two FP8 types can be mixed) are also supported |
| Output Type | HiFloat8/FP8 output float16, bfloat16, or float32; INT8 outputs float16 or bfloat16 |
| Quantization Granularity | TT: one FP32 scalar Scale for each of A and B; the device side computes `deqScale` |
| transpose | The view shapes of A/B are fixed to (M,K)/(K,N), supporting the four storage layouts FF/FT/TF/TT by stride |
| Input | Two-dimensional A/B and scalar Scale Tensors |
| Multi-core Parallelism | Adaptive sliding-window multi-core scheduling based on the platform AIC count |
| Buffer | Selects data 2/4 Buffers by L1 capacity; L0A/L0B use double buffering; L0C uses double buffering when capacity is sufficient |
| L2 cache | Adaptively enabled or disabled based on matrix reuse |
| UnitFlag | Intermediate MMADs use UnitFlag 2, and the final MMAD and FixPipe use UnitFlag 3 |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

### Input Paths

| Path | Input | L0C Accumulation | Output |
| :--- | :--- | :--- | :--- |
| INT8 | int8 | int32 | float16 / bfloat16 |
| FP8 | float8_e4m3fn / float8_e5m2 | float32 | float16 / bfloat16 / float32 |
| HiFloat8 | int8-stored Tensor with `a_dtype/b_dtype=torch_npu.hifloat8` set | float32 | float16 / bfloat16 / float32 |

Data flow: A/B GM → L1 (MTE2, ping-pong) → L0A/L0B (MTE1, ping-pong)
→ MMAD → L0C → FIXPIPE (using the device-computed `deqScale`) → C GM. The API selects the corresponding DSL dtype, L0C accumulation type, and valid output types according to the
Torch input dtypes.

## Quick Start

```python
import torch
import torch_npu

from quant_batch_matmul_hif8_tt import npu_quant_matmul

M, K, N = 256, 256, 256

a = torch.randint(-5, 5, (M, K), dtype=torch.int8).npu()
b = torch.randint(-5, 5, (K, N), dtype=torch.int8).npu()
scale_a = torch.tensor([0.01], dtype=torch.float32).npu()
scale_b = torch.tensor([0.02], dtype=torch.float32).npu()
c = npu_quant_matmul(
    a,
    b,
    scale_a,
    scale_b,
    a_dtype=torch_npu.hifloat8,
    b_dtype=torch_npu.hifloat8,
    output_dtype=torch.float32,
)
```

Input/output description of `npu_quant_matmul()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | (M, K) | int8 / float8_e4m3fn / float8_e5m2 | Left matrix; HiFloat8 uses int8 storage; stride determines transposeA |
| `b` | (K, N) | int8 / float8_e4m3fn / float8_e5m2 | Right matrix; HiFloat8 uses int8 storage; stride determines transposeB |
| `scale_a` | (1,), (1,1), or scalar | float32 | ScaleA (A, per-tensor) |
| `scale_b` | (1,), (1,1), or scalar | float32 | ScaleB (B, per-tensor) |
| `a_dtype` / `b_dtype` | - | int | When inputs are HiFloat8, both pass `torch_npu.hifloat8`; not passed for other inputs |
| `output_dtype` | - | torch.dtype | HiFloat8/FP8: float16/bfloat16/float32; INT8: float16/bfloat16 |
| Return Value `c` | (M, N) | output_dtype | Matmul result after dequantization |

## Precision Testing

The test code resides in `test/matmul/quant_matmul/test_quant_batch_matmul_hif8_tt.py`, driven by pytest, and the run command is as follows:

```bash
pytest test/matmul/quant_matmul/test_quant_batch_matmul_hif8_tt.py -v
```

The tests contain 9 test cases: 1 normal scenario (aligned), 4 network shapes (unaligned token counts), 3 typical shapes
and 1 performance shape, covering INT8 / FP8 / HiFloat8 inputs, FF/FT/TF/TT layouts, and
float16/bfloat16/float32 outputs.

## Performance Data

The following is the performance comparison of this Sample and the built-in `npu_quant_matmul` on some test cases.
Cases use larger aligned and unaligned Shapes (13~77us),
covering HiFloat8 / FP8 inputs, FF/FT layouts, and multiple output types.
AI Core Kernel Task Duration is collected with msprof, with 3 warmups followed by 15 repetitions per Shape taking the median; the figure excludes compilation, Launch, synchronization, and input construction time.

![quant_batch_matmul_hif8_tt_perf_compare](../../../figures/quant_batch_matmul_hif8_tt.png)

# QuantBatchMatmul MXA8W4

This is the mixed-precision quantized matmul operator (MXA8W4) implemented based on CANNBot-DSL: the activation is MXFP8
(float8_e4m3fn + E8M0 Scale), the weight is MXFP4 (float4_e2m1 + E8M0 Scale),
the output is float16, and it targets Ascend NPUs.

## Operator Description

Computation formula:

$$
C[M,N] = (A[M,K] \cdot sa) @ (B[N,K] \cdot sb)^T + bias
$$

A/B use one E8M0 Scale per 32 data points along the K axis (MX group size = 32).
The public Scale API groups every two adjacent scales into one pair, so the grouping axis length of scales is
`ceil(K / 64)`, and the last dimension is 2. The fp4 data of B is packed as uint8 (2
e2m1 elements per byte, with even K in the low nibble).

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | A is float8_e4m3fn, and B is packed float4_e2m1 (uint8 carrier); the output is float16 |
| Scale | ScaleA/ScaleB are float8_e8m0fnu three-dimensional paired-scale Tensors |
| Shape | M/N are arbitrary; K is a multiple of 32 with no upper limit (all on-chip K states are windowed) |
| Tail Block | The M tail is padded by the wrapper to the tile grid row by row for A (zero-padded rows only enter output rows that are discarded by slicing); the N tail is cropped to the actual domain with nd2nz zero-padding along the way; the K tail does not pad the GM columns of A, and the device-side `cube_fill_l1_zero` clears the tail K fractal of L1 (E8M0 scale columns are padded by the wrapper to the k_l1 window grid to prevent stale NaN pollution; the B rearrangement grid is zero-padded by align64(K)), with the read bound not exceeding `align64(K)` |
| Multi-core Parallelism | Balances contiguous tile allocation, with the core count taking the smaller value of the tile count and the platform AIC core count |
| Architecture | Dual-core hybrid: AIV weight conversion prologue + AIC MX matmul, handed over through the CrossCore channel |

The operator derives baseM/baseN/baseK, the L1 K window
(`k_l1 = step_k × base_k`, decoupled from the L0/mmad block), ring depth, and the core count through host-side cost-model tiling. On the device side,
the AIV performs a **pure position-shift conversion** from fp4 to fp8 for B (`[s e e m] → [s 0 0 e e m 0 0]`,
with values always 2^-6 of e2m1, including exact subnormals), and writes into the CrossCore L1
channel through the UB ring buffer; the AIC completes the MX matmul of A/B and the fixpipe output, and the 2^-6 factor of the conversion is compensated by
fixpipe `deq_scale=64` and host-side `bias/64`. The data flow is
GM → L1 (MTE2, nd2nz) → L0A/L0B (MTE1, MX scale co-loading) → MMAD (MX)
→ L0C → GM (FIXPIPE). For the implementation, see `quant_batch_matmul_mxa8w4.py`.

## Quick Start

```python
import torch
import torch_npu

from quant_batch_matmul_mxa8w4 import matmul_mix_quant

M, K, N = 256, 352, 256

a = torch.randn(M, K).to(torch.float8_e4m3fn).npu()          # (M, K)
codes = torch.randint(0, 16, (N, K), dtype=torch.uint8).npu()
b = (codes[:, 0::2] & 0xF) | ((codes[:, 1::2] & 0xF) << 4)   # (N, K // 2)

# [M, ceil(K / 64), 2] is ScaleAND, and [N, ceil(K / 64), 2] is ScaleBDN.
scale_a = torch.full((M, (K + 63) // 64, 2), 127, dtype=torch.uint8).npu()
scale_b = torch.full((N, (K + 63) // 64, 2), 127, dtype=torch.uint8).npu()
scale_a = scale_a.view(torch.float8_e8m0fnu)
scale_b = scale_b.view(torch.float8_e8m0fnu)

c = matmul_mix_quant(a, b, scale_a, scale_b)                 # (M, N) float16
```

Input/output description of `matmul_mix_quant()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `a` | (M, K) | float8_e4m3fn | A, the left matrix |
| `b` | (N, K // 2) | uint8 | B, the right matrix (fp4 e2m1 packed, with even K in the low nibble) |
| `scale_a` | (M, ceil(K / 64), 2) | float8_e8m0fnu | ScaleA (ScaleAND) |
| `scale_b` | (N, ceil(K / 64), 2) | float8_e8m0fnu | ScaleB (ScaleBDN) |
| `bias` | (N,) | torch.float32 | Optional, bias (compensated by 2^-6 internally) |
| Return Value `c` | (M, N) | float16 | Matmul result |

## Precision Testing

The test code resides in `test/matmul/quant_matmul/test_quant_batch_matmul_mxa8w4.py`.
The tests contain 14 precision test cases (7 groups of shapes × with/without Bias) and 1 input validation test case. Precision test cases are designed by
1 group of normal scenarios (aligned), 3 groups of network shapes (LLM linear layer Prefill / Decode, with unaligned token counts),
2 groups of typical shapes (M/N tail blocks and partial tail windows), and 1 group of performance shapes, driven by pytest:

```bash
pytest test/matmul/quant_matmul/test_quant_batch_matmul_mxa8w4.py -v
```

## Performance Data

The msprof task duration comparison with the CANN built-in `aclnnQuantMatmulV5` (official QuantBatchMatmulV4 kernel +
SWAT tiling solver) on 100 shapes (square/regular/slender/tail-block × M sweep/wide N/
odd M,N/K tail residuals/large K ≤ 16384/random seeds) (ratio = aclnn / this implementation, and a value greater than 1 indicates that this implementation is faster): the geometric mean is
**1.170**, 76/100 shapes lead, and no shape falls behind by more than 9%; small shapes (K ≤ 1024) reach up to 2.28x, and tail-block shapes (K not a multiple of 256) are 1.07-1.38x.

![quant_batch_matmul_mxa8w4_perf_compare](../../../figures/quant_batch_matmul_mxa8w4.png)

# QuantBatchMatmul InplaceAdd MX

This is the MX fully quantized matmul **in-place accumulation** operator implemented based on CANNBot-DSL, targeting micro-batch
training gradient accumulation scenarios, with the output always float32, and targeting Ascend NPUs. x1/x2 support
all 4 combinations of `float8_e4m3fn` and `float8_e5m2`.

## Operator Description

Computation formula:

$$
Y_{out}[M,N] = Y_{in}[M,N] + Dequant(X_1)[M,K] @ Dequant(X_2)[K,N]
$$

X1/X2 use one E8M0 Scale per 32 data points along the K axis, and every two adjacent scales form one
pair, so the grouping axis length of scales is `ceil(K / 64)`, and the last dimension is 2.

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | x1/x2 are float8_e4m3fn / float8_e5m2 (all 4 combinations supported); y is always float32 |
| Scale | ScaleA/ScaleB are float8_e8m0fnu three-dimensional paired-scale Tensors |
| transpose | Fixed transA=T / transB=F: x1 is the physical (K,M) storage of the logical (M,K), x2 is (K,N), and other layouts are rejected |
| In-place Accumulation | `y += dequant_mm(x1, x2)`: L0C results are atomically accumulated through FIXPIPE (`SetAtomicAdd<float>`) and written to y, returning y itself (the same storage) |
| Input | Two-dimensional x1/x2 and y, and three-dimensional Scale Tensors |
| Tail Block | Supports M/N/K that are not integer multiples of basic blocks (tail blocks like 2051/3998/4093 and K<64 half-full groups have been verified); final-round re-splitting is capped by the tail block remainder, and extremely small tail blocks (remainder 1~2) are safe |
| Multi-core Parallelism | Adaptive sliding-window serpentine scheduling + final-round block re-splitting |
| Buffer | Selects data 2/3/4 Buffers by L1 capacity; L0A/L0B double buffering; L0C double buffering when capacity is sufficient |
| UnitFlag | Intermediate MMADs use UnitFlag 2, and the final MMAD and FixPipe use UnitFlag 3 |
| L2 cache | Adaptively enabled or disabled based on matrix reuse; the atomic accumulation exit uses l2_cache_ctl=1 |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

The operator derives baseM/baseN/baseK, L1/L0 partitioning, and Buffer parameters through host-side tiling,
and the Device Kernel adopts the K three-level window (scaleKL1 ⊇ kL1 ⊇ baseK) pipeline, with the data flow
GM -> L1 (MTE2) -> L0A/L0B (MTE1 + MX Scale co-loading) -> MMAD -> L0C -> GM
(FIXPIPE atomic accumulation). For the implementation, see `quant_batch_matmul_inplace_add.py`.

## Quick Start

```python
import torch
import torch_npu

from quant_batch_matmul_inplace_add import quant_batch_matmul_inplace_add

M, K, N = 256, 256, 256

x1 = torch.randn(M, K).to(torch.float8_e4m3fn).T.contiguous().npu()  # (K, M) transA=T
x2 = torch.randn(K, N).to(torch.float8_e4m3fn).npu()                 # (K, N) transB=F

# [ceil(K / 64), M, 2] is ScaleAND, and [ceil(K / 64), N, 2] is ScaleBND.
scale_a = torch.full(((K + 63) // 64, M, 2), 127, dtype=torch.uint8).npu()
scale_b = torch.full(((K + 63) // 64, N, 2), 127, dtype=torch.uint8).npu()
scale_a = scale_a.view(torch.float8_e8m0fnu)
scale_b = scale_b.view(torch.float8_e8m0fnu)

y = torch.zeros(M, N, dtype=torch.float32).npu()
y = quant_batch_matmul_inplace_add(x1, x2, scale_a, scale_b, y)  # y += dequant_mm(x1, x2)
```

Input/output description of `quant_batch_matmul_inplace_add()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `x1` | (K, M) | float8_e4m3fn / float8_e5m2 | A, the left matrix; the transA=T physical storage of the logical (M,K) |
| `x2` | (K, N) | float8_e4m3fn / float8_e5m2 | B, the right matrix; transB=F |
| `x1_scale` | (ceil(K / 64), M, 2) | float8_e8m0fnu | ScaleA of A (ScaleAND) |
| `x2_scale` | (ceil(K / 64), N, 2) | float8_e8m0fnu | ScaleB of B (ScaleBND) |
| `y` | (M, N) | float32 | The input and output of in-place accumulation |
| `group_sizes` | - | - | kw-only; `None` (default) or `[1, 1, 32]` (MX canonical values), with other values rejected (consistent with the mainline aclnn behavior) |
| `x1_dtype` / `x2_dtype` / `x1_scale_dtype` / `x2_scale_dtype` | - | - | kw-only; bitcast hints, specifying the real dtype when passing uint8/int8 transport views (same as the mainline `npu_add_quant_matmul_`) |
| Return Value | (M, N) | float32 | The updated y (the same storage) |

Input alignment notes with the mainline `torch.ops.npu.npu_add_quant_matmul_` (aclnnQuantBatchMatmulInplaceAdd): `x1_scale`/`x2_scale` are required — the mainline also rejects null scales (aclnn 161001);
`group_sizes=None` is equivalent to the MX canonical values; the dtype override parameter semantics match the mainline Bitcast. The parameter order
follows the DSL convention (y at the end), while the mainline is `(y, x1, x2, x2_scale, *, x1_scale=..., ...)`.

## Precision Testing

The test code resides in `test/matmul/quant_matmul/test_quant_batch_matmul_inplace_add.py`,
with 17 forward precision test cases in total, all compared with an independent CPU golden (E8M0 decoding + FP32 grouped matmul, with tolerance
atol=rtol=1e-3), organized by four dimensions, and shapes all take real business scales:

| Dimension | Count | Case |
| :-- | :--: | :-- |
| Normal Scenario | 4 | 4 groups of FP8 dtype combinations, with y initial values of zero / all ones / random, including mainline-aligned inputs (`group_sizes=[1,1,32]`, uint8 transport views + dtype hints) |
| Network Shape | 2 | Llama-7B FFN projections (gradient accumulation of a single 2048-token micro-batch) and backward propagation (E5M2 gradients × E4M3 activations) |
| Typical Shape | 8 | M/N/K tail blocks (3998×4093×512), K<64 half-full scale groups, K>16384 single output blocks, re-split forms with M/N tail remainders of 1, N=1, and the minimum shape (8×16×8) |
| Performance Shape | 3 | 4096³, wide N (4096×4096×8192, E5M2), and micro-batch long K (512×32768×4096), marked `slow` |

Driven by pytest:

```bash
pytest test/matmul/quant_matmul/test_quant_batch_matmul_inplace_add.py -v
```

## Performance Data

The following is the performance comparison of this Sample and the built-in `npu_add_quant_matmul_` (aclnnQuantBatchMatmulInplaceAdd)
on 13 retest cases (aligned/unaligned Shapes, micro-batch slender matrices, and tail block with E5M2
combinations), with the figure showing the 10 cases where DSL is better (up to 1.24×). AI Core Kernel Task Duration is collected with
msprof, with 3 warmups in an independent process per Shape followed by 15 repetitions taking the minimum; the figure excludes compilation, Launch, synchronization, and input construction time.

![quant_batch_matmul_inplace_add_perf_compare](../../../docs/figures/quant_batch_matmul_inplace_add.png)
