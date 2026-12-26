# TransposeBatchMatMul

A 3D batch matrix multiplication + transposed addressing operator implemented based on CANNBot-DSL, supporting float16, bfloat16, and float32 data types and WeightNZ fractal weight inputs, targeting the Ascend NPU.

## Operator Introduction

The computation formula (the output is written directly in the permY=[1,0,2] storage layout, without materializing an explicit transpose):

$$
r[b, m, n] = \sum_k A[b, m, k] \cdot B[b, k, n], \qquad
\begin{cases}
\texttt{bsf}=1: & out[m, b, n] = r[b, m, n] \\[2pt]
\texttt{bsf}>1\ (inner=B/\texttt{bsf}): & out[s, m, j \cdot N + n] = r[s \cdot inner + j, m, n]
\end{cases}
$$

Here `A = x1.permute(perm_x1)` and `Bmat = x2.permute(perm_x2)`. All transpose semantics are carried by row-spaced tile read/write on the GM side (getitem views + tile_slice).

| Features and Constraints | Description |
| :--------- | :--- |
| Data types   | float16, bfloat16, and float32 (in-kernel fp32 accumulation, then FIXPIPE converts back to the input dtype); fp32 supports the HF32 fast mode (`cube_math_type=2/3`, TF32-level truncation, scale-relative error ~3e-4, valid only for fp32) |
| perm combinations  | All four combinations of `perm_x1 ∈ {[0,1,2], [1,0,2]}` × `perm_x2 ∈ {[0,1,2], [0,2,1]}` are supported; `perm_y` supports only `(1,0,2)` |
| Strided read/write   | perm_x1=[1,0,2] (x1 shape (M,B,K)): the A side reads by striding rows with a B·K row spacing; the C side always writes by striding rows with B·N (bsf=1) / inner·N (bsf>1) row spacing. Transpose semantics are zero-copy and not materialized |
| x2 layout    | ND: 3D contiguous ((B,K,N) or (B,N,K)), or the canonical `transpose(-1,-2)` view under perm_x2=(0,2,1) (flipped back zero-copy). NZ (`x2_format="nz"`): FRACTAL_NZ logical (B,K,N) tensor or 5D panel (B, N1, K1, 16, c0). A panel bound to an NZ allocation rebinds zero-copy, and a panel bound to ordinary ND storage goes through format bridging |
| NZ constraints    | Only `perm_x1=(1,0,2)` × `perm_x2=(0,1,2)` × `batch_split_factor=1`. Requires K%16==0, N%c0==0 (c0=16 for fp16/bf16), K>1, and N>1. **fp32 NZ is not supported** (see the difference list below) |
| batch_split_factor | 1 ≤ bsf ≤ B and B % bsf == 0. It only changes the merged view decomposition of the output ((M,B,N) or (bsf, M, B·N/bsf)) and does not change the tile grid |
| bias / scale | Reserved parameters and must be None (otherwise ValueError) |
| Tail block handling   | nd2nz zero padding on the way (column axis, c0 granularity: fp16/bf16=16, fp32=8). K tail blocks trim L0 movement and MMAD views by c0 alignment, and the GM side of K-major B is zero-padded to ceil_c0(K) (eliminating L1 row residue). M/N tail blocks are trimmed by the FIXPIPE source window to the actual extent (dst GM window tail-block aware), with arbitrary M/N/K values |
| Multi-core parallelism   | The B×m_tiles×n_tiles tile grid is scheduled by linear stride (grid = min(total tile count, platform cube core count). For bsf>1, the [bsf, inner, m_tiles, n_tiles] decomposition table rebuilds batch coordinates without runtime division). The tile access order of bsf=1 is m-innermost (`[B, n_tiles, m_tiles]` decomposition table, measured 8% faster than n-innermost — L2 locality, semantically transparent) |
| Inner axis limit   | When perm_x1=[1,0,2], B·K < 65536; otherwise K < 65536 (a conservative value of the ND2NZ on-the-way conversion limit. The DSL engine has no such limit in practice) |
| Supported architecture   | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

### Known Limitations (Differences from built-in)

| # | Difference | Description |
|---|------|------|
| 1 | `cube_math_type=1` (USE_FP16) is rejected | The DSL cube API has no "fp32 storage → fp16 compute" entry and raises ValueError. built-in supports it |
| 2 | fp32 × NZ is rejected | The fp32 NZ storage variant (FRACTAL_NZ_C0_16, torch_npu format 50) is not accepted by the DSL runtime (only the 16-bit geometry of format 29 is accepted) |
| 3 | K-major B path base_k divisibility filtering + GM zero padding | The base_k candidates of the perm_x2=[0,1,2] ND and NZ paths must divide ceil_c0(K). On dav-3510, K tail blocks intermittently corrupt discrete l0b rows during L1→L0B transposed movement (measured on real hardware). In the fp32 K%c0∈[1..8] domain with no divisible candidate, base_k falls back to 16, and the wrapper zero-pads the K-major ND x2 to ceil_c0(K) so tail rows read true zeros |
| 4 | 5D NZ panel bridging on plain-ND storage | A panel bound to ordinary ND storage goes through two format bridgings of `permute+reshape → npu_format_cast(29)` (not semantic transposition). A panel on an NZ allocation remains zero-copy |

For the accuracy coverage of each combination, see "Accuracy Testing" below.

### Tiling (Aligned with the dav-3510 mainline)

The host-side tiling mirrors the upper bound formulas of the mainline `transpose_batch_mat_mul_base_tiling`:

- base_m/base_n = min(ceil_align(M/N,16), 256). The down-scaling to a power of 2 under the L0C cap `base_m·base_n ≤ 32768` is controlled by the parallelism guard:
  fp32/HF32 always downgrades, fp16/bf16 downgrades only when the total tile count is below the core count threshold (avoiding small-tile starvation), and otherwise keeps 256×256
- base_k ≤ min(L0A,L0B)/2/dtype_size/max(BM,BN), c0-aligned (fp16/bf16=16, fp32=8). Candidates of the K-major B path
  additionally divide ceil_c0(K) (16-bit grids have no tail blocks; fp32 K%c0∈[1..8] falls back to base_k=16)
- k_l1 = base_k × step_k (step_k ≤ 8, with the L1 double-buffering budget `(aL1+bL1)×2 ≤ 512KB`)
- L1/L0A/L0B always use depth=2. L0C takes depth by the guard domain: the large-tile downgrade domain uses 1 (the fp32 accumulator double slot exceeds the 256KB L0C),
  and the others use 2. Grids without tail blocks and with db=1 enable the MMAD unit_flag chain (hardware automatically triggers FIXPIPE, eliminating drain serialization)

### Data Flow

The device kernel uses linear stride multi-core scheduling + the L1/L0 ping-pong pipeline: GM → L1 (MTE2 + nd2nz / direct NZ identity read) → L0A/L0B (MTE1, with the K-major B side expressing transposition by `src.permute(1,0)`) → MMAD (M, fp32 accumulation) → L0C → GM (FIXPIPE, NZ2ND + row-spaced strided write). A pure AIC single kernel with no cross-core channels. For implementation details, see `transpose_batch_matmul.py`.

## Quick Start

```python
import torch
import torch_npu
from transpose_batch_matmul import transpose_batch_mat_mul

B, M, K, N = 4, 256, 512, 128
dtype = torch.float16

# perm_x1=(0,1,2): x1 (B, M, K); perm_x2=(0,1,2): x2 (B, K, N) K-major
x1 = torch.randn(B, M, K, dtype=dtype).npu()
x2 = torch.randn(B, K, N, dtype=dtype).npu()
out = transpose_batch_mat_mul(x1, x2)              # out (M, B, N)

# perm_x1=(1,0,2): x1 has shape (M, B, K), and the A side reads by striding rows with B*K row spacing (zero-copy)
x1 = torch.randn(M, B, K, dtype=dtype).npu()
out = transpose_batch_mat_mul(x1, x2, perm_x1=(1, 0, 2))

# perm_x2=(0,2,1): x2 has shape (B, N, K) (or its canonical transpose(-1,-2) view)
x2 = torch.randn(B, N, K, dtype=dtype).npu()
out = transpose_batch_mat_mul(x1, x2, perm_x1=(1, 0, 2), perm_x2=(0, 2, 1))

# WeightNZ weight: FRACTAL_NZ logical (B, K, N) tensor, or 5D panel (B, N1, K1, 16, c0)
x1 = torch.randn(M, B, K, dtype=dtype).npu()       # NZ supports only perm_x1=(1,0,2)
x2k = torch.randn(B, K, N, dtype=dtype).npu()      # logical (B, K, N)
x2_nz = torch_npu.npu_format_cast(x2k, 29)         # 3-D FRACTAL_NZ
out = transpose_batch_mat_mul(x1, x2_nz, perm_x1=(1, 0, 2), x2_format="nz")
panel = x2_nz.view(B, N // 16, K // 16, 16, 16)    # 5D panel (fp16/bf16 c0=16)
out = transpose_batch_mat_mul(x1, panel, perm_x1=(1, 0, 2), x2_format="nz")

# batch_split_factor>1: the output is merged into (bsf, M, B*N//bsf)
x1 = torch.randn(B, M, K, dtype=dtype).npu()
x2 = torch.randn(B, K, N, dtype=dtype).npu()
out = transpose_batch_mat_mul(x1, x2, batch_split_factor=2)   # (2, M, B*N//2)

# out= writes in place
out = torch.empty(M, B, N, dtype=dtype).npu()
transpose_batch_mat_mul(x1, x2, out=out)

# fp32 full precision / HF32 fast mode
x1f = torch.randn(B, M, K, dtype=torch.float32).npu()
x2f = torch.randn(B, K, N, dtype=torch.float32).npu()
out = transpose_batch_mat_mul(x1f, x2f)                          # KEEP_DTYPE
out = transpose_batch_mat_mul(x1f, x2f, cube_math_type=2)        # HF32, ~3e-4
```

`transpose_batch_mat_mul()` parameter description (aclnn ten-parameter order + keyword-only `x2_format`):

| Parameter           | Shape | dtype | Description |
| :------------- | :---: | :---: | :--- |
| `x1`          | (B, M, K) or (M, B, K) | float16/bfloat16/float32 | Left matrix. When perm_x1=(1,0,2), the shape is (M, B, K) (read by striding rows with B·K row spacing, requiring 3D contiguity) |
| `x2`          | ND: (B, K, N) or (B, N, K); NZ: (B, K, N) FRACTAL_NZ or (B, N1, K1, 16, c0) | Same as x1 | Right matrix (Bmat = x2.permute(perm_x2)). perm_x2=(0,2,1) allows the canonical transpose view |
| `bias`        | — | — | Reserved parameter and must be None |
| `scale`       | — | — | Quantized output is not within the supported dtypes and must be None |
| `perm_x1`     | — | — | (0,1,2) or (1,0,2) |
| `perm_x2`     | — | — | (0,1,2) or (0,2,1) |
| `perm_y`      | — | — | Only (1,0,2) |
| `cube_math_type` | — | int | 0 KEEP_DTYPE; 2/3 HF32 (fp32 only; 2 = NEAREST_EVEN, 3 = NEAREST_AWAY); 1 is rejected; out-of-range values are rejected |
| `batch_split_factor` | — | int | 1 ≤ bsf ≤ B and B % bsf == 0 |
| `out`         | (M, B, N) or (bsf, M, B·N/bsf) | Same as inputs | Optional pre-allocated output (written in place) |
| `x2_format` (kw-only) | — | str | "nd" (default) or "nz" (WeightNZ; constraints see the preceding table) |
| Return value `out`  | Same as `out` | Same as inputs | Batch matrix multiplication + transposed layout output |

## Accuracy Testing

The test code is located at `test/matmul/transpose_batch_matmul/test_transpose_batch_matmul.py`, with 19 forward accuracy cases in total. All compare against an independent CPU golden (einsum + explicit permute/reshape, fp32 accumulation), organized by four dimensions, with shapes all taking real business scales:

| Dimension | Count | Cases |
| :-- | :--: | :-- |
| Normal scenarios | 6 | The four perm combinations, fp16 / bf16 / fp32 exact / HF32, `batch_split_factor` of B and 2, `out=` in-place write, and the 5D NZ panel on plain-ND storage (format bridging) |
| Network shapes | 5 | MHA QKᵀ (token-major Q strided read, bf16), multi-LoRA B matrices (rank-level K, single L0 K block), Attention PV (x2 passed as the canonical transpose view), and per-expert WeightNZ weights (3D FRACTAL_NZ and the 5D panel on an NZ allocation) |
| Typical shapes | 4 | Deep-batch small matrices (B=128, 128³), 1k-level tail blocks (fp16 `K=4×k_l1+1`), and fp32 `K%16∈[1..8]` tail blocks (one case for each of the two x2 layouts) |
| Performance shapes | 4 | Large square matrices (B=1, 4096³), large batches (B=32, 512³), long K (K=16384), and the HF32 round-away mode (`cube_math_type=3`, B=4, 2048³), marked `slow` |

Run command (first `source /usr/local/Ascend/ascend-toolkit/set_env.sh`):

```bash
python3 -m pytest test/matmul/transpose_batch_matmul/ -v
```

Tolerance criteria (calibrated by measurement): fp16/bf16 `(rtol 1e-3, ptol 1e-3, atol 1e-8)`, fp32 `(3e-4, 3e-3, 1e-6)`, and HF32 `(1e-2, 5e-2, 1e-3)` (element-wise isclose + mismatch ratio allowance).

## Performance Data

The performance comparison between this sample and the built-in `aclnnTransposeBatchMatMul` on generalized cases such as GEMM / tail blocks /
bsf splitting / NZ / HF32 is as follows: the geometric mean shows DSL 1.05× faster (ratio range 0.51×~1.47×). The figure shows cases with similar times that are no worse than built-in
(including full bsf splitting, NZ, large B, and perm combinations). AI Core Kernel
Task Duration is collected with msprof. Each case warms up 2 times in an independent session per side and repeats 30 times, taking the minimum. The figure
excludes compilation, Launch, synchronization, and input construction time.

![transpose_batch_matmul_perf_compare](../../../docs/figures/transpose_batch_matmul.png)
