# WQBMM A16W4

This is a weight-quantized matrix multiplication operator implemented based on CANNBot-DSL (aligned with the antiquant-MX path of the mainline AscendC
`WeightQuantBatchMatmulV2`), with FP16 activation, MXFP4 weight
(E2M1 + E8M0 per-32-group scale), and the WeightNZ layout, targeting Ascend 950PR&950DT series products.

## Operator Introduction

The computation formula is as follows:

$$
y[M,N] = x[M,K] \cdot \left(\mathrm{fp4\_to\_fp16}(w[K,N]) \times \mathrm{e8m0\_to\_fp16}(scale[\lfloor K/32 \rfloor, N])\right)
$$

Here, the weight `w` is MXFP4 (`fp4x2_e2m1` packed, 2 elements/byte), sharing one E8M0 Scale for every 32
data items along the K axis; `x` is the FP16 activation. L0C accumulates in FP32, and the output is FP16.

| Feature and Constraint | Description |
| :--- | :--- |
| Data type | x=FP16; w=MXFP4 (int8/uint8 byte carrier); scale=E8M0; y=FP16 |
| Weight layout | **WeightNZ**: `(ceil(N/16), K*8)` int8 physical layout (panel-major, lo nibble=even columns) |
| Scale layout | ND `(ceil(K/32), N)` (E8M0, with uint8/int8 carriers) |
| Constraints | K is a multiple of 32; inputs are standard contiguous ND; NPUs are on the same device; violations are cleanly rejected |
| Architecture | AIC:AIV = 1:2 MIX (two AIVs divide work by N halves), with device-aware GRID selection: when tiles ≤ 64, use the device core count (32 for 950PR / 28 for 950DT), and for larger cases use 32 over-provisioning for tile balance |
| UB multi-copy loading | Weight+scale GM→UB input ring with depth=4 (4 copies copied at a time, and V consumes 1 copy each time) |
| L1 double buffering | Weight zn dual-slot cross-core RingBuffer (the 0.7+ framework counter automatically infers READY/FREE and AIV attribution) |
| Dequantization | AIV VF: `vreinterpret_lanes(fp4x2)` + 4×`vcast` (P0..P3→bf16→f16) hardware decoding + E8M0 `shl(23)` bit construction + mode B fractal direct zn write |
| Synchronization | The framework counter system is automatically inferred from tensor accesses (the manual intra_block barrier of the 0.5 era has been removed) |
| Stability | `WQBMM_MAX_GRID=N` absolutely overrides the grid (experimental tier / conservative fallback) |
| Supported architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products), cannbotdsl 0.8.0 |

Data flow: A goes through the AIC `nd2nz` GM→L1 direct path; the weight goes through the AIV
`GM→UB(*4-copy ring*)→*V dequantization*→UB(zn)→MTE3→L1(*dual slot*)→MTE1→L0B`;
after MMAD, FIXPIPE writes GM.

## cannbotdsl 0.8 Adaptation Points

- The Buffer/RingBuffer construction signature changes to `(mem_loc, dtype, make_layout(shape))`;
  `reinterpret(shape=)` → `layout=`; `.transpose` → `.permute`.
- The physical format of on-chip storage allows only nd/nz: the original UB/L1 ring with `data_format="zn"` changes to
  a flat nd allocation + `reinterpret(..., data_format="zn")` view (the zn grid is
  k1-major, K-direction row blocks are byte prefixes/suffixes, and the half-region splitting semantics are unchanged).
- The 0.7 actual-extent tail paths (K-tail L0 prefix view / N-tail short tile partial column
  FIXPIPE) are no longer reliable under 0.8 (MMAD consumes stale L0 tails / h0 writes are lost, measured with K=32/96 and N=257/300): the host zero-pads K/N to tiling geometry multiples,
  always takes the full-width path, and returns the output cropped to (M, N) (zero overhead for aligned shapes). For details, see
  the module docstring and `_pad_inputs` in `weight_quant_batchmatmul_a16w4.py`.

## Quick Start

```python
import torch
import torch_npu

from weight_quant_batchmatmul_a16w4 import npu_weight_quant_batchmatmul

M, K, N = 1024, 4096, 1024
x = torch.randn(M, K, dtype=torch.float16, device="npu")
# WeightNZ physical layout (ceil(N/16), K*8) uint8, fp4x2 packed
w = torch.randint(0, 256, ((N + 15) // 16, K * 8), dtype=torch.uint8, device="npu")
# E8M0 scale (K//32, N)
s = torch.randint(120, 136, (K // 32, N), dtype=torch.uint8,
                  device="npu").view(torch.float8_e8m0fnu)

y = npu_weight_quant_batchmatmul(x, w, s)   # -> (M, N) FP16
```

The runtime environment requires first running `source <cann>/set_env.sh` (including the NPU runtime and bisheng).

## Testing

```bash
# Run in the repository root
pytest test/matmul/weight_quant_batchmatmul/test_weight_quant_batchmatmul_a16w4.py -v
```

There are 13 forward precision cases in total; the CPU golden is a standalone torch FP32 reference (E2M1 bit format lookup table
× 2^(e-127)), inlined in the test file, with zero shared code with the DSL implementation; organized along four dimensions,
with shapes taken from real business scales:

| Dimension | Count | Cases |
| :-- | :--: | :-- |
| Normal scenarios | 2 | Quick start shape (1024×4096×1024), medium square matrix (512×2048×2048) |
| Network shapes | 4 | Llama-3-8B FFN up/gate projections (4096→14336) and the down projection (14336→4096), each with 2048 tokens; the decode with 32 tokens (N=4096, and the narrow output N=1024) |
| Typical shapes | 4 | 1k-level M/N tail blocks, narrow N (N=200), K tail (one more scale group than an integer multiple of 128, K=4128), and a single scale group with K=32 |
| Performance shapes | 3 | 4096³, single M tile row × wide N (128×4096×4096), hidden 8192 (4096×8192×8192), marked `slow` |

## Known Limitations

Some large-N-tail unaligned shapes have device-side hangs (under investigation): N % 128 ≠ 0 and
N ≳ 2000 (for example, 700×2800×5632), or combinations of an N tail with M ≥ 2048; standalone
M tails / K tails / small N tails (such as ntail_200 and ktail_2080) are not affected. Before encountering such
shapes, verify on small batches first, or temporarily switch to aligned dimensions.

## Performance Data

The performance comparison between this sample and built-in `npu_weight_quant_batchmatmul` (the mainline
`WeightQuantBatchMatmulV2` antiquant-MX path) on 20 generalization cases (M/N/K
dimension sweeps, tail block combinations, and LLM inference shapes) is as follows, showing the 8 cases where DSL is better (geometric mean of the better tier 1.40×, maximum 1.60×). msprof collects
AI Core Kernel Task Duration, with each Shape warmed up 3 times in an independent process and then repeated
10 times taking the minimum; the figure does not include compilation, Launch, synchronization, or input construction time.

![wqbmm_perf_compare](../../../docs/figures/weight_quant_batchmatmul_a16w4.png)
