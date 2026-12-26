# BatchMatmul

This is a non-quantized batch matrix multiplication operator implemented based on CANNBot-DSL (with batch dimension broadcasting, zero-copy transposed view inference, and bias fusion), supporting float16, bfloat16, and float32 data types, targeting Ascend NPU.

## Operator Introduction

The computation formula is as follows:

$$
C[\underbrace{c_0,\dots,c_r}_{c\_batch}, M, N] = A[a\_batch, M, K] \, @ \, B[b\_batch, N, K]^T + bias, \quad c\_batch = \mathrm{broadcast}(a\_batch,\, b\_batch)
$$

| Feature and Constraint | Description |
| :--------- | :--- |
| Data type   | float16, bfloat16, float32 (in-kernel fp32 accumulation); fp32 optionally supports the HF32 fast mode (`hf32=True`, TF32-tier truncation, error ~3e-4, valid only for fp32) |
| Input rank     | rank 2~6 (the last two dimensions are matrix dimensions; 2-D is automatically promoted, and dual 2-D inputs return 2-D) |
| batch broadcasting | numpy/torch.matmul semantics: batch dimensions are right-aligned, and size-1 dimensions broadcast (including simultaneous multi-dimensional broadcasting, mixed ranks, and 0-dimension degeneration) |
| Transposition inference     | No transposition parameter: the logical shapes of a/b are fixed to `[...bsA, M, K]` / `[...bsB, N, K]` (K is always the last dimension, `F.linear` semantics); canonical `transpose(-1,-2)` views (K-major storage) are automatically recognized by stride and flipped zero-copy to the corresponding kernel path (the transposed side is stored into NZ L1 with the K-major logical shape, and the L1→L0 copy expresses the transposition through `src.permute(1, 0)`); other non-contiguous layouts are rejected |
| bias       | Optional additive bias, folded into the init MMAD through BT (Bias Table) (added only once); `[N]` shared (broadcast to M and batch) or `[*c_batch, N]` per batch (must exactly match the output batch, BatchMatMulV3 contract); dtype is fp32 or the input dtype |
| Inputs       | a/b must be contiguous or canonical transposed views (other non-contiguous layouts are rejected) |
| Multi-core parallelism   | Linear stride scheduling over the flattened batch×M×N tile space (grid = min(total tile count, platform Cube core count, 28 for dav-3510), any batch count) |
| Tail block handling   | nd2nz zero-padding along the way; K tail blocks are cropped with c0 alignment for the L0 copy and MMAD view (c0 = 32B/dtype: 16 for fp16/bf16 and 8 for fp32, which is the zero-padding granularity); when a K-major operand exists, the K loop upper bound is an integer multiple of base_k, and the host zero-pads the operands along K to that upper bound; M/N tail blocks are absorbed by the tile grid padding of C (FIXPIPE writes with the nominal tile size and then slices back), with arbitrary M/N/K values |
| L2 hint    | Per-copy `l2_cache_ctl` strategy: A/B bypass by default and are enabled based on reuse analysis (cross-tile reread / broadcast), including the nd2nz direction + 128-element alignment guard; C is enabled by capacity; bias is always enabled |
| Supported architectures   | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

### Tiling (Aligned with the dav-3510 Mainline)

The host-side tiling mirrors the basic path of the mainline `batch_mat_mul_v3` (`ResetBaseDav3510 + CalL1TilingDefault + GetBaseK`):

- base_m/base_n defaults to 256 (16-aligned, shape truncation; fp32 is also 256)
- base_k = 128B/dtype (fp16=64 / fp32=32); when K fully fits, load it fully (`k_align ≤ max_k → base_k=K` single-segment direct path)
- k_l1 = base_k × step_k (step_k ≤ 8, L1 double-buffering budget `(aL1+bL1)×2 + bias ≤ 512KB`)
- L1 is always double-buffered; the L0C depth is 2 or 1 according to `base_m·base_n·fp32×2 ≤ 256KB`
- The AIC core count is queried from the platform (28), replacing hardcoding

### Data Flow

The device kernel uses linear stride multi-core scheduling + an L1/L0 ping-pong pipeline: GM → L1 (MTE2 + ND2NZ) → L0A/L0B (MTE1) → MMAD (M, fp32 accumulation, with bias folded into init through BT) → L0C → GM (FIXPIPE, NZ2ND + quantization by the output dtype).

Broadcast addressing inside the kernel is completed by host constants (div, extent, mul) as decode terms (source batch index = Σ((out_idx // div) % extent) × mul), with the host zero-copy flattening of leading dimensions; the A/B sides decode independently. For implementation details, see `batch_matmul.py`.

### Edge Contracts

- **Static short-N tile pad**: when the (K,N) b storage of the bias scenario or a 4-byte dtype has N < base_n (a single tile and not 16-aligned), the host pads to base_n and returns the `[..., :N]` view (L1→BT shape chain constraint / nd2nz sub-fractal row MTE crash avoidance, verified with plog); multi-tile tail blocks do not need padding (runtime length passed down directly)
- **K tail blocks and K-major zero-padding**: the GM→L1 nd2nz zero-padding covers only up to `ceil(K/c0)·c0` (c0 = 32B/dtype, and it applies only to operands whose last dimension is K). When both operands have K as the last dimension, the kernel crops the last L0 block with c0 alignment; for fp32 with `K%16∈[1..8]`, copying with 16 alignment would read the L1 residue in `[ceil8(K), ceil16(K))`. When either operand is K-major (K is the outer axis in L1, and zero-padding does not cover it), the K loop upper bound is an integer multiple of base_k, and the host pads both operands along K with real zeros to that upper bound, avoiding non-whole blocks in transposed copies
- **K=0 degeneration**: without bias, a zero tensor is returned; with bias, the bias broadcast is returned (torch baddbmm semantics)
- **L2 capacity configuration**: the `l2_cache_ctl` decision of C write-back depends on the L2 capacity, which defaults to 128MB (134217728 bytes, dav-3510 specification; the DSL platform query does not expose the L2 key, and `get_mem_size` supports only bt/fb0/l0a/l0b/l0c/l1/ub). When debugging other SoCs, override it with the environment variable `BMM_L2_SIZE_BYTES`: the unit is bytes, it must be a positive integer, it is read and validated at kernel construction (invalid values produce clear errors without affecting module import), it applies only to the cache decision of C, and it does not affect the bypass strategy of A/B

## Quick Start

```python
import torch
import torch_npu
from batch_matmul import batch_matmul

bs, M, K, N = 8, 256, 1024, 512
dtype = torch.float16

a = torch.randn(bs, M, K, dtype=dtype).npu()   # (bs, M, K)
b = torch.randn(bs, N, K, dtype=dtype).npu()   # (bs, N, K)

c = batch_matmul(a, b)                          # (bs, M, N)

# Broadcasting: a single copy of A is reused for all batches
a1 = torch.randn(1, M, K, dtype=dtype).npu()
c = batch_matmul(a1, b)                        # (bs, M, N) = a1[0] @ b[b]^T

# Multi-dimensional batch broadcasting (rank 2~6, torch.matmul semantics):
a4 = torch.randn(2, 1, M, K, dtype=dtype).npu()    # batch (2,1)
b4 = torch.randn(1, 3, N, K, dtype=dtype).npu()    # batch (1,3)
c4 = batch_matmul(a4, b4)                          # (2, 3, M, N)

# A stored K-major: pass the transposed view of (bs, M, K), stride automatically inferred, zero-copy
a_kmaj = torch.randn(bs, K, M, dtype=dtype).npu()  # (bs, K, M) contiguous
c = batch_matmul(a_kmaj.transpose(-1, -2), b)      # (bs, M, N), equivalent
                                                   # a_kmaj.contiguous().t() @ b^T

# B stored K-major ((K, N) weight): also pass the transposed view
b_kmaj = torch.randn(bs, K, N, dtype=dtype).npu()  # (bs, K, N) contiguous
c = batch_matmul(a, b_kmaj.transpose(-1, -2))      # C = A @ B^T

# bias: [N] shared or [*c_batch, N] per batch
bias = torch.randn(N, dtype=torch.float32).npu()
c = batch_matmul(a, b, bias=bias)              # C = A @ B^T + bias (folded into the init MMAD)

# fp32 HF32 fast mode
a32 = torch.randn(bs, M, K, dtype=torch.float32).npu()
b32 = torch.randn(bs, N, K, dtype=torch.float32).npu()
c = batch_matmul(a32, b32, hf32=True)          # TF32 tier, error ~3e-4
```

Parameters of `batch_matmul()`:

| Parameter           | shape |      dtype       | Description |
| :------------- | :---: | :--------------: | :--- |
| `a`          | (*a_batch, M, K) | float16/bfloat16/float32 | Left matrix (2-D automatically promoted; contiguous or canonical transposed view zero-copy; rank 2~6) |
| `b`          | (*b_batch, N, K) | float16/bfloat16/float32 | Right matrix, `C = A @ B^T`; the layout contract is the same as `a` |
| `bias`       | [N] or (*c_batch, N) | fp32 or the input dtype | Optional additive bias, folded into the init MMAD through BT |
| `hf32`       |   -   |       bool       | fp32-only fast mode: MMAD computes with HF32 (TF32 tier), error ~3e-4; raises an error for non-fp32 inputs (default False) |
| Return value `c`   | (*c_batch, M, N) | Same as input | Batch matrix multiplication result (dual 2-D inputs return 2-D; sliced back to the real M/N when the pad contract is triggered) |

## Precision Test

The test code is located in `test/matmul/batch_matmul/test_batch_matmul.py`, driven by pytest, with 23 forward precision cases in total, all compared with the standalone CPU golden (fp32 accumulation), organized along four dimensions, with shapes taken from real business scales:

| Dimension | Count | Cases |
| :-- | :--: | :-- |
| Normal scenarios | 4 | fp16 shared bias (bs4 1024³), bf16 per-batch bias (bs8 512×1024×512), short-N tail block pad (fp16 + bias, fp32 K-major weight, N=200) |
| Network shapes | 6 | GQA QKᵀ (Llama-3-8B head configuration, 5-dimension batch broadcasting), batched MHA QKᵀ with per-(sequence, head) key bias (rank 4, multi-dimensional per-batch bias), Attention PV (K-major B view), FFN Linear (3-D×2-D shared weight + bias), Linear weight gradient (dual K-major views), multi-LoRA (2-D×3-D A-side broadcasting) |
| Typical shapes | 9 | 2-D Linear (2048³), rank 6 dual-side broadcasting, degenerate shapes (M=0, K=0 with / without bias), 1k-level unaligned tail blocks (fp16 K=4×k_l1+1; fp32 `K%16∈[1..8]`; K-major weight / activation with K tail blocks, one case each) |
| Performance shapes | 4 | bs1 4096³ and bs32 128³ (fp16) and bs4 1024³ (fp32 exact / HF32) in the following table, marked `slow` |

Run the following command:

```bash
pytest test/matmul/batch_matmul/test_batch_matmul.py -v
```

## Performance Data

Device-side kernel time based on msprof (each case repeated 20 times taking the minimum Task Duration, vs `torch.bmm/matmul`, Ascend 950PR&950DT series products, mainline tiling):

![batch_matmul_perf_compare](../../../figures/batch_matmul.png)

| Case | This operator | torch | This operator TF/s | torch TF/s |
| :--- | :---: | :---: | :---: | :---: |
| bs8 256×1024×512 fp16 | 14.0us | 11.6us | 153.5 | 185.1 |
| bs1 4096³ fp16 | 411.1us | 371.5us | 334.3 | 369.9 |
| bs8 512³ fp16 | 14.6us | 11.3us | 147.4 | 189.0 |
| bs32 128³ fp16 | 2.7us | 3.3us | 50.4 | 40.7 |
| bs4 1024³ fp32 (exact) | 486.0us | 391.7us | 17.7 | 21.9 |
| bs4 1024³ **HF32** vs torch fp32 | **68.9us** | 391.7us | **124.7** | 21.9 |
| bs4 1024³ HF32 vs torch HF32 (mode aligned) | 68.9us | 58.3us | 124.7 | 147.2 |

- Large square fp16/fp32 trails the mainline by 1.1~1.25× (the remainder is the mainline strategy matrix: tail block splitting / StreamK / ND_FIXPIPE AIV cooperative write-back); deep-batch small matrices surpass the mainline (0.82×)
- The HF32 mode is 3~7× faster than any fp32 path (torch also supports `torch.npu.matmul.allow_hf32=True`, and after aligning the mode the mainline is still slightly better)
- The JIT convenience entry includes ~100ms framework re-trace overhead per call; for low-latency scenarios, use the `cannbotdsl.compile(op.run, *specs)` AOT path (`TensorSpec` describes the inputs and returns a repeatedly callable compiled artifact)
