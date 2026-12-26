# mega_full_index

This is the fused operator of the Layer-20 Indexer of DeepSeek V4.1 implemented based on CANNBotDSL, targeting Ascend 950PR&950DT series products
(ARCH 3510). One MIX kernel launch completes Indexer Prologue QW, Indexer Prologue K,
and Quant Lightning Indexer (QLI): it generates quantized Q and head weights, updates the K cache,
computes token scores, and outputs Top-512 indexes and candidate blocks. The entry is `mega_full_index()`, and the device profiling name is also `mega_full_index`.

## Applicable Products

- Ascend 950PR&950DT series products: Supported.

This operator is registered in the `ds41` group of the unified native packaging project, and the source code, `prologue.py`, `qli.py`, and precompiled
resources are installed with the group. After installation, import `mega_full_index` from `ops.mega_full_index`; for the packaging command, see
[the native packaging instructions](../../../packaging/README_en.md), and for the default export scope, see
[the native export entry](mega_full_index.py).

## Operator Description

### Model Specification and Support Scope

| Item | Convention |
| :--- | :--- |
| Batch / Sequence Length | `B=1/2/3/4`, physical rows per sequence `S=6/8/16`, total rows `T=B×S` |
| Model Dimensions | hidden size is 5120, the Q LoRA rank is 1280, and the K latent is 512 |
| Indexer heads | 32 Q heads share one K head, and each head has 128 dimensions |
| RoPE | The last 64 dimensions of Q/K, paired by adjacent even-odd dimensions |
| KV Length | 128-token paging; the logical KV length supports `1 ~ 1048576`, and the physical capacity is rounded up by 128 |
| Quantization | MXFP4, E2M1 data and E8M0 scale, with one scale shared per 32 dimensions |
| Sparse Output | Top-512 tokens; at most 2048 candidates, with each candidate covering 8 tokens |
| Core Count Scheduling | Queries the AIC/AIV resources of the current stream at runtime; 28/32 AICs have been verified |
| Metadata | Only retains the input slot and does not read the content; no need to call the QLI Metadata operator |

`T` denotes the number of physical input rows, `Qv=seqused_q[b]` of sequence `b` denotes the number of valid queries,
and `L=seqused_k[b]` denotes the valid KV length including the new tokens of this block.
Sequences are concatenated contiguously in batch order; sequence `b` occupies `[b*S,(b+1)*S)`, where the first `Qv` rows are valid and other rows output invalid indexes. The width of `block_table` determines the logical capacity,
and the valid length must not exceed that capacity; the number of physical cache pages can differ from the number of logical pages.

### Computation Flow

Let `BF16()` denote rounding to BF16, and `Quant4()` denote block-32 MXFP4 quantization:

```text
Q0 = MXMatmul(qr, wqb.T, descale_qr, descale_wqb)     # FP32
Q  = Quant4(RoPE_adjacent(Q0))                       # FP32 RoPE → MXFP4
W  = (x @ ww.T) / 64                                # FP32 output

Z  = BF16(latent @ wk.T)                            # FP32 accumulation → BF16
N  = BF16(Z.float() * rsqrt(mean(Z.float()²) + eps) * norm_weight)
K  = Quant4(BF16(RoPE_adjacent(N)))                  # written to the paged cache
```

The RoPE of Q/K applies only to the last 64 dimensions, computed by adjacent elements:

```text
even' = even * cos - odd * sin
odd'  = odd  * cos + even * sin
```

The caller provides sin/cos prepared by absolute position; every two adjacent columns store the coefficients of the same angle.
The RoPE of Q is computed in FP32; the Norm and RoPE of K are rounded to BF16 at the output respectively.
The Norm computes the mean square value along the 128 dimensions of each token, with epsilon fixed at `1e-20`.

FP4 uses **nearest-even**: exact midpoints select the even encoding, and negative zero is preserved.
The lower bound of the `amax` of each group is `6 × 2^-126`, the scale is rounded up to a power of two,
E2M1 data packs two dimensions per byte, and the low nibble corresponds to even dimensions.

Q uses adjacent-dimension RoPE, which differs from the pairing method of rotate-half; verify the numerical semantics when switching implementations.

QLI computes dot products on the dequantized Q/K, and the dot product outputs are rounded to BF16.
Head weights are converted to BF16 first, and the multiplication and accumulation of each head are also rounded to BF16 respectively:

```text
dot[h, j] = BF16(Q[h] @ K[j].T)
product   = BF16(ReLU(dot[h, j]) * BF16(W[h]))
score[j]  = BF16(score[j] + product)       # accumulated in head 0…31 order
```

The number of tokens visible to the `i`-th valid query (`i` starts from 0) within each sequence is:

```text
visible(i) = clamp(L - Qv + i + 1, 0, L)
```

Invisible positions participate in selection as negative infinity. The operator outputs at most 512 tokens with the highest scores, publishes them in ascending order of token
position, and fills `-1` for the insufficient part. Candidates are selected by the maximum score of each 8-token block, always including
the newest visible block; when visible blocks do not exceed 2048, all blocks are output, and Top-2048 selection is performed when exceeded.
Candidate indexes are logical block numbers and are not guaranteed to be sorted by score or position.

The fusion boundary excludes the Compressor, QR generation and FP8 quantization, weight NZ preparation, or RoPE coefficient generation,
and these data are provided by the network upstream. This operator does not provide backward computation.

## Python API

```python
from samples.attention.mega_full_index.mega_full_index import (
    mega_full_index,
    prepare_mega_full_index,
)

def mega_full_index(
    x, qr, wqb, ww, descale_qr, descale_wqb, q_rope_sin, q_rope_cos,
    latent, wk, norm_weight, k_rope_sin, k_rope_cos,
    k_cache, k_scale_cache, cache_index,
    cu_seqlens_q=None, cu_seqlens_k=None,
    seqused_q=None, seqused_k=None, cmp_residual_k=None,
    block_table=None, output_idx_offset=None, metadata=None,
    *,
    softmax_scale=1.0 / 64.0,
    norm_eps=1e-20,
    storage_mode=1,
    topk=512,
    quant_mode=1,
    max_seqlen_q=-1,
    mask_mode=3,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="PA_BBND",
    return_value=False,
    candidate_topk_blocks=2048,
    candidate_block_size=8,
    q=None,
    descale_q=None,
    w=None,
): ...
```

`mega_full_index()` prepares workspaces and executes, returning 8 tensors.
`prepare_mega_full_index()` has the same parameter order, but `softmax_scale` and `norm_eps` are required keyword parameters;
it returns a prepared object holding the inputs, outputs, and workspaces, and calling its `run()` executes and returns outputs in the same order.
When calling repeatedly, reuse the prepared object to avoid repeated workspace allocation.

### Input Tensors

There are 24 external tensor slots in total, and optional slots pass `None`. All non-empty tensors reside on the same NPU
and use contiguous ND layouts, except for the three NZ weights and the caches that explicitly allow inter-page padding.
E8M0 is passed as UINT8 or an equivalent E8M0 byte carrier.

| # | Parameter | shape | dtype / format | Meaning and Requirements |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `x` | `[T,5120]` | BF16 / ND | W projection input |
| 2 | `qr` | `[T,1280]` | FP8 E4M3FN or UINT8 / ND | Quantized Q LoRA input |
| 3 | `wqb` | `[4096,1280]` | FP8 E4M3FN or UINT8 / FRACTAL_NZ | Q projection weight, 4096=32×128 |
| 4 | `ww` | `[32,5120]` | BF16 / FRACTAL_NZ | Head weight projection matrix |
| 5 | `descale_qr` | `[T,20,2]` | E8M0 bytes / ND | block-32 scale of `qr` |
| 6 | `descale_wqb` | `[4096,20,2]` | E8M0 bytes / ND | block-32 scale of `wqb` |
| 7 | `q_rope_sin` | `[T,64]` | FP32 / ND | Q tail RoPE sine coefficients |
| 8 | `q_rope_cos` | `[T,64]` | FP32 / ND | Q tail RoPE cosine coefficients |
| 9 | `latent` | `[T,512]` | BF16 / ND | K latent provided by the Compressor |
| 10 | `wk` | `[128,512]` | BF16 / FRACTAL_NZ | K projection weight |
| 11 | `norm_weight` | `[128]` | FP32 / ND | K RMSNorm weight |
| 12 | `k_rope_sin` | `[T,64]` | FP32 / ND | K tail RoPE sine coefficients |
| 13 | `k_rope_cos` | `[T,64]` | FP32 / ND | K tail RoPE cosine coefficients |
| 14 | `k_cache` | mode 1: `[P,16,544]`; mode 0: `[P,128,1,64]` | UINT8 / ND | Contains historical K, updated in place; `P` is the physical page count |
| 15 | `k_scale_cache` | mode 0: `[P,128,1,4]` | UINT8 / ND or `None` | Must be provided in mode 0; must be `None` in mode 1 |
| 16 | `cache_index` | `[T]` | INT64 / ND | Physical token slots; `-1` skips the write |
| 17 | `cu_seqlens_q` | `[B+1]` | INT32 / ND | Must be provided, with the content `[0,S,2*S,...,B*S]` |
| 18 | `cu_seqlens_k` | — | `None` | Pass `None` in the current PA scenario |
| 19 | `seqused_q` | `[B]` | INT32 / ND | Must be provided, the number of valid queries `Qv` |
| 20 | `seqused_k` | `[B]` | INT32 / ND | Must be provided, the valid KV length `L` |
| 21 | `cmp_residual_k` | — | `None` | Currently only ratio 1 is supported |
| 22 | `block_table` | `[B,max_pages]` | INT32 / ND | Must be provided, the mapping from logical pages to physical pages |
| 23 | `output_idx_offset` | `[T,1]` | INT32 / ND or `None` | Adds an offset to valid TopK token indexes; does not change candidate block numbers |
| 24 | `metadata` | `[1024]` | INT32 / ND or `None` | Contiguous placeholder tensor whose content is not read |

Weights should be prepared as FRACTAL_NZ at load time, and the wrapper does not perform implicit quantization, format casts, or input copying.
When `metadata=None`, the preparation layer allocates a placeholder tensor and does not launch Metadata computation.

### Attributes and Preallocated Outputs

| Attribute | Default Value | Currently Supported |
| :--- | :--- | :--- |
| `softmax_scale` | `1/64` | Fixed at `1/64` |
| `norm_eps` | `1e-20` | Fixed at `1e-20` |
| `storage_mode` | `1` | `0`: separated cache; `1`: combined cache |
| `topk` | `512` | Fixed at 512 |
| `quant_mode` | `1` | MXFP4 |
| `mask_mode` | `3` | right-bottom causal |
| `cmp_ratio` | `1` | No compression |
| `layout_q` / `layout_k` | `"TND"` / `"PA_BBND"` | Fixed at the preceding layouts |
| `max_seqlen_q` | `-1` | Usually keep the default value, and the number of valid rows is given by `seqused_q` |
| `return_value` | `False` | Whether to return the scores corresponding to TopK |
| `candidate_topk_blocks` | `2048` | Fixed at 2048 |
| `candidate_block_size` | `8` | Fixed at 8 |

`q`, `descale_q`, and `w` default to `None`, and you can pass contiguous NPU tensors with the same shape and dtype as the
corresponding outputs. After passing in, data is written directly to the buffer without pre-zeroing, and the return value keeps the object alias.

### Return Value

```text
(q, descale_q, w, k_cache,
 indices, values, candidate_indices, candidate_length)
```

| Output | shape | dtype | Description |
| :--- | :--- | :--- | :--- |
| `q` | `[T,32,64]` | UINT8 | packed E2M1 Q |
| `descale_q` | `[T,32,2,2]` | UINT8 | The 4 E8M0 scales of each head |
| `w` | `[T,32]` | FP32 | Head weights already multiplied by `1/64` |
| `k_cache` | Same as input | UINT8 | Updated in place, returning the same tensor object as the input |
| `indices` | `[T,1,512]` | INT32 | TopK token indexes in ascending position order, filled with `-1` when insufficient |
| `values` | `[T,1,512]` or `[0]` | BF16 | Returns the corresponding scores when `return_value=True`, with invalid items as negative infinity; otherwise empty |
| `candidate_indices` | `[T,1,2048]` | INT32 | Logical 8-token block numbers, filled with `-1` outside the valid prefix |
| `candidate_length` | `[T,1]` | INT32 | The number of valid candidates of each query |

The `k_scale_cache` of mode 0 is updated in place and does not add return items.
Indexes of non-valid query rows are filled with `-1`, and the candidate length is 0.

## Paged Cache Formats

### Mode 1: combined cache, default

Each page contains 128 tokens, with 16 groups in total; each group contains 8 tokens and occupies 544 bytes:

```text
k_cache[P,16,544]

*Per group* [0:512]   = *packed E2M1 data of tokens 0…7, 64 bytes per token*
          [512:544] = *E8M0 scale of tokens 0…7, 4 bytes per token*
```

Within each group, the data of all tokens is stored first, followed by the scales of all tokens, and interleaving by the 68-byte record of a single token is not allowed.
Within a page, storage is contiguous, requiring `stride(2)=1` and `stride(1)=544`, with a page stride of at least 8704 bytes;
inter-page padding is supported.

### Mode 0: separated cache

```text
k_cache[P,128,1,64]        # packed E2M1
k_scale_cache[P,128,1,4]   # E8M0 scale
```

Token rows within a page are contiguous, and the two caches have the same page count and device.
The stride of the data cache is `(page_stride,64,64,1)`, and the scale cache is
`(scale_page_stride,4,4,1)`; page strides are at least 8192 and 512 bytes respectively, and inter-page padding is allowed.

### Addressing and Update Semantics

`block_table[b,logical_page]` gives the physical page number, and active page numbers must be within `[0,P)`.
`cache_index` uses physical token slots instead of logical token indexes:

```text
physical_page = cache_index // 128
page_offset   = cache_index % 128
```

In mode 1, the group number is `page_offset//8`, and for the `r=page_offset%8`-th token within the group,
the data offset is `r*64` and the scale offset is `512+r*4`.

`cache_index=-1` does not write; when multiple input rows write to the same slot, the last row in input order takes effect,
and other cache bytes keep their original values.

Out-of-bounds page numbers and slots above belong to the caller contract: `mega_full_index()` and
`prepare_mega_full_index()` only validate meta information such as shape/dtype/stride and do not read tensor content,
so they do not introduce Device-to-Host synchronization or affect Graph capture. When a fallback is needed, call once at first integration
`check_page_bounds(k_cache, block_table, cache_index)`,
which raises an error directly when out of bounds (the function itself triggers a D2H and should not be placed in the hot path). The caller should prepare historical caches in the corresponding format before execution,
and the wrapper does not migrate between the two formats automatically. Mode 1 uses the combined PA byte layout required by the candidate consumption layer,
which does not replace the concatenation validation of downstream operators.

## Quick Start

The operator depends on CANNBotDSL 0.8.3, the matching PyTorch/torch_npu, and CANN; for environment configuration, see
[Environment Preparation](../../../docs/zh/guide/getting-started/environment.md). After loading the CANN environment, execute from the repository root directory:

```bash
export PYTHONPATH="$PWD:$PWD/test:$PYTHONPATH"
export CANNBOTDSL_CACHE_DIR="$PWD/.cache/cannbotdsl"
```

The following example reuses synthetic inputs generated by the repository test tool and runs `B=1,S=6,KV=8192` in mode 1.
The input tool is for demonstration only; actual networks should provide their own projection weights, FP8 QR, latent, position parameters, and historical cache.

```python
import torch
import torch_npu
from samples.attention.mega_full_index.mega_full_index import (
    mega_full_index,
    prepare_mega_full_index,
)
from mega_full_index.test_mega_full_index import make_inputs

inputs = make_inputs(seq=6, kv=8192)

# Direct call: internally prepares workspaces and executes the fused kernel once.
outputs = mega_full_index(**inputs, storage_mode=1)
q, descale_q, w, cache, indices, values, candidates, candidate_length = outputs
assert cache is inputs["k_cache"]

# Repeated calls: reuse input references, workspaces, and output buffers.
prepared = prepare_mega_full_index(
    **inputs,
    softmax_scale=1.0 / 64.0,
    norm_eps=1e-20,
    storage_mode=1,
)
outputs = prepared.run()  # compiled on the first execution of the corresponding configuration
outputs = prepared.run()
torch.npu.synchronize()
print(outputs[4].shape)   # torch.Size([6, 1, 512])
```

To preallocate QW outputs, pass the `q`, `descale_q`, and `w` buffers at preparation time:
shapes are `[T,32,64]`, `[T,32,2,2]`, and `[T,32]` respectively,
and dtypes are UINT8, UINT8, and FP32 respectively.

For mode 0 calls, prepare the separated data/scale caches first and then pass `storage_mode=0`;
the other inputs and output order are the same.

## Deterministic Computation

Repeated execution with the same input, as well as replay after Graph capture, produces item-by-item identical public outputs (covered by the `repeat` and `graph`
test cases). The tie-breaking of candidate blocks with equal scores is fixed by the implementation and does not depend on execution order.

## Precision Testing

Tests are concentrated in
[test_mega_full_index.py](../../../test/attention/mega_full_index/test_mega_full_index.py),
covering input construction, an independent CPU golden, stage debugging, complete regression, and profiling entries.

The original 9 B=1 device test cases are retained; 24 new batch test cases cover B=2/3/4, S=6/8/16, two cache modes, and long KV, plus 3 illegal batch/metadata rejection checks and 1 native export domain check. Criterion self-checks (`pack_cache`/`unpack_cache` byte contracts,
E2M1 midpoints and negative zero, candidate block selection reference, chunked scoring reference, public signatures, and task split coverage)
are run once by the session-level fixture `reference_selfcheck`, occupying no device and not counted separately in the test case count.

### Execution Commands

```bash
# B=1 and B=2/3/4 regression; core counts are obtained automatically.
python -m pytest -q test/attention/mega_full_index/test_mega_full_index.py \
  test/attention/mega_full_index/test_mega_full_index_batch.py

# Sample import check.
python -c "from samples.attention.mega_full_index.mega_full_index import mega_full_index, prepare_mega_full_index"

# Single-case reproduction: use the core counts available on the current platform; no need to pass core counts.
python test/attention/mega_full_index/test_mega_full_index.py \
  --worker --regression-case s8-kv8192-m1-values

# Explicit debugging entries, not part of regression cases.
python test/attention/mega_full_index/test_mega_full_index.py --worker --stage fp4
python test/attention/mega_full_index/test_mega_full_index.py \
  --worker --stage qw --seq 8 --kv 8192
```

`--stage k` and `--stage qli` can independently debug the corresponding stages; they also query the currently available core counts.
The FP4-specific entry checks midpoints/adjacent points, negative zero, and the minimum scale.

The CPU golden independently implements the computation and selection logic. The K projection explicitly executes
`latent.float() @ wk.float().T`, converts the result to BF16 and then to FP32 before entering the Norm;
QK of long KV is computed in chunks to limit CPU memory. Q/scale, K cache/scale, and per-token BF16
scores are compared exactly item by item; W uses `rtol=0.02, atol=0.02`. TopK, values, and padding are checked exactly;
candidate checks cover block maximum scores, counts, uniqueness, the newest visible block, and selection thresholds, with threshold ties allowing legal candidate sets.
Tests validate according to the preceding numerical boundaries, which is not equivalent to layer-by-layer comparison with the full-precision computation of the original model.

## Performance

`--output` must be a new or empty directory; the same entry also supports `--mode pmu` and `--mode trace`
(external PipeTimeline collection entry).

```bash
python test/attention/mega_full_index/test_mega_full_index.py --profile \
  --seq 8 --kv 8192 --storage-mode 1 --mode latency --samples 31 \
  --output .cache/l20_indexer/profile_s8
```

Sampling configuration: B=1, S=8, KV=8192 (physical capacity 8192 = 64 pages × 128 tokens),
storage_mode=1 (combined cache), `return_value=False` (index output only),
32 AICs (`mix_blocks=32`), CANNBotDSL 0.8.0, and CANN 9.2 weekly; Graph replays 31 times,
with 128 MiB L2 evicted before each call; the device `Duration(us)` of `mega_full_index` in
`kernel_details.csv` is counted, excluding compilation, CPU golden, and host submission intervals, in µs:

| Round | min | p50 | p95 |
| --: | --: | --: | --: |
| 1 | 29.386 | 30.650 | 31.374 |
| 2 | 30.746 | 31.430 | 32.200 |
| 3 | 28.429 | 29.217 | 30.130 |

The p50 of three consecutive rounds on the same shape is 29.2 / 30.7 / 31.4 µs, and earlier single rounds fall within 27.4 ~ 32.8 µs,
belonging to the same fluctuation range: the machine is shared by multiple users, single-round differences do not serve as optimization conclusions, and cross-version comparisons require the same machine,
the same configuration, and medians of multiple rounds. This table covers only the shape S8/KV8192.
