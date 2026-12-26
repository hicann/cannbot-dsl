# MegaReindex

## Operator Description

`mega_reindex` is a single-kernel implementation of the DeepSeek V4.1 candidate consumption layer Indexer, targeting Ascend 950PR&950DT series products and based on CANNBotDSL. The operator merges `QuantX → WQ_A → RMSNorm/QuantQr → WQ_B/RoPE/FP4 Quant → candidate constraint QK/Head Reduce → TopK` into one NPU kernel launch and outputs the compressed KV indexes used by sparse attention.

In the model configuration, L24, L28, L32, and L36 have the same Indexer structure: `hidden_size=5120`, `q_lora_rank=1280`, `index_n_heads=32`, `index_head_dim=128`, and `compress_ratio=1`. They jointly consume the candidate blocks and Index K published by L20. Therefore the four layers can reuse the same operator program, and only the activations and weights of each layer need to be passed in. The operator does not receive or hardcode the layer id.

`attn_norm`, candidate generation of the candidate source layer, and Index K generation and cache update are not in this operator. The current performance and migration regression cover L24, B=1, S=8, and kv_s=8192. L28/L32/L36 are confirmed compatible in API and structure, and real layer weights should still be used for network-wide acceptance.

## Implementation Logic

Within one MIX launch, the following stages are connected by full-core synchronization points, and the launched core count uses the available quota of the current stream of the input device:

1. **QuantX**: Converts BF16 `x[T,5120]` into the MXFP8 data and scales used by WQ_A.
2. **Projection and candidate parallelism**: Cube core regions execute WQ_A and `weights_proj` in parallel; the Vector simultaneously expands the candidate blocks of each row into compact block-level masks and computes the causal visible length.
3. **RMSNorm + QuantQr**: The WQ_A result passes through RMSNorm, uses `norm_weight` (RMSNorm gamma), and is quantized into the WQ_B input.
4. **WQ_B + RoPE + FP4 Quant**: Produces 32 query heads of 128 dimensions, performs adjacent-element paired RoPE on the last 64 dimensions, and then generates the in-repo native packed MXFP4 query and E8M0 scales.
5. **Candidate constraint score**: Executes MXFP4 QK with 256 K tokens as an N tile. After the L0C result is converted to BF16, it is handed directly to the Vector, which sequentially executes ReLU, per-head BF16 fused multiply-add, and candidate/causal masks, and outputs the BF16 score.
6. **Exact TopK**: Two passes of BF16 key histograms find the threshold, and threshold-tied indexes are compressed within UB. Ties prefer smaller positions, the final output is in ascending position order, and empty slots are written with `-1`.

Stages use `global_sync_all()` to guarantee dependencies and `onchip_rewind()` to reset on-chip allocations. The workspace carries only data that must be saved across stages and introduces no extra operator launch.

## Python API

```python
from attention.mega_reindex.mega_reindex import (
    MegaReindexTailWorkspace,
    mega_reindex,
    prepare_mega_reindex,
)
```

The main entry:

```python
mega_reindex(
    x, wqa, descale_wqa, ww, norm_weight,
    wqb, descale_wqb, rope, key=None, descale_key=None,
    *, front_workspace=None, tail_workspace=None,
    norm_eps=1e-20, softmax_scale=1/64, topk=512,
    candidate_block_indices, candidate_block_length,
    cu_seqlens_q, cu_seqlens_k=None, seqused_q, seqused_k,
    candidate_block_size=8, mask_mode=3, cmp_ratio=1,
    layout_k="TND", block_table=None, k=None, descale_k=None,
) -> torch.Tensor
```

`prepare_mega_reindex(...)` has the same API and returns `(program, args, front_workspace, tail_workspace)`. It is used for precompilation, graph capture, or explicit launch management by upper layers.

## Input Parameters

Let `B=seqused_q.numel()`, `T=B*S`, and `kv_s=key.shape[0]//B`.

| Parameter | dtype | Shape / Layout | Description |
| --- | --- | --- | --- |
| `x` | BF16 | `[T,5120]` ND | Input activations of the current candidate consumption layer. |
| `wqa` | FP8 E4M3/INT8/UINT8 byte view | `[5120,1280]` FRACTAL_NZ | WQ_A weight; NZ pre-processing must be completed before timing. |
| `descale_wqa` | E8M0 | `[80,1280,2]` ND | Paired E8M0 scales of WQ_A, one group per 64 elements along K. |
| `ww` | BF16 | `[32,5120]` FRACTAL_NZ | `weights_proj` weight, excluding `softmax_scale`. |
| `norm_weight` | BF16 | `[1280]` | Gamma parameter of RMSNorm after WQ_A. |
| `wqb` | FP8 E4M3/INT8/UINT8 byte view | `[4096,1280]` FRACTAL_NZ | WQ_B weight, outputting 32×128 queries. |
| `descale_wqb` | E8M0 | `[4096,20,2]` ND | Paired E8M0 scales of WQ_B, one group per 64 elements along K. |
| `rope` | FP32 | `[T,32,2]` | 32 adjacent rotation dimension pairs per token, shared by all heads. `rope[t,pair,0]` is cos and `rope[t,pair,1]` is sin, applied to the last 64 dimensions. |
| `key` | UINT8 | `[B*kv_s,1,64]` | In-repo packed MXFP4 E2M1 Index K; each 128-dimension key occupies 64 bytes. |
| `descale_key` | E8M0 | `[B*kv_s,1,2,2]` | E8M0 scales of Index K, four groups of 32 elements in total. |
| `candidate_block_indices` | INT32 | `[T,1,2048]` | batch-local candidate block numbers within the valid prefix of each row; block numbers must be unique. |
| `candidate_block_length` | INT32 | `[T,1]` | Number of valid candidate blocks per row, in the range `[0,2048]`. |
| `cu_seqlens_q` | INT32 | `[B+1]` | Equal-capacity Q batch boundaries, requiring `cu_seqlens_q[b]=b*S`. |
| `cu_seqlens_k` | INT32 | `[B+1]` | Equal-capacity K batch boundaries, requiring `cu_seqlens_k[b]=b*kv_s`. |
| `seqused_q` | INT32 | `[B]` | Number of actually valid queries per batch, in the range `[0,S]`. |
| `seqused_k` | INT32 | `[B]` | Number of actually valid keys per batch, in the range `[0,kv_s]`. |
| `front_workspace` | workspace/None | `FrontWorkspace(T,device)` | Optional front workspace; repeated calls should reuse it. |
| `tail_workspace` | workspace/None | `MegaReindexTailWorkspace(T,kv_s,device,topk)` | Optional compact workspace; repeated calls should reuse it. |
| `norm_eps` | Python float | positive finite value | RMSNorm epsilon, with the model default `1e-20`. |
| `softmax_scale` | Python float | finite value | `weights_proj` scaling, with the model default `1/64`. |
| `topk` | Python int | Multiple of 64 | Number of indexes to return; requires `64<=topk<=kv_s<=16384`. |
| `candidate_block_size` | Python int | Fixed 8 | Each candidate block covers 8 compressed positions. |
| `mask_mode` | Python int | Fixed 3 | Joint constraint mode of candidate blocks, actual lengths, and causal. |
| `cmp_ratio` | Python int | Fixed 1 | Compression ratio of L24/L28/L32/L36. |

Additional shape constraints: `T>0`, `B>0`, `T%B==0`, and the paired-token score template requires a positive even `S=T/B`. All tensors must be on the same NPU device, and strides and NZ storage formats must satisfy the runtime checks.

## Output Parameters

Returns INT32 `indices[T,topk]`:

- Valid positions are batch-local compressed KV indexes, sorted in ascending position order;
- When BF16 scores are equal, the smaller index is preferred;
- When positions are invisible, non-candidate, or insufficient valid positions exist, `-1` fills the rest;
- The same workspace must not be used by multiple concurrent streams at the same time.

## Examples

```python
import torch
from attention.mega_reindex.mega_reindex import FrontWorkspace
from attention.mega_reindex.mega_reindex import (
    MegaReindexTailWorkspace,
    mega_reindex,
)

B, S, kv_s, topk = 1, 8, 8192, 512
T = B * S
front_ws = FrontWorkspace(T, x.device)
tail_ws = MegaReindexTailWorkspace(T, kv_s, x.device, topk=topk)

# NZ pre-processing of wqa, ww, and wqb, compilation, and workspace allocation should all be completed before timing.
indices = mega_reindex(
    x, wqa, descale_wqa, ww, norm_weight,
    wqb, descale_wqb, rope, key, descale_key,
    front_workspace=front_ws, tail_workspace=tail_ws,
    norm_eps=1e-20, softmax_scale=1/64, topk=topk,
    candidate_block_indices=candidate_block_indices,
    candidate_block_length=candidate_block_length,
    cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
    seqused_q=seqused_q, seqused_k=seqused_k,
)
torch.npu.synchronize()
assert indices.shape == (T, topk)
assert indices.dtype == torch.int32
```

For the complete reusable call function, see `run_example()` in `test/attention/mega_reindex/test_mega_reindex.py` in the repository.

## Performance Optimization Strategies

- **Single-kernel fusion**: The six computation stages produce only one launch, eliminating small operator scheduling and intermediate GM round trips.
- **Cube/Vector parallelism**: WQ_A and `weights_proj` use different Cube core regions. Candidate processing executes on the Vector at the same time and completes before the dependency barrier.
- **Direct NZ weight input**: WQ_A, WQ_B, and `weights_proj` are pre-converted to FRACTAL_NZ outside the flow. Format conversion cost is not counted at runtime, improving L1/L0B movement efficiency.
- **Tile data flow**: The output tiles of WQ_A are selected by `get_qbmm_mx_tile_config` based on matrix sizes, transpose configuration, and the device resource information used by the template, and N is not fixed to 128. MXFP4 QK currently uses the N=256 key tile, and its Cube results are handed through L0C→UB directly to the Vector for ReLU, weight fusion, and masking.
- **Double buffering**: The K, scale, L0B, L0C, and UB handoff of QK use pipeline depths suitable for the current tile, covering movement and computation.
- **Native packed MXFP4 computation**: Q/K keep the in-repo E2M1 packed data and E8M0 scales, avoiding full decoding to GM first.
- **Preserving numerical boundaries**: QK converts from FP32 L0C to BF16. ReLU and per-head fused multiply-add execute with BF16 semantics, consistent with the L24 reference path.
- **Block-level candidate mask**: 1 byte is saved per 8 tokens. When B=1, S=8, and kv_s=8192, the mask drops from 65536 bytes to 8192 bytes, and the number of zeroing and scatter operations decreases.
- **128-lane Vector score**: Each Vector segment processes 128 lanes, reducing loop and instruction overhead.
- **Exact stable TopK**: Two passes of BF16 histograms and UB tie compression replace generic sorting and extra kernels, and strict tie-breaks are preserved.
- **Compilation and workspace caching**: The cache key includes T, B, kv_s, topk, scalars, and the tensor spec. The four layers of the same shape reuse the program. Workspaces are allocated at network initialization.

WQ_B/Query uses the fixed `M16/N128/K256` tile, keeping the existing RoPE/FP4 post-processing layout.
The 32 N tiles of each M tile are cyclically assigned by the currently available Cube core count. With 28 cores,
cores 0–3 each execute two N tiles, and cores 4–27 each execute one. This rule does not depend on
the baseN automatically selected by the generic MX template by core count. WQ_A still uses the generic template to select tiles.

## Environment and Usage

This directory contains all operator source code. Production entries depend only on the Python standard library, PyTorch,
torch_npu, and CANNBotDSL, and no longer import other samples directories or other repositories.
reindex_front.py provides front quantization, projection, normalization, FrontWorkspace, and static weight pre-processing.
reindex_query.py provides WQ_B/RoPE/FP4 query generation.
reindex_tail.py provides candidate and PA preparation, score, and stable TopK.
reindex_runtime.py provides parameter validation, runtime adaptation, and inline MX scale/FP8/FP4 common functions.
reindex_matmul.py and reindex_mx.py keep independent low-level matrix multiplication templates.
These phases are unrolled inside the main kernel, and the runtime is still one launch.

In an environment with CANN, torch/torch_npu, and CANNBotDSL installed, enter the repository from the parent directory of the clone with the default name
`cannbot-dsl`, and add `samples` to the module search path:

```bash
cd cannbot-dsl
PYTHONPATH="$PWD/samples${PYTHONPATH:+:$PYTHONPATH}" python3.12 -c "from attention.mega_reindex.mega_reindex import mega_reindex"
```

The operator is used as source code. The first call compiles by shape, and subsequent calls reuse the in-process compilation cache.
The operator entry and `FrontWorkspace` are imported from the main source module. `prepare_weight_nz` is located in
`reindex_front.py`, and `prepare_wqa_nz` and `prepare_wqb_nz` are located in `reindex_front.py`.
Samples and tests use the repository-unified `_samples_path.load_sample` to load the corresponding source files.

## PA Paged Cache (`PA_BBND`)

The new layout_k="PA_BBND" and block_table are compatible with the PA cache byte layout of
quant_sparse_lightning_indexer_dsl in the repository.
The old positional arguments key/descale_key remain supported. The in-repo names k/descale_k
can also be used as keyword aliases, and the two names must not be provided for the same input at the same time.

| Parameter | TND | `PA_BBND` |
| --- | --- | --- |
| k / key | UINT8 [B*kv_s,1,64] | UINT8 [P,page_size/8,544] |
| descale_k / descale_key | UINT8/E8M0 [B*kv_s,1,2,2] | Must be None; scales are embedded in k |
| block_table | Must be None | Required INT32 [B,max_pages] |
| cu_seqlens_k | Required | Must be None |
| seqused_k | INT32 [B] | INT32 [B], number of actually valid tokens |
| workspace kv_s | TND per-batch capacity | Logical capacity of the page table `max_pages*page_size`, or the compatible `min(max_pages*page_size,16384)` |

page_size is a multiple of 16, in the range [16,1024].
The logical capacity of a short PA requires `topk<=capacity<=16384`. Larger capacities use the long PA compact candidate path, with an upper limit of 1,048,704.
The first 512 bytes of each 8-token block store K, and the last 32 bytes store scales.
The two in-page axes of K must be contiguous, and padding between physical pages is allowed.
block_table must be contiguous, and the caller ensures that active page table entries are valid physical page numbers within [0,P);
whole pages beyond the valid length do not read the page table, and -1 can be used as a placeholder.
The value of seqused_k must be within [0,logical capacity].
Candidate block numbers are still batch-local logical 8-token block numbers, and the output is logical token indexes,
which never return physical page numbers. The equal-capacity B*S and positive even S constraints of Q remain unchanged.

Data path:
L20 packed PA cache -> the Vector of this kernel reads by page table -> UB splits K/scale
-> temporary GM -> existing MXFP4 QK -> BF16 score -> TopK.
PA reading is parallel to the WQ_A/weights_proj Cube projection and reuses the existing full-core barrier,
requiring no extra paging unpack kernel. A short PA reads and temporarily stores K/scale by actually valid pages. A long PA temporarily stores only the K/scale of candidate blocks.

The temporary workspace increment of a short PA is 68*B*logical capacity bytes plus a 4*(B+1) byte internal prefix.
When B=1 and the capacity is 8192, this is 544 KiB plus 8 bytes. The first prepare allocates, and repeated calls reuse it.
The same workspace must not be used for concurrent streams at the same time.
After updating the page table, cache content, or seqused_k in place, the next call reads the new values,
and no recompilation is needed. Upstream L20 writes must be made visible through same-stream ordering or events.

Call sketch (the other arguments follow the original API):

```python
indices = mega_reindex(
    x, wqa, descale_wqa, ww, norm_weight, wqb, descale_wqb, rope,
    k=l20_packed_cache, descale_k=None,
    layout_k="PA_BBND", block_table=block_table,
    candidate_block_indices=candidate_block_indices,
    candidate_block_length=candidate_block_length,
    cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, seqused_k=seqused_k,
    front_workspace=front_ws, tail_workspace=tail_ws,
)
```

The TND default path continues to use the original compilation template. The PA page size, capacity, and stride
belong to the compilation signature. This extension adds no QSLI metadata input and does not change the final [T,topk] output.

### Million-Level Logical Addresses

A long PA reads at most 2048 8-token blocks from the candidate table per query, and the physical page stride must be 8-byte aligned.
The TopK output is still in-batch logical token indexes. When adjacent queries have the same valid candidate prefix, the K/scale temporary storage can be shared.
Candidate planning is parallel to WQ_A/weights_proj, and K/scale movement is parallel to WQ_B.

When explicitly creating a workspace, `ws.kv_s` keeps the passed value, and internal score and mask are allocated by
`ws.storage_kv_s = min(ws.kv_s, 16384)`. For a long PA, `ws.kv_s` can be the page table logical capacity or 16384,
and must match the query row count, topk, device, and actual buffer. Old full-capacity workspace objects need to be recreated.

| `seqused_k` (number of valid tokens) | Number of 128-token pages | `block_table.shape` | `ws.kv_s` |
| ---: | ---: | --- | --- |
| 1,048,576 | 8192 | `[B,8192]` | 1,048,576 or 16,384 |
| 1,048,578 | 8193 | `[B,8193]` | 1,048,704 or 16,384 |

For a long PA, the score is ordered by compact candidate slots. The first 2048 items of `pa_map[T,2049]` store the logical block mapping,
and the last item is the internal scheduling marker. The K/scale temporary storage, mapping, and internal prefix add up to
`68*T*16384 + 4*T*2049 + 4*(B+1)` bytes.

The test entry is located in `test/attention/mega_reindex` in the repository and is not released with the operator package.
Regression commands (run from the repository root directory):

```bash
python3.12 -m pytest -m npu test/attention/mega_reindex
```

```bash
python3.12 test/attention/mega_reindex/test_mega_reindex.py smoke
```

```bash
python3.12 test/attention/mega_reindex/test_mega_reindex.py verify-pa
python3.12 test/attention/mega_reindex/test_mega_reindex.py verify-pa-batch
```

The tests generate inputs themselves and compare the PA addressing results with the same-byte TND path, without depending on other repositories,
real model files, or external test data. The first command covers four page sizes, physical page padding,
out-of-order page tables, short lengths, empty candidates, invalid queries, and page table updates, and checks only accuracy consistency.
The second command covers B=2, S=6, and multiple batches with independent physical pages.

Each prepare and program-returning Python call queries resources by the current stream of the input device
and determines the launched core count by `min(Cube, Vector // 2)`. The two-way projection requires at least 2 Cubes / 4 Vectors.
Projection partitioning, data traversal, and synchronization use the same quota, and the compilation cache includes the core count. After switching the stream quota, the corresponding program is selected automatically.
A graph needs to warm up under the target core quota first and then be explicitly captured with that stream. Recapture after the core quota changes.
The candidate stage keeps the original whole-batch loading when the whole-batch metadata does not exceed the local `get_mem_size("ub") / 64`.
When the budget is exceeded, only the two Q/K boundaries and two valid lengths of the current batch are loaded,
a total of 24 bytes of logical INT32 metadata, preventing UB allocations from growing indefinitely with the total batch count.

The scale parameter uses `torch.float8_e8m0fnu`, and weight pre-processing functions directly return E8M0 scales.
For compatibility with the original patch, UINT8 inputs with the same byte encoding are also accepted. Internally only dtype views are used,
with no numeric conversion, and the quantization encoding, shapes, and computation formulas are unchanged.

The NPU CI uses the existing `test_mega_reindex.py` to execute the smoke, PA, and multi-batch scenarios separately,
and verifies result consistency for non-identity RoPE, different stream core quotas, and graph replay.

### Reference Snapshot for Performance Re-testing

`test_mega_reindex.py benchmark` requires a reference snapshot whose inputs are exactly the same as the script under test. The repository
does not ship `baseline.pt`. First run `test_mega_reindex.py capture` in the DSL environment of the reference implementation,
then explicitly pass `--reference` in the environment under test:

```bash
python3.12 test/attention/mega_reindex/test_mega_reindex.py capture \
  /path/to/reference_setup.py /path/to/baseline.pt
python3.12 test/attention/mega_reindex/test_mega_reindex.py benchmark \
  /path/to/candidate_setup.py /path/to/profile_output \
  --reference /path/to/baseline.pt --samples 30
```

The two setup scripts should define the same set of deterministic inputs plus `program`, `args`,
`candidate_block_length`, `num_blocks`, `front_workspace`, and
`tail_workspace`. The reference snapshot is generated by an independent process of the original implementation, and results under test must not serve as
the reference. If files are not provided or the snapshot lacks `full/tail/indices` and
`full/tail/score`, the performance script reports an error before starting NPU work.

## Native Packaging

`mega_reindex` has been added to the `ds41` group. `export_mega_reindex()` reuses the runtime
`compile_mega_reindex()`, constructs only TensorSpec, allocates no tensors, and executes no NPU kernels.
The default release covers TND and PA128 configurations with B=1, S=6/8/16, KV capacity 8192, topk=512, and 32 Cube cores.
Weights use the existing NZ ABI, with norm_eps=1e-20 and softmax_scale=1/64.
The default PA configuration uses a compact physical page pool, and shapes and strides must be consistent with the released TensorSpec.
The capacity upper limit of Native release configurations is 16384, and million-level PA uses source JIT.

You can specify a JSON file through `CANNBOTDSL_DS41_PROFILES` to override the default configuration. For example:

```json
{"mega_reindex":[{"batch":1,"seq_len":8,"length":8192,"page_size":0,"cube_cores":32},{"batch":1,"seq_len":8,"length":8192,"page_size":128,"cube_cores":32}]}
```

`page_size=0` denotes TND, and a non-zero value denotes the PA paged KV layout. The other optional fields are `topk`,
`norm_eps`, and `softmax_scale`. Sequence lengths must be positive even numbers. Runtime shapes, page pool layouts,
parameters, and stream core quotas must hit the released configuration, and other configurations need separate releases.
For the build method, see [Native packaging instructions](../../../packaging/README_en.md).

External migration setups execute completely as normal Python scripts and should only prepare inputs, program/args, and workspaces. The built-in setup can directly specify `test/attention/mega_reindex/test_mega_reindex.py`, prepared by the shared `_make_case()` function.
