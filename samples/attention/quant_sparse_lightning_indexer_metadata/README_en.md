# quant_sparse_lightning_indexer_metadata

## Applicable Products

- Ascend 950PR&950DT series products: Supported

## Description

`quant_sparse_lightning_indexer_metadata` is a standalone AICPU scheduling operator that accompanies [QSLI](../quant_sparse_lightning_indexer/README_en.md). Based on the candidate length of each Query, sequence lengths, and static configuration, it generates LI computation ranges and LD cross-core TopK merge relationships, does not read candidate block indexes or Q/K features, and does not compute scores or TopK.

Each Query is scheduled independently. After determining whether a Query has visible Keys based on the mask and compression parameters, valid candidates are divided into tiles of 64 blocks each, that is, at most `64 × 8 = 512` candidate tokens per tile. LI records the start and end ranges of each core in the `(batch, query_row, candidate_tile)` coordinate space; when the candidate tiles of the same Query are split across multiple cores, LD records the slice count, temporary result locations, and output rows for the main operator to merge local TopK. The workload comes from the valid candidate prefix, not a full S2 scan.

When the candidate length is zero or a Query has no visible Keys, the necessary output initialization scheduling is retained. The implementation is located in [quant_sparse_lightning_indexer_metadata.py](quant_sparse_lightning_indexer_metadata.py).

## Prototype

```python
def quant_sparse_lightning_indexer_metadata(
    candidate_block_length,
    cu_seqlens_q=None, cu_seqlens_k=None,
    seqused_q=None, seqused_k=None, cmp_residual_k=None,
    *, batch_size=None, max_seqlen_q=-1, max_seqlen_k=-1,
    num_heads_q, num_heads_k, head_dim, topk, quant_mode, candidate_block_size,
    mask_mode=0, cmp_ratio=1, layout_q="TND", layout_k="TND",
) -> torch.Tensor:
    ...
```

The module path is `quant_sparse_lightning_indexer_metadata.quant_sparse_lightning_indexer_metadata`.

## Parameters

`B` is the number of batches, and `T1` is the total number of stored Query tokens. The following table describes the API used together with QSLI.

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `candidate_block_length` | Tensor | Required | Number of valid candidate blocks per Query; PA also accepts `[T1]`. | int32 | `[T1, 1]` |
| `cu_seqlens_q / cu_seqlens_k` | Tensor | Optional | Token prefix sums with leading zeros; TND Q/K each require the corresponding prefix sum. | int32 | `[B + 1]` |
| `seqused_q / seqused_k` | Tensor | Optional | Actual valid length of each batch. | int32 | `[B]` |
| `cmp_residual_k` | Tensor | Optional | Length residual in compressed causal scenarios. | int32 | `[B]` |
| `batch_size` | int | Optional | Default `None`; PA can pass it explicitly, and it must be consistent with the length inputs; TND keeps `None`. | - | - |
| `max_seqlen_q / max_seqlen_k` | int | Optional | Maximum single-batch length, default `-1`; the K length is the upper bound of the logical context, not the number of candidate tokens. | - | - |
| `num_heads_q / num_heads_k / head_dim` | int | Required | The number of Q heads is 1 to 32, the number of K heads is 1, and the logical D is 128. | - | - |
| `topk / quant_mode / candidate_block_size` | int | Required | Consistent with the main operator: TopK is `[1,8192]`, the quantization mode is `1`, and the block size is `8`. | - | - |
| `mask_mode / cmp_ratio` | int | Optional | Default `0 / 1`; mask `0/3` and compression ratio `[1,128]` are supported. | - | - |
| `layout_q / layout_k` | str | Optional | Default `TND / TND`; `TND / PA_BBND`, `BSND / BSND`, and `BSND / PA_BBND` are also supported. | - | - |

## Return Value

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `metadata` | Tensor | Required | LI/LD scheduling information, contiguous on the current NPU. | int32 | `[1024]` |

Each record has 8 fields: records 0–31 are LI, records 32–35 are reserved, LD/FD merge records start from record 36, and unused areas are zeroed. Record numbers start from 0; this layout is the QSLI private ABI, must not be modified manually, and cannot be replaced with QLI metadata.

## Constraints

- The candidate length range is `[0,2048]`, representing the valid prefix of the candidate array, not the number of tokens or PA pages.
- All Tensors are contiguous int32 data on the same NPU; sequence lengths are non-negative, prefix sums start from zero, and valid lengths do not exceed the input capacity.
- PA K requires `seqused_k`. TND Q must provide `cu_seqlens_q`, and TND K must provide `cu_seqlens_k`.
- For BSND, `candidate_block_length` has the shape `[B,S1,1]` and Q/K prefix sums are omitted. When K is BSND, fill `max_seqlen_k` with the physical S2 of K.
- Provide `cmp_residual_k` only when `mask_mode=3` and `cmp_ratio!=1`, and pass `None` in other cases.
- The accompanying main operator uses 32 Cube workers. Candidate lengths, sequence lengths, layouts, TopK, mask, and compression parameters must be consistent.
- The metadata does not read candidate block indexes and cannot replace the caller's guarantee of candidate index validity, uniqueness, and page tables; per-token causal filtering is executed by the main operator.
- The adjacent `_aicpu/qsli_metadata_kernel.so` is loaded first; when it is not pre-packaged, the first call compiles it, and subsequent calls reuse the in-process cache. The launch happens on the current NPU stream, and the internal scratch records the stream lifecycle.

### metadata Reuse

Generate the metadata first and then call QSLI in the same stream order. Reuse is allowed when candidate lengths, Q/K valid lengths, layouts, TopK, mask, compression parameters, and device configuration are unchanged; changes only in candidate block numbers or Q/K/weight values do not affect task partitioning. Each call must still guarantee valid inputs; regenerate after scheduling inputs change.

## Examples

After configuring the CANN environment and the repository `samples` import path, run:

```python
import torch
import torch_npu

from quant_sparse_lightning_indexer_metadata.quant_sparse_lightning_indexer_metadata import (
    quant_sparse_lightning_indexer_metadata,
)

device = "npu:0"
torch.npu.set_device(device)
candidate_length = torch.full((6, 1), 128, dtype=torch.int32, device=device)
cu_q = torch.tensor([0, 6], dtype=torch.int32, device=device)
used_q = torch.tensor([6], dtype=torch.int32, device=device)
used_k = torch.tensor([1024], dtype=torch.int32, device=device)
metadata = quant_sparse_lightning_indexer_metadata(
    candidate_length, cu_seqlens_q=cu_q, seqused_q=used_q, seqused_k=used_k,
    max_seqlen_q=6, max_seqlen_k=1024,
    num_heads_q=32, num_heads_k=1, head_dim=128,
    topk=512, quant_mode=1, candidate_block_size=8,
    mask_mode=0, cmp_ratio=1, layout_q="TND", layout_k="PA_BBND",
)
torch.npu.synchronize()
assert metadata.shape == (1024,) and metadata.dtype == torch.int32
```

The main operator receives `quant_sparse_lightning_indexer(..., metadata=metadata)`. For the complete call, see [QSLI Quick Start](../quant_sparse_lightning_indexer/README_en.md#quick-start).

## Precision Test

Run the standalone metadata test in the repository root, without loading the QSLI main computation operator:

```bash
python -m pytest -q test/attention/quant_sparse_lightning_indexer_metadata/test_quant_sparse_lightning_indexer_metadata.py
```

There are 6 tests in total: 1 CPU reference validation, 4 NPU scheduling boundaries, and 1 NPU typical scheduling case. Coverage includes PA/TND, variable lengths, causal, cross-core LD, and zero workload; independent checks verify that logical candidate tiles have no omissions or duplicates, LD slice counts and Query row coverage, non-overlapping workspaces, and zeroed reserved areas. The typical configuration is B=12, S1=6, Nq/Nk=32/1, D=128, S2=128K, TopK=512, candidate block count/size=2048/8, mask_mode=3, and cmp_ratio=2. Typical cases are marked `slow` and run by default; the final TopK values are verified by the main operator test.
