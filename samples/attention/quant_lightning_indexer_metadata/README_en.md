# quant_lightning_indexer_metadata

## Applicable Products

- Ascend 950PR&950DT series products: Supported

## Description

`quant_lightning_indexer_metadata` is a standalone AICPU scheduling operator that accompanies [QLI](../quant_lightning_indexer/README_en.md). Based on valid sequence lengths, mask, compression ratio, and TopK, it generates LI computation ranges and LD cross-core merge information, does not read Q/K features, and does not compute scores or TopK.

Queries are grouped into at most 6 rows, and Keys are divided into 256-token tiles. In causal scenarios, the bottom-right aligned visible range is derived from valid lengths, `cmp_ratio`, and `cmp_residual_k`, and then the computation amount of each Query group is estimated. LI records the continuous start and end ranges of each core in the `(batch, query_group, s2_tile)` coordinate space; when the same Query group is split across multiple cores, LD records the slice count, temporary result locations, and output row ranges for the main operator to merge local TopK.

Zero workload retains the necessary output initialization scheduling. The implementation is located in [quant_lightning_indexer_metadata.py](quant_lightning_indexer_metadata.py).

## Prototype

```python
def quant_lightning_indexer_metadata(
    cu_seqlens_q=None, cu_seqlens_k=None,
    seqused_q=None, seqused_k=None, cmp_residual_k=None,
    *, batch_size=None, max_seqlen_q=-1, max_seqlen_k=-1,
    num_heads_q, num_heads_k, head_dim, topk,
    mask_mode=0, cmp_ratio=1, layout_q="TND", layout_k="TND",
    candidate_topk_blocks=-1, candidate_block_size=-1,
) -> torch.Tensor:
    ...
```

The module path is `quant_lightning_indexer_metadata.quant_lightning_indexer_metadata`.

## Parameters

`B` is the number of batches, and `T1` is the total number of stored Query tokens. The following table describes the API used together with QLI.

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `cu_seqlens_q / cu_seqlens_k` | Tensor | Optional | Token prefix sums with leading zeros. TND Q/K each require the corresponding prefix sum. | int32 | `[B + 1]` |
| `seqused_q / seqused_k` | Tensor | Optional | Actual valid length of each batch; used with priority when provided. | int32 | `[B]` |
| `cmp_residual_k` | Tensor | Optional | Length residual in compressed causal scenarios. | int32 | `[B]` |
| `batch_size` | int | Optional | Default `None`; PA can pass it explicitly, and it must be consistent with the length inputs; TND keeps `None`. | - | - |
| `max_seqlen_q / max_seqlen_k` | int | Optional | Maximum single-batch length, default `-1`; sufficient sequence inputs are required to derive default lengths. | - | - |
| `num_heads_q / num_heads_k / head_dim` | int | Required | The number of Q heads is 1 to 32, the number of K heads is 1, and the logical D is 128. | - | - |
| `topk` | int | Required | Consistent with the main operator, in the range `[1,8192]`. | - | - |
| `mask_mode / cmp_ratio` | int | Optional | Default `0 / 1`; mask `0/3` and compression ratio `[1,128]` are supported. | - | - |
| `layout_q / layout_k` | str | Optional | Default `TND / TND`; `TND / PA_BBND`, `BSND / BSND`, and `BSND / PA_BBND` are also supported. | - | - |
| `candidate_topk_blocks / candidate_block_size` | int | Optional | Default `-1 / -1`, without candidate output; when candidates are enabled, use the same positive capacity as the main operator and the block size `8`. | - | - |

## Return Value

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `metadata` | Tensor | Required | LI/LD scheduling information, contiguous on the current NPU. | int32 | `[1024]` |

Each record has 8 fields. LI scheduling is in the first 36 records, LD/FD merge records start from record 36, and the last three fields record the scheduling mode. Pass the output to the main operator as is.

## Constraints

- Length Tensors are contiguous 1D int32 data on the same NPU; valid lengths are non-negative and do not exceed the input capacity, and prefix sums start from zero.
- TND Q must provide `cu_seqlens_q`, TND K must provide `cu_seqlens_k`, and PA K must provide `seqused_k`.
- BSND omits prefix sums; fill `max_seqlen_q` with the physical S1 of Q, and when K is BSND, fill `max_seqlen_k` with the physical S2 of K.
- Provide `cmp_residual_k` only when `mask_mode=3` and `cmp_ratio!=1`, and pass `None` in other cases.
- `cu_seqlens_q` represents storage segments, and `seqused_q` can be smaller than the segment length; rows beyond the valid Query length are output as invalid items by the main operator.
- The accompanying main operator uses 32 Cube workers. Layouts, lengths, TopK, mask, compression parameters, and candidate configurations must be consistent; the invocation contract here does not mean that the Host checks all illegal device data.
- The adjacent `_aicpu/metadata_kernel.so` is loaded first; when it is not pre-packaged, the first call compiles it, and subsequent calls reuse the in-process cache. The launch happens on the current NPU stream, and the internal scratch records the stream lifecycle.

### metadata Reuse

Generate the metadata first and then call QLI in the same stream order. Reuse is allowed when the scheduling inputs and device configuration are unchanged; changes only in Q/K/weight values do not affect task partitioning. Regenerate after lengths or static attributes change, and do not substitute it with QSLI metadata.

## Examples

After configuring the CANN environment and the repository `samples` import path, run:

```python
import torch
import torch_npu

from quant_lightning_indexer_metadata.quant_lightning_indexer_metadata import (
    quant_lightning_indexer_metadata,
)

device = "npu:0"
torch.npu.set_device(device)
cu_q = torch.tensor([0, 6], dtype=torch.int32, device=device)
used_q = torch.tensor([6], dtype=torch.int32, device=device)
used_k = torch.tensor([1024], dtype=torch.int32, device=device)
metadata = quant_lightning_indexer_metadata(
    cu_seqlens_q=cu_q, seqused_q=used_q, seqused_k=used_k,
    max_seqlen_q=6, max_seqlen_k=1024,
    num_heads_q=32, num_heads_k=1, head_dim=128, topk=512,
    mask_mode=0, cmp_ratio=1, layout_q="TND", layout_k="PA_BBND",
)
torch.npu.synchronize()
assert metadata.shape == (1024,) and metadata.dtype == torch.int32
```

The main operator receives `quant_lightning_indexer(..., metadata=metadata)`. For the complete call, see [QLI Quick Start](../quant_lightning_indexer/README_en.md#quick-start).

## Precision Test

Run the standalone metadata test in the repository root, without loading the QLI main computation operator:

```bash
python -m pytest -q test/attention/quant_lightning_indexer_metadata/test_quant_lightning_indexer_metadata.py
```

There are 7 tests in total: 1 CPU reference validation, 4 NPU scheduling boundaries, and 2 NPU typical scheduling cases. Coverage includes PA/TND, variable-length tails, causal, cross-core LD, and zero workload; tasks are enumerated independently, checking that each S2 tile appears exactly once, LD slice counts and Query row coverage, non-overlapping workspaces, and zeroed reserved areas. The typical configuration is B=12, S1=6, Nq/Nk=32/1, D=128, S2=64K/128K, TopK=512, mask_mode=3, and cmp_ratio=2. Typical cases are marked `slow` and run by default; the final TopK values are verified by the main operator test.
