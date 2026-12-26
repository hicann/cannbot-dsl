# Sparse Flash MLA Metadata

The AICPU on the NPU performs Sparse Flash MLA core splitting and generates the
`int32[1024]` metadata used by the general branch of the main operator. The public parameters are aligned with
`SparseFlashMlaMetadata` of ops-transformer, and the current target supports only Ascend 950PR&950DT series products.

## Operator Introduction

Based on the layout, valid lengths, head configuration, mask, window, and compression parameters of Query/KV, the metadata operator assigns continuous `(batch × KV head, query group)` ranges to the effective AIC cores of the current device. The general branch of the main operator
reads the start and end coordinates of each core slot and processes only the Query ranges assigned to itself.
The high-performance branch does not consume metadata; the public SMLA API does not implicitly call this operator.

The current implementation is consistent with the accompanying SMLA Kernel:

- Supports the FA core splitting required by SWA, HCA, CSA, ORI_SPARSE, and ORI_CMP_SPARSE;
- The FlashDecode path is disabled;
- The batch consistency path is disabled, and `is_batch_consistency=True` raises an error;
- Launches asynchronously on the current NPU stream and does not copy inputs back to the CPU.

## API

```python
def sparse_flash_mla_metadata(
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    *,
    num_heads_q,
    num_heads_kv=1,
    head_dim=512,
    batch_size=0,
    max_seqlen_q=0,
    max_seqlen_ori_kv=0,
    max_seqlen_cmp_kv=0,
    ori_topk=0,
    cmp_topk=0,
    cmp_ratio=1,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="BSND",
    layout_kv="PA_BBND",
    has_ori_kv=True,
    has_cmp_kv=True,
    soc_version="Ascend950",
    aic_core_num=None,
    aiv_core_num=None,
    is_batch_consistency=False,
    device=None,
):
    ...
```

### Input Requirements

| Parameter | Description |
| :--- | :--- |
| `cu_seqlens_q` | Physical prefix sum of TND Query, contiguous 1D NPU INT32, including a leading 0 |
| `cu_seqlens_ori_kv` | Physical prefix sum of TND raw KV |
| `cu_seqlens_cmp_kv` | Physical prefix sum of TND compressed KV |
| `seqused_q` | Actual Query length per batch; used to determine the batch count when provided |
| `seqused_ori_kv` | Actual raw KV length per batch; should be provided for PA/PA_BBND |
| `seqused_cmp_kv` | Actual compressed KV length per batch |
| `cmp_residual_kv` | Residual length in compressed causal mode |
| `ori_topk_length` | Valid length of the raw KV sparse TopK |
| `cmp_topk_length` | Valid length of the compressed KV sparse TopK |
| `num_heads_q/kv` | Both positive, and `num_heads_q` must be an integer multiple of `num_heads_kv` |
| `head_dim` | Fixed to 512 by the accompanying SMLA Kernel |
| `batch_size` | Used when there is no `seqused_q/cu_seqlens_q`; must be non-negative |
| `max_seqlen_*` | Maximum valid length of the corresponding input |
| `ori_topk/cmp_topk` | Capacity K of the corresponding raw/compressed sparse indexes; set to 0 for non-sparse branches |
| `cmp_ratio` | Compression ratio; must be positive |
| `ori_mask_mode` | 0=full attention, 3=right-down causal, 4=sliding window |
| `cmp_mask_mode` | 0=full attention, 3=right-down causal |
| `layout_q/layout_kv` | Consistent with the main operator call; enumerations such as BSND, TND, and PA/PA_BBND are supported |
| `has_ori_kv/has_cmp_kv` | Whether the corresponding KV input exists |
| `aic_core_num/aiv_core_num` | Reads the core count of the current device by default; explicit values must not exceed 36/72 |
| `device` | Optional NPU device id; defaults to the current device |

All non-empty Tensor inputs must satisfy the following:

- Reside on the specified current NPU;
- Have the dtype `torch.int32`;
- Be 1D and contiguous.

The batch count is determined by the following priority: `seqused_q.numel()` →
`cu_seqlens_q.numel() - 1` → `batch_size`.

When CMP exists, you must ensure that valid lengths satisfy
`*ORI length = cmp_ratio × CMP length + residual*`; when there is no residual, use residual=0.
This relationship is an input semantic requirement and does not mean that this API has verified it element by element.
The parameter validation scope of this operator does not equal the support scope of the main operator; for restrictions such as the head counts,
data types, and layouts of the accompanying main operator, refer to the SMLA README.

### Output ABI

The output is contiguous INT32 `[1024]` on the current NPU:

```text
*FA region*      36 × 9 = 324 int32
*FD region*      72 × 8 = 576 int32
*Alignment padding*              124 int32
*Total*                 1024 int32
```

Each FA core slot records enable, BN2/M/S2 start points, BN2/M/S2 end points, and FlashDecode workspace
information. Valid core slots form a continuous prefix by core number, and their `(BN2,M)` ranges are left-closed and right-open, adjacent end to end, and fully cover
the task domain; inactive slots are zeroed. Currently, both FlashDecode and batch consistency are disabled, so the FD region,
S2 slice fields, and trailing padding remain zero.

36 AIC / 72 AIV is the fixed capacity upper limit of the metadata binary ABI. The actual number of participating cores is read from the current device,
and the actual core count cannot change the slot stride or the total output length.

## Quick Start

```python
import torch
import torch_npu

from sparse_flash_mla_metadata import sparse_flash_mla_metadata

torch.npu.set_device(0)
cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32).npu()
seqused_ori_kv = torch.tensor([1024], dtype=torch.int32).npu()

metadata = sparse_flash_mla_metadata(
    cu_seqlens_q=cu_seqlens_q,
    seqused_ori_kv=seqused_ori_kv,
    num_heads_q=64,
    num_heads_kv=1,
    head_dim=512,
    batch_size=1,
    max_seqlen_q=1,
    max_seqlen_ori_kv=1024,
    cmp_ratio=1,
    ori_mask_mode=4,
    cmp_mask_mode=0,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    has_ori_kv=True,
    has_cmp_kv=False,
)

# metadata: torch.int32, [1024], on the current NPU
```

After the call completes, pass the result to the general branch of the main operator through `sparse_flash_mla(..., metadata=metadata)`.
The layout, lengths, mask, window, head counts, compression ratio, and KV existence of the two calls must be consistent.

## Testing

This repository uses `test/attention/sparse_flash_mla/test_sparse_flash_mla.py` for integration testing: first call this operator to generate
metadata, then run SMLA and compare with the PyTorch reference:

```bash
pytest test/attention/sparse_flash_mla/test_sparse_flash_mla.py -v
```

The test covers the integrated call of metadata and the main operator.
The current script executes only SWA/HCA/CSA, and ORI_SPARSE/ORI_CMP_SPARSE in the case parameter table are skipped.
