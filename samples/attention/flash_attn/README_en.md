# Flash Attention

This is the Flash Attention operator implemented based on CANNBot-DSL. It supports full attention, right-context causal,
sliding window, variable-length sequences, and paged KV cache, and targets Ascend NPUs.

## Operator Description

Computation formula:

$$
O = softmax(Q @ K^T * scale) @ V
$$

| Feature and Constraint | Description |
| :--- | :--- |
| mask_mode | 0=full attention, 3=right-context causal, 4=sliding window |
| Data Type | float16 and bfloat16 (Q/K/V/O are the same); LSE is float32 |
| Layout | BNSD [B,N,S,D], BSND [B,S,N,D], and TND [T,N,D] (variable length) |
| GQA | Supported; N1 must be an integer multiple of N2 |
| D | 64, 128, and 256 (the D of Q/K/V is the same) |
| Paged KV | PA_BNBD, PA_BBND, and PA_NZ |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

This directory provides the following files:

- `flash_attn.py`: Attention computation entry.
- `flash_attn_metadata.py`: Generates core-splitting scheduling metadata.
- `flash_attn_validation.py`: Validates input parameters.

At call time, generate metadata first, and then pass it to
`flash_attn` together with the same layout, head count, and sequence parameters. Split-KV is supported, and chunking is automatically selected inside the operator. D=256 uses N=128 by default; M=64 or M=128 is selected based on G×max query length, and the D dimension is internally split into two D=128 sub-blocks.

## Quick Start

Install CANNBot-DSL 0.8.0 and the `torch` and `torch_npu` versions compatible with the environment.
After loading the CANN environment, run the following sample in the repository root directory.

```bash
source /path/to/CANN/set_env.sh  # Replace with the actual CANN installation path
export PYTHONPATH="$PWD/samples/attention/flash_attn:$PYTHONPATH"
```

```python
import math
import torch
import torch_npu
from cannbotdsl import dtypes
from flash_attn import flash_attn
from flash_attn_metadata import flash_attn_metadata

B, N1, N2, S1, S2, D = 1, 32, 4, 2048, 2048, 128
dtype = torch.bfloat16

q = torch.randn(B, S1, N1, D, dtype=dtype).npu()   # (B, S1, N1, D) BSND
k = torch.randn(B, S2, N2, D, dtype=dtype).npu()   # (B, S2, N2, D) BSND
v = torch.randn(B, S2, N2, D, dtype=dtype).npu()   # (B, S2, N2, D) BSND

scale = 1.0 / math.sqrt(D)
attn_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()
attrs = dict(max_seqlen_q=S1, max_seqlen_kv=S2, mask_mode=3,
             layout_q="BSND", layout_kv="BSND", layout_out="BSND")
with torch.npu.device(q.device):
    metadata = flash_attn_metadata(N1, N2, D, batch_size=B, **attrs)
o, lse = flash_attn(q, k, v, metadata=metadata, softmax_scale=scale,
                   attn_mask=attn_mask, return_softmax_lse=True,
                   dtype=dtypes.bfloat16, **attrs)
```

## API Description

### `flash_attn_metadata()`

This API generates the scheduling information required for attention computation and returns a one-dimensional int32 NPU tensor.
The first three parameters are the Q head count, KV head count, and head dimension, and other parameters are passed by keyword. D=256 already supports D128 chunking of QK/PV, the actual tail block N, and the D256-specific buffer layout.

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| `num_heads_q / num_heads_kv` | — | Q/KV head counts; the Q head count must be an integer multiple of the KV head count |
| `head_dim` | — | head dimension; 64, 128, and 256 are allowed |
| `batch_size` | -1 | Must be provided when there is no Q sequence input |
| `cu_seqlens_q / cu_seqlens_kv` | None | Physical cumulative lengths of TND variable-length sequences, with a leading 0, of length `B+1` |
| `seqused_q / seqused_kv` | None | Valid lengths per batch, of length `B`; `seqused_kv` must be provided in PA scenarios |
| `max_seqlen_q / max_seqlen_kv` | -1 | Maximum sequence lengths, which must be consistent with the values used by `flash_attn` |
| `mask_mode` | 0 | 0=full attention, 3=right-context causal, 4=sliding window |
| `win_left / win_right` | -1 | Sliding window ranges; -1 indicates no limit in the corresponding direction |
| `layout_q / layout_kv / layout_out` | BSND | Layouts, which must be consistent with the subsequent `flash_attn` call |

TND Q must provide `cu_seqlens_q`; PA KV must provide `seqused_kv`,
and `cu_seqlens_kv` must be `None`.

### `flash_attn()`

This API performs attention computation and returns `(o, lse)`; when `return_softmax_lse=False`
`lse` is `None`.

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| `query` | — | Query tensor; dense is `(B,N1,S1,D)` / `(B,S1,N1,D)`, and TND is `(Tq,N1,D)` |
| `key` | — | Key tensor, whose shape is determined by `layout_kv` |
| `value` | — | Value tensor, whose shape is the same as key |
| `metadata` | None | int32 NPU metadata matching the current layout and sequence parameters |
| `block_table` | None | PA-specific, contiguous NPU int32 `(B, max_blocks_per_seq)` |
| `softmax_scale` | 1.0 | Softmax scaling factor, usually `1/sqrt(D)`; pass it by keyword |
| `mask_mode` | 0 | 0=full attention, 3=right-context causal, 4=sliding window |
| `attn_mask` | None | Contiguous NPU int8 upper-triangular mask template (2048x2048, where 1 indicates masking); pass it when mask_mode=3/4 |
| `layout_q` | BSND | Query layout: "BNSD", "BSND", or "TND" |
| `layout_kv` | BSND | Key/Value layout: "BNSD", "BSND", "TND", "PA_BNBD", "PA_BBND", or "PA_NZ" |
| `layout_out` | BSND | Output layout: "BNSD", "BSND", or "TND" |
| `cu_seqlens_q` | None | Physical prefix sum of TND Q, contiguous NPU int32, with a leading 0 |
| `cu_seqlens_kv` | None | TND only: physical prefix sum of KV, contiguous NPU int32, must be passed independently |
| `seqused_q` | None | Actual Q length per batch, contiguous NPU int32; in TND, it **can be smaller than** the cu difference, and dense padding is also supported |
| `seqused_kv` | None | Actual KV length per batch, contiguous NPU int32; the physical length is used by default |
| `dtype` | `dtypes.float16` | Computation precision: `dtypes.float16` or `dtypes.bfloat16` |
| `max_seqlen_q / max_seqlen_kv` | -1 | The example explicitly provides the maximum physical lengths, which must be consistent with the metadata parameters |
| `win_left / win_right` | -1 | Left and right windows of mask_mode=4; -1 indicates no limit in the corresponding direction, and modes 0/3 keep -1 |
| `return_softmax_lse` | False | Whether to output LSE |
| `o_workspace / lse_workspace` | None | Optional split-KV workspaces, automatically allocated by default |
| Return Value `(o, lse)` | — | O is arranged by layout_out, and the dtype matches the input; when LSE is disabled, the second item is None |
| `lse` | — | Contiguous FP32; dense is (B,N1,S1), and TND is (N1,T); invalid rows and padding are +inf |

## Precision Testing

Functional tests compare results with the CPU FP32 reference, covering different data types, layouts, masks,
variable-length sequences, and paged KV, and check the results with LSE enabled and disabled separately.
Run the following commands in the repository root directory:

```bash
source /path/to/CANN/set_env.sh
python -m pytest test/attention/flash_attn/test_flash_attn.py -v
python -m pytest test/attention/flash_attn/test_flash_attn_metadata.py -v
```

## Performance Comparison

![Flash Attn(DSL) vs Flash Attn(CANN built-in ASC) performance comparison](../../../figures/flash_attn.png)

The figure shows the kernel performance of 10 test cases, sorted by CANN mainline duration from small to large.
The speedup is CANN built-in ASC / DSL, and a value greater than 1 indicates that DSL is faster;
the duration unit is μs, excluding metadata and end-to-end overhead.
