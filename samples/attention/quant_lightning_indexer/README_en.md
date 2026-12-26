# Quant Lightning Indexer

An MXFP4 Lightning Indexer (QLI) implemented based on CANNBotDSL, targeting the Ascend NPU. It computes weighted correlations between Queries and visible Keys
and selects TopK tokens. It can also output candidate blocks for
[QSLI](../quant_sparse_lightning_indexer/README_en.md).

## Operator Introduction

Supports Ascend 950PR&950DT series products.

QLI is used for pre-processing of sparse attention in inference scenarios. It computes correlations between the current Queries and context Keys
and selects the indexes of key tokens for subsequent sparse attention. The input Q/K have completed MXFP4 quantization.
This operator consumes the quantized data and their dequantization scales. It does not generate quantized data, nor does it compute the Softmax or the Attention Value weighted sum.

The computation formula:

For a Query token $t$ within one batch, let the Query head count be $1\le g\le32$, the Key head count be 1, and the logical dimension $D=128$.
Let $Q^{(4)}_{t,h,d}$ and $K^{(4)}_{j,d}$ be the decoded FP4 E2M1 values,
and $S^Q_{t,h,a}$ and $S^K_{j,a}$ be the E8M0 scales of the a-th group of 32 elements. Then:

$$
R_{t,h,j}=\sum_{a=0}^{3}S^Q_{t,h,a}S^K_{j,a}
\sum_{d=32a}^{32a+31}Q^{(4)}_{t,h,d}K^{(4)}_{j,d},
\qquad
s_{t,j}=\sum_{h=0}^{g-1}w_{t,h}\operatorname{ReLU}(R_{t,h,j}),
$$

$$
I_t=\operatorname{TopKIndices}_{j\in\mathcal V_t}(s_{t,j}),
\qquad V_t=s_{t,I_t}.
$$

$\mathcal V_t$ is the set of logical Key tokens visible to the current Query, and $V_t$ is returned only when `return_value=True`.
MXFP4 scales are grouped along the D axis, so the scales of one token cannot be reduced to a single scalar outer product.
Every two FP4 elements are packed into one UINT8, with the low nibble corresponding to the previous logical element. 128 logical elements occupy 64 bytes,
and the four scales of each token/head are stored as `[D/64, 2] = [2,2]`.

The main computation process is:

1. Locates the current Queries and context Keys by sequence prefix sums and the PA page table. TND locates by contiguous logical sequences.
2. Computes the QK correlation with grouped scales participating in dequantization, obtaining the score of each Query head for each Key token.
3. Applies ReLU to the correlations, multiplies the per-head weights, and reduces along the head axis into one score per Key token.
4. Limits visible tokens by valid lengths and the causal configuration, selects TopK from the visible set, and returns logical indexes and optional scores.

In the implementation, the QK handoff is BF16, FP32 weights are converted to BF16, and per-head fused multiply-add results are rounded to BF16.
Weights can be negative, so reduced valid scores can also be negative. Invalid items must not participate in selection with 0 substituting negative infinity.

Visible range and output:

Let the valid Q/K lengths of the current batch be $L_Q,L_K$, the Query row number $t$ start from 0,
$r=$ `cmp_ratio`, and $e=$ `cmp_residual_k` (taken as 0 when $r=1$).
When `mask_mode=0`, the visible length is $L_K$. `mask_mode=3` is bottom-right aligned causal, whose visible length is:

$$
L_t=\min\left(L_K,\max\left(0,
\left\lfloor\frac{rL_K+e-L_Q+t+1}{r}\right\rfloor\right)\right),
\qquad \mathcal V_t=\{j\mid 0\le j<L_t\}.
$$

When $t\ge L_Q$, the entire row is invalid. `cmp_ratio` describes the sequence correspondence of the compressed Keys, and this operator does not compress Keys.
When valid tokens are fewer than TopK, the remaining output is filled with `indices=-1, values=-inf`.
`output_idx_offset` is added only to valid indexes, and indexes are relative to the logical K sequence of the current batch.

Candidate blocks and core partitioning:

The optional candidate output groups visible tokens into 8-token logical blocks and selects candidate blocks by the maximum score within a block,
for subsequent QSLI. Blocks with fewer than 8 tokens at the tail of the valid length are retained with priority.
`candidate_length` denotes the valid prefix length of the candidate array. Candidate block numbers and the main output token indexes are different units.
When the candidate branch is disabled, the two candidate outputs are empty tensors.

[QLI Metadata](../quant_lightning_indexer_metadata/README_en.md) generates core partition boundaries on the AICPU.
The main kernel completes QK, weight reduction, and sharded TopK. When the same Query is processed by multiple cores, the sharded results are merged inside the fused kernel.
This DSL API uses `quant_mode=1` to denote MXFP4.

| Features and Constraints | Description |
| :--- | :--- |
| Quantization | `quant_mode=1`; MXFP4 E2M1, 2 logical elements packed into 1 byte; scales accept UINT8 or native E8M0 |
| Head counts and dimensions | `Nq` is 1 to 32, `Nk=1`, logical `D=128`, and the last axis is 64 after packing |
| Layout | Q/K support `TND/TND`, `TND/PA_BBND`, `BSND/BSND`, and `BSND/PA_BBND` |
| PA page size | Multiple of 16, in the range `(0,1024]`; typical validation uses 64/128 |
| TopK | `1 <= topk <= 8192` |
| Mask | `mask_mode=0` means no mask; `3` is bottom-right aligned causal; the `cmp_ratio` range is `[1,128]` |
| Candidate output | When disabled, both parameters are `-1`. When enabled, `candidate_topk_blocks>0` and `candidate_block_size=8` |
| Metadata | The same-device, contiguous `int32[1024]` must be passed explicitly |

For the implementation, see [quant_lightning_indexer.py](quant_lightning_indexer.py).

## Quick Start

Uses CANN 9.2.0, CANNBotDSL 0.7.0, PyTorch, and torch_npu.
PyTorch must provide the `float8_e8m0fnu` type, and the device must support MXFP4.
Set the environment and import paths in the repository root directory:

```bash
source ${install_path}/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/samples/attention/quant_lightning_indexer:$PWD/samples/attention/quant_lightning_indexer_metadata:$PYTHONPATH"
```

The following constructs a set of PA inputs in valid packed format, only demonstrating the API. It does not replace the quantization process of real data or accuracy testing:

```python
import torch
import torch_npu
from quant_lightning_indexer import quant_lightning_indexer
from quant_lightning_indexer_metadata import quant_lightning_indexer_metadata

device = "npu:0"
torch.npu.set_device(device)
query_rows, key_tokens, page_size, topk = 6, 1024, 128, 512
pages = key_tokens // page_size
q = torch.randint(0, 256, (query_rows, 32, 64), dtype=torch.uint8).to(device)
k = torch.randint(0, 256, (pages, page_size, 1, 64), dtype=torch.uint8).to(device)
w = torch.ones((query_rows, 32), dtype=torch.float32, device=device)
descale_q = torch.full((query_rows, 32, 2, 2), 127, dtype=torch.uint8, device=device)
descale_k = torch.full((pages, page_size, 1, 2, 2), 127, dtype=torch.uint8, device=device)
cu_q = torch.tensor([0, query_rows], dtype=torch.int32, device=device)
used_q = torch.tensor([query_rows], dtype=torch.int32, device=device)
used_k = torch.tensor([key_tokens], dtype=torch.int32, device=device)
block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)

metadata = quant_lightning_indexer_metadata(
    cu_seqlens_q=cu_q, seqused_q=used_q, seqused_k=used_k,
    max_seqlen_q=query_rows, max_seqlen_k=key_tokens,
    num_heads_q=32, num_heads_k=1, head_dim=128, topk=topk,
    layout_q="TND", layout_k="PA_BBND",
)
indices, values, candidates, candidate_length = quant_lightning_indexer(
    q, k, w, descale_q, descale_k,
    cu_seqlens_q=cu_q, seqused_q=used_q, seqused_k=used_k,
    block_table=block_table, metadata=metadata,
    topk=topk, quant_mode=1, max_seqlen_q=query_rows,
    layout_q="TND", layout_k="PA_BBND", return_value=True,
)
torch.npu.synchronize()
assert indices.shape == values.shape == (query_rows, 1, topk)
assert candidates.numel() == candidate_length.numel() == 0
```

Key parameters of `quant_lightning_indexer()`:

`T1` and `T2` denote the number of Q and K tokens after concatenation respectively, `B` is the batch count, and `P` is the number of physical pages.

| Parameter | Type / Shape | Description |
| :--- | :--- | :--- |
| `q` | UINT8 `[T1,Nq,64]` | Contiguous packed MXFP4 Query |
| `k` | UINT8; PA `[P,page_size,1,64]`, TND `[T2,1,64]` | Packed MXFP4 Key |
| `w` | FP32 `[T1,Nq]` | Per-Query/head weights |
| `descale_q` | E8M0 or UINT8 `[T1,Nq,2,2]` | One E8M0 scale per 32 logical elements |
| `descale_k` | E8M0 or UINT8; PA `[P,page_size,1,2,2]`, TND `[T2,1,2,2]` | E8M0 scales corresponding to K |
| `cu_seqlens_q / cu_seqlens_k` | INT32 `[B+1]` | Token prefix sums with leading zeros. TND Q/K each require the corresponding prefix sum |
| `seqused_q / seqused_k` | INT32 `[B]` | Number of actually available tokens per batch, not a prefix sum |
| `cmp_residual_k` | INT32 `[B]` or `None` | Provides compression residuals only when `mask_mode=3` and `cmp_ratio!=1` |
| `block_table` | INT32 `[B,max_pages]` or `None` | Mapping from PA logical pages to physical pages. Required for multi-batch PA, and must be `None` for TND |
| `output_idx_offset` | INT32 `[T1,1]` or `None` | Adds an offset to the valid output indexes of each row |
| `metadata` | INT32 `[1024]` | Generated by the companion AICPU operator. The length and static parameters must match this call |
| `max_seqlen_q` | int, defaults to `-1` | Maximum single-batch Q length. Provide it explicitly when known |
| `return_value` | bool, defaults to `False` | Whether to return the corresponding BF16 scores. When False, an empty values tensor is returned |
| Returns `indices / values` | INT32 / BF16 `[T1,1,topk]` | Indexes correspond to scores; invalid items are `indices=-1, values=-inf` |
| Returns `candidates / candidate_length` | INT32 `[T1,1,C]` / `[T1,1]` | `C=candidate_topk_blocks`; both are empty tensors when disabled |

Indexes are relative to the logical K sequence of each batch, not physical PA addresses. TopK does not guarantee sorting by score or the order of tied elements.
The candidate output covers the QSLI-companion `candidate_topk_blocks=2048` and `candidate_block_size=8`,
and a PA64 causal case with capacity 16 additionally regresses the tail processing of LD merging with fewer than 64 items.
All tensors should be on the same NPU, and regular inputs use contiguous storage. TND K and descale_k must be contiguous. The internal axes of PA K and descale_k must be contiguous, and axis 0 allows non-overlapping row spacing. PA K must provide `block_table` and `seqused_k`.
TND/TND multi-batch requires both Q/K prefix sums. The Q shape of BSND is `[B,S1,Nq,64]`, and BSND K is `[B,S2,1,64]`. Q-related inputs and return values replace the `[T1]` first axis of TND with `[B,S1]`, and the scales of BSND K replace `[T2]` with `[B,S2]`. BSND calls omit Q/K prefix sums.
Metadata and the main operator must use the same layout, length, TopK, mask, compression, and candidate configurations, and metadata should be regenerated after switching code versions.

## Accuracy Testing

The test code is located at [test_quant_lightning_indexer.py](../../../test/attention/quant_lightning_indexer/test_quant_lightning_indexer.py).
Run in the repository root directory. Inputs and the PyTorch CPU reference are both generated by the tests:

```bash
python -m pytest -q test/attention/quant_lightning_indexer/test_quant_lightning_indexer.py
# Run only typical long-sequence cases
python -m pytest -q test/attention/quant_lightning_indexer/test_quant_lightning_indexer.py -k typical_case
```

NPU cases cover PA128, PA64, TND, variable lengths, causal compression, candidate switches, index offsets, and the return score switch,
and strictly check that invalid scores of rows with fewer than TopK and empty rows are `-inf`.
Scores are computed independently by MXFP4 decoding, BF16 QK/weight rounding, per-head BF16 fused multiply-add, and BF16 output.
Valid indexes, valid counts, uniqueness, and TopK boundaries are checked (scores `rtol=1/128, atol=2.5e-5`), and tied index order is not required.
`test_typical_case` in the test file contains the following parameters:

| B | S1 | Nq / Nk | D | S2 | K Layout / Page Size | TopK | mask_mode / cmp_ratio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 12 | 6 | 32 / 1 | 128 | 65536 | PA_BBND / 128 | 512 | 3 / 2 |
| 12 | 6 | 32 / 1 | 128 | 131072 | PA_BBND / 128 | 512 | 3 / 2 |

Each batch uses independent physical pages, page tables are randomly permuted, and weights contain positive and negative values. Candidate output is disabled.
All Query rows are compared, and `return_value=True/False` are called separately.
The typical cases are marked `slow` and participate in tests by default. Add `-m 'not slow'` when running only fast regression.
There are 15 tests in total: 3 CPU reference checks, 10 boundary regressions, and 2 typical accuracy tests.

## Performance Data

The following are the existing msprof main kernel average times (µs):

| Case | B | S1 | Nq | Nk | D | S2 | PA Page Size | TopK | mask_mode | cmp_ratio | Average Time (μs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QLI_64K | 12 | 6 | 32 | 1 | 128 | 65536 | 128 | 512 | 3 | 2 | 65.4048 |
| QLI_128K | 12 | 6 | 32 | 1 | 128 | 131072 | 128 | 512 | 3 | 2 | 127.586 |

Candidate output is disabled, and `return_value=False`. Timing counts the main kernel, excluding metadata generation and Python call time.
