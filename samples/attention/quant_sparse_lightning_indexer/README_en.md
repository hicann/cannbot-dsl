# Quant Sparse Lightning Indexer

An MXFP4 Sparse Lightning Indexer (QSLI) implemented based on CANNBotDSL, targeting the Ascend NPU. It accesses only the candidate Key blocks specified for each
Query, computes weighted correlations, and selects TopK tokens.

## Operator Introduction

Supports Ascend 950PR&950DT series products.

QSLI is used for token index selection of sparse attention. Unlike QLI, which traverses the context,
it reads only the Keys covered by candidate logical blocks. Candidates can be output by QLI or provided by the caller.
The input Q/K have completed MXFP4 quantization. The operator does not perform input quantization, Key compression, Softmax, or the Attention Value weighted sum.

Candidate set and computation formula:

For Query token $t$, denote the valid prefix of the candidate array as $c_{t,0},\ldots,c_{t,C_t-1}$,
where $C_t=$ `candidate_block_length[t]`, and each candidate block contains 8 logical tokens.
The computation set of the current Query is:

$$
\Omega_t=\left(\bigcup_{p=0}^{C_t-1}\{8c_{t,p},\ldots,8c_{t,p}+7\}\right)
\cap\mathcal V_t.
$$

$\mathcal V_t$ constrains both the sequence valid length and the causal visible range, and indexes outside the candidate prefix do not participate in computation.
Let $Q^{(4)},K^{(4)}$ be the decoded FP4 E2M1 values, and $S^Q,S^K$ be the E8M0 scales grouped by every 32 D-axis elements.
Let the Q head count be $g$, where $1\le g\le32$, and the logical dimension $D=128$. Then:

$$
R_{t,h,j}=\sum_{a=0}^{3}S^Q_{t,h,a}S^K_{j,a}
\sum_{d=32a}^{32a+31}Q^{(4)}_{t,h,d}K^{(4)}_{j,d},
\qquad
s_{t,j}=\sum_{h=0}^{g-1}w_{t,h}\operatorname{ReLU}(R_{t,h,j}),
$$

$$
I_t=\operatorname{TopKIndices}_{j\in\Omega_t}(s_{t,j}),
\qquad V_t=s_{t,I_t}.
$$

The main computation process is:

1. Obtains logical 8-token block numbers from the valid candidate prefix, and locates K and scales by the PA page table or the TND sequence start.
2. Moves in candidate K/scales, computes the grouped dequantization QK correlation, and applies ReLU.
3. Multiplies the per-Query/head weights and reduces along Query heads to obtain the scores of candidate tokens.
4. Removes tokens beyond the valid length or causal range and selects the local TopK. When cross-core shards exist, they are merged into the final TopK.
5. Maps the selected positions back to the original logical token indexes, applies the optional index offset, and returns scores according to `return_value`.

The QK handoff is BF16, weights are converted from FP32 to BF16, and per-head fused multiply-add is rounded to BF16.
Weights can be negative, and final scores can also be negative. Invalid items are filled with `indices=-1, values=-inf`,
and valid indexes denote the original logical tokens, not positions in the candidate array.

Compressed causal and empty rows:

Let the valid Q/K lengths of the batch be $L_Q,L_K$, the Query row number $t$ start from 0,
$r=$ `cmp_ratio`, and $e=$ `cmp_residual_k` (taken as 0 when $r=1$).
When `mask_mode=0`, all valid K are visible. When `mask_mode=3`:

$$
L_t=\min\left(L_K,\max\left(0,
\left\lfloor\frac{rL_K+e-L_Q+t+1}{r}\right\rfloor\right)\right),
\qquad \mathcal V_t=\{j\mid0\le j<L_t\}.
$$

When $t\ge L_Q$, the candidate length is 0, or the intersection is empty, the entire row outputs invalid items.
The tail is filled when TopK is insufficient. `output_idx_offset` applies only to valid indexes.
[QSLI Metadata](../quant_sparse_lightning_indexer_metadata/README_en.md) generates LI/LD scheduling information on the AICPU based on candidate lengths and sequence parameters,
and the main kernel performs candidate movement, computation, and merging according to that information.

| Features and Constraints | Description |
| :--- | :--- |
| Quantization | `quant_mode=1`; MXFP4 E2M1, E8M0 scales |
| Head counts and dimensions | `Nq` is 1 to 32, `Nk=1`, logical `D=128`, and the packed last axis is 64 |
| Layout | Q/K support `TND/TND`, `TND/PA_BBND`, `BSND/BSND`, and `BSND/PA_BBND` |
| Candidate capacity | Fixed capacity 2048 per row, and the actual valid prefix length is `[0,2048]` |
| Candidate block | `candidate_block_size=8`; indexes are logical 8-token block numbers, not PA page numbers |
| PA page size | Multiple of 16, in the range `(0,1024]`; typical validation uses 64/128 |
| TopK / Mask | The `topk` range is `[1,8192]`; `mask_mode=0/3`; the `cmp_ratio` range is `[1,128]` |
| Metadata | Same-device contiguous `int32[1024]`, which must be provided explicitly |

For the implementation, see [quant_sparse_lightning_indexer.py](quant_sparse_lightning_indexer.py).

PA Key packing format:

Unlike QLI, which passes K and scales separately, the PA input of QSLI packs each 8-token block into 544 bytes:

```text
k[P, page_size/8, 544]
  [0:512]   MXFP4 K of 8 tokens, 64 bytes per token
  [512:544] E8M0 scales of 8 tokens, 4 bytes per token
```

The PA path leaves `descale_k` empty. TND K uses the independent
`k[T2,1,64]` and `descale_k[T2,1,2,2]`, and the corresponding first axis of BSND K is `[B,S2]`. Both K layouts omit `block_table`.

## Quick Start

Uses CANN 9.2.0, CANNBotDSL 0.7.0, PyTorch, and torch_npu.
PyTorch must provide `float8_e8m0fnu`, and the device must support MXFP4. Run in the repository root directory:

```bash
source ${install_path}/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/samples/attention/quant_sparse_lightning_indexer:$PWD/samples/attention/quant_sparse_lightning_indexer_metadata:$PYTHONPATH"
```

The following sample demonstrates PA data packing and the complete call. Random bytes are only for API demonstration and do not replace model quantization or accuracy benchmarks.

```python
import torch
import torch_npu
from quant_sparse_lightning_indexer import quant_sparse_lightning_indexer
from quant_sparse_lightning_indexer_metadata import quant_sparse_lightning_indexer_metadata

device = "npu:0"
torch.npu.set_device(device)
query_rows, key_tokens, page_size, topk = 6, 1024, 128, 512
pages = key_tokens // page_size
q = torch.randint(0, 256, (query_rows, 32, 64), dtype=torch.uint8).to(device)
w = torch.ones((query_rows, 32), dtype=torch.float32, device=device)
descale_q = torch.full((query_rows, 32, 2, 2), 127, dtype=torch.uint8, device=device)
key_bytes = torch.randint(0, 256, (pages, page_size, 1, 64), dtype=torch.uint8)
scale_bytes = torch.full((pages, page_size, 1, 2, 2), 127, dtype=torch.uint8)
k = torch.cat((key_bytes.reshape(pages, page_size // 8, 512),
               scale_bytes.reshape(pages, page_size // 8, 32)), dim=-1).to(device)
candidate = torch.full((query_rows, 1, 2048), -1, dtype=torch.int32, device=device)
valid_blocks = key_tokens // 8
candidate[:, 0, :valid_blocks] = torch.arange(valid_blocks, dtype=torch.int32, device=device)
candidate_length = torch.full((query_rows, 1), valid_blocks, dtype=torch.int32, device=device)
cu_q = torch.tensor([0, query_rows], dtype=torch.int32, device=device)
used_q = torch.tensor([query_rows], dtype=torch.int32, device=device)
used_k = torch.tensor([key_tokens], dtype=torch.int32, device=device)
block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)

metadata = quant_sparse_lightning_indexer_metadata(
    candidate_length, cu_seqlens_q=cu_q, seqused_q=used_q, seqused_k=used_k,
    max_seqlen_q=query_rows, max_seqlen_k=key_tokens,
    num_heads_q=32, num_heads_k=1, head_dim=128,
    topk=topk, quant_mode=1, candidate_block_size=8,
    layout_q="TND", layout_k="PA_BBND",
)
indices, values = quant_sparse_lightning_indexer(
    q, k, w, descale_q, candidate, candidate_length,
    cu_seqlens_q=cu_q, seqused_q=used_q, seqused_k=used_k,
    block_table=block_table, metadata=metadata,
    topk=topk, candidate_block_size=8, quant_mode=1, max_seqlen_q=query_rows,
    layout_q="TND", layout_k="PA_BBND", return_value=True,
)
torch.npu.synchronize()
assert indices.shape == values.shape == (query_rows, 1, topk)
```

Key parameters of `quant_sparse_lightning_indexer()`:

| Parameter | Type / Shape | Description |
| :--- | :--- | :--- |
| `q` | UINT8 `[T1,Nq,64]` | Packed MXFP4 Query |
| `k` | UINT8; PA `[P,page_size/8,544]`, TND `[T2,1,64]` | PA embeds K scales, and TND provides scales separately |
| `w` | FP32 `[T1,Nq]` | Per-Query/head weights |
| `descale_q` | UINT8 or E8M0 `[T1,Nq,2,2]` | MX scales of the Query |
| `descale_k` | UINT8 or E8M0 `[T2,1,2,2]` | Required only for the TND path; must be `None` for PA |
| `candidate_block_indices` | INT32 `[T1,1,2048]` | Within the valid prefix, valid and non-duplicate logical candidate block numbers; the suffix is ignored |
| `candidate_block_length` | INT32 `[T1,1]` | Number of candidate blocks per row. PA also accepts a one-dimensional length input with the same element count |
| `cu_seqlens_q / cu_seqlens_k` | INT32 `[B+1]` | Token prefix sums with leading zeros. TND Q/K each require the corresponding prefix sum |
| `seqused_q / seqused_k` | INT32 `[B]` or `None` | Number of actually available tokens per batch |
| `cmp_residual_k` | INT32 `[B]` or `None` | Provided only for causal compression, that is, when `mask_mode=3` and `cmp_ratio!=1` |
| `block_table` | INT32 `[B,max_pages]` or `None` | Mapping from PA logical pages to physical pages. Required for PA |
| `output_idx_offset` | INT32 `[T1,1]` or `None` | Adds an offset to the valid output indexes of each row |
| `metadata` | INT32 `[1024]` | Must be consistent with the current candidate length, sequence lengths, and static configuration |
| `max_seqlen_q` | int, defaults to `-1` | Maximum single-batch Q length. Provide it explicitly when known |
| `return_value` | bool, defaults to `False` | Returns an empty values tensor when False |
| Returns `indices / values` | INT32 / BF16 `[T1,1,topk]` | Logical indexes of valid tokens and the corresponding scores; invalid items are `indices=-1, values=-inf` |

TopK does not guarantee sorting by score. Indexes are neither positions in the candidate array nor physical PA addresses.
The caller should ensure the validity of lengths, candidate prefixes, and page table values, and cannot rely only on Host shape checks.
All inputs are placed on the same NPU, and regular inputs should be contiguous. TND K and descale_k must be contiguous. The internal axes of PA K must be contiguous, and axis 0 allows non-overlapping row spacing. PA K must provide `block_table` and `seqused_k`.
Q-related inputs and return values of BSND replace the `[T1]` first axis in the table with `[B,S1]` and omit Q/K prefix sums. Metadata should be regenerated after switching code versions.
Regenerate metadata after changing candidate lengths or sequence parameters. Do not reuse the scheduling results of another batch of inputs.

## Accuracy Testing

The test code is located at [test_quant_sparse_lightning_indexer.py](../../../test/attention/quant_sparse_lightning_indexer/test_quant_sparse_lightning_indexer.py).
Run in the repository root directory. MXFP4 inputs, candidate prefixes, page tables, and the PyTorch CPU reference are all generated by the tests:

```bash
python -m pytest -q test/attention/quant_sparse_lightning_indexer/test_quant_sparse_lightning_indexer.py
# Run only typical long-sequence cases
python -m pytest -q test/attention/quant_sparse_lightning_indexer/test_quant_sparse_lightning_indexer.py -k typical_case
```

NPU cases cover PA128, PA64, TND, causal compression, zero candidates, tail blocks, index offsets, and the return score switch,
and strictly check that invalid scores of rows with fewer than TopK and empty rows are `-inf`, using TopK=16 to regress LD non-full-block tail processing.
An independent CPU reference decodes MXFP4 and computes scores by BF16 QK/weights, per-head BF16 fused multiply-add, and BF16 output.
Only tokens within the candidate prefix and causal range can be selected, and the count, uniqueness, and TopK boundaries are checked (`rtol=1/128, atol=2.5e-5`).
`test_typical_case` in the test file uses the following parameters:

| B | S1 | Nq / Nk | D | S2 | K Layout / Page Size | TopK | Candidate Block Count / Size | mask_mode / cmp_ratio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 12 | 6 | 32 / 1 | 128 | 131072 | PA_BBND / 128 | 512 | 2048 / 8 | 3 / 2 |

Each batch uses independent physical pages, and page tables and candidate block orders are randomly permuted. Weights contain positive and negative values.
All Query rows are compared, and `return_value=True/False` are called separately.
The typical cases are marked `slow` and participate in tests by default. Fast regression can add `-m 'not slow'`.
There are 12 tests in total: 1 CPU reference check, 10 boundary regressions, and 1 typical accuracy test.

## Performance Data

The following are the existing msprof main kernel average times (µs):

| Case | B | S1 | Nq | Nk | D | S2 | PA Page Size | TopK | Candidate Block Count | Candidate Block Size | mask_mode | cmp_ratio | Average Time (μs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QSLI_128K | 12 | 6 | 32 | 1 | 128 | 131072 | 128 | 512 | 2048 | 8 | 3 | 2 | 90.265 |

`return_value=False`. Timing counts the main kernel, excluding metadata generation and Python call time.
