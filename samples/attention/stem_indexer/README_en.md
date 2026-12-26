# Stem Indexer

This is the sparse Attention block selection operator implemented based on CANNBotDSL, which computes scores from Q/K block-level features and the Value magnitude bias,
selects Key Blocks through dynamic TopK, and outputs block indexes and valid lengths, targeting Ascend NPUs.

## Operator Description

Computation formula:

$$
S_{b,h,i,j}=\frac{Q_{b,h,i}\cdot K_{b,\lfloor h/G\rfloor,j}^{T}}{(B_s/T_s)^2}
+\mathrm{bias}_{b,\lfloor h/G\rfloor,j},\qquad G=N_q/N_k
$$

$$
\mathrm{indices}_i=\mathrm{Sink}_i\mathbin{\Vert}
\operatorname{TopK}(S_i,\widehat K_i)\mathbin{\Vert}\mathrm{Window}_i
$$

Inputs are block-level features aggregated and flattened by the upstream, not raw token Q/K; this operator does not perform Softmax or Attention weighted summation.
With `stem_block_size=128` and `stem_stride=16`, the block-level feature dimension is 2048 and the score scaling factor is `1/64`.
TopK candidates exclude the mandatory Sink/Window, and output indexes are unique.

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | Q/K are bfloat16, and bias is float32; output indexes and lengths are int32 |
| Layout | Q/K are BNSD block-level features: `[B,N,Qmax or Kmax,2048]` |
| Batch | `1 ≤ B ≤ 65536`, also limited by device memory capacity |
| GQA | `Nq ∈ {32,64}` and `Nk ∈ {2,4,8}`, and Nq must be an integer multiple of Nk |
| Block Parameters | `stem_block_size=128` and `stem_stride=16` |
| Sparse Strategy | Right-down Causal, non-causal, fixed Sink/Window, and Position-Decay are supported |
| Fixed Retained Blocks | `initial_blocks=4` and `window_size=4` |
| Sorting Precision | p1: FP32 scores / UINT32 key; p2: BF16 scores / UINT16 key; global indexes are all 32-bit |
| Dynamic Budget | `0 < alpha ≤ 1`, with at most 256 items of regular TopK per row, excluding Sink/Window |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

For the implementation, see [stem_indexer.py](stem_indexer.py). Before calling, use the independent
[stem_indexer_metadata](stem_indexer_metadata.py) AICPU operator to generate metadata.

### Visible Range and Dynamic Budget

Let $Q_b=\lceil L_b^q/128\rceil$, $K_b=\lceil L_b^k/128\rceil$,
and $P_b=\lceil L_b^p/128\rceil$ denote the block counts of valid Q, K, and prompt respectively.
In causal mode, the number of visible K blocks of the $i$-th Q block is
$v_i=\operatorname{clamp}(K_b-Q_b+i+1,0,K_b)$; non-causal or decode scenarios with a Q token length of 1 take $v_i=K_b$.

The first `min(4, v_i)` Sink blocks and at most 4 Window blocks at the end are mandatorily retained, and the two do not overlap.
Other visible blocks serve as TopK candidates; when all candidates need to be retained, the visible indexes are output directly.

The initial budget of Position-Decay is:

$$
K_s=\begin{cases}
P_b,&P_b<56,\\
\lfloor0.2P_b+30\rfloor,&56\le P_b<160,\\
\lfloor0.1P_b+30\rfloor,&P_b\ge160.
\end{cases}
$$

Let $p_i=i+K_b-Q_b$ and $\Delta=P_b-K_s$. If $p_i<K_s$ or $\Delta\le1$, take $K_i=K_s$; otherwise:

$$
K_i=\operatorname{clamp}\left(
\left\lfloor K_s+\frac{p_i-K_s}{\Delta-1}(\alpha K_s-K_s)\right\rfloor,1,K_s\right),
\qquad\widehat K_i=\min(K_i,256,\text{candidate block count}).
$$

`alpha=1` means the budget does not decay. The caller should rely on the valid index set and length, not on the internal arrangement of TopK or the order of equal-score elements.

## Quick Start

After installing CANNBotDSL, PyTorch, and torch_npu, execute in the repository root directory:

```bash
source /home/<user>/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/samples/attention/stem_indexer:$PYTHONPATH"
```

```python
import torch
import torch_npu
from stem_indexer import FixedAttributes, stem_indexer
from stem_indexer_metadata import stem_indexer_metadata

B, Nq, Nk, Qmax, Kmax, Df = 1, 32, 4, 16, 64, 2048
q = torch.randn(B, Nq, Qmax, Df, dtype=torch.bfloat16).npu()
k = torch.randn(B, Nk, Kmax, Df, dtype=torch.bfloat16).npu()
bias = torch.randn(B, Nk, Kmax, dtype=torch.float32).npu()
q_seq_lens = torch.full((B,), Qmax * 128, dtype=torch.int32).npu()
kv_seq_lens = torch.full((B,), Kmax * 128, dtype=torch.int32).npu()
num_prompt_tokens = kv_seq_lens.clone()

metadata = stem_indexer_metadata(
    q_seq_lens, kv_seq_lens, Nq, Nk,
    causal=True, stem_block_size=128, window_size=4, dim_qkflat=Df,
)
sparse_indices, sparse_seq_len = stem_indexer(
    q, k, bias, q_seq_lens, kv_seq_lens, num_prompt_tokens,
    attrs=FixedAttributes(causal=True, alpha=1.0, topk_score_precision=2),
    metadata=metadata,
)
torch.npu.synchronize()
# sparse_indices: [1, 32, 16, 64], int32
# sparse_seq_len: [1, 32, 16], int32
```

Key parameters of `stem_indexer()`:

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| `q` | — | BF16 Q block-level features, with shape `(B, Nq, Qmax, 2048)` |
| `k` | — | BF16 K block-level features, with shape `(B, Nk, Kmax, 2048)` |
| `bias` | — | FP32 Value magnitude bias, with shape `(B, Nk, Kmax)` |
| `q_seq_lens` | — | INT32 `(B,)`, per-batch Q token lengths, within the range `[0, Qmax * 128]` |
| `kv_seq_lens` | — | INT32 `(B,)`, per-batch K token lengths, within the range `[0, Kmax * 128]` |
| `num_prompt_tokens` | — | INT32 `(B,)`, per-batch prompt token counts, which must not be smaller than the corresponding K lengths |
| `attrs.causal` | `True` | Whether to use Right-down Causal |
| `attrs.stem_block_size / stem_stride` | `128 / 16` | Fixed block parameters |
| `attrs.alpha` | `1.0` | Finite decay parameter, within the range `(0, 1]` |
| `attrs.initial_blocks / window_size` | `4 / 4` | Fixed Sink/Window block counts |
| `attrs.topk_score_precision` | `2` | 1: FP32 scores; 2: BF16 scores |
| `metadata` | `None` | Must explicitly pass the INT32 NPU tensor generated by the independent AICPU operator |
| `block_dim` | `None` | Queries the available Cube core count of the current device/stream by default; can be specified explicitly, but must not exceed the available core count and the layout upper limit 36 |
| Return Value `sparse_indices` | — | INT32 `(B, Nq, Qmax, Kmax)`, logical K block indexes, with invalid positions `-1` |
| Return Value `sparse_seq_len` | — | INT32 `(B, Nq, Qmax)`, the number of valid indexes in each row, with invalid Q rows 0 |

Length parameters are per-batch token counts, not block counts or prefix sums. Q/K block capacities must be greater than 0.
Non-contiguous inputs are converted to contiguous tensors by the entry; select the target NPU before calling, and metadata and length inputs must reside on that device.
The Host only validates shape, dtype, and attribute specifications and does not read the values of device tensors; the caller should ensure that length values meet the preceding ranges.
The length, heads, causal, window, and core count of metadata must match the main operator; when `block_dim` is specified explicitly, both calls must pass it.
Outputs keep the input capacity, and only `sparse_indices[b,h,i,:sparse_seq_len[b,h,i]]` is valid; reserve input, output, and workspace memory in advance.

## Precision Testing

The test script resides in [test/attention/stem_indexer/test_stem_indexer.py](../../../test/attention/stem_indexer/test_stem_indexer.py) and needs to run in an NPU environment.

```bash
python -m pytest test/attention/stem_indexer/test_stem_indexer.py -v
```

The tests contain 8 representative cases, compare with the PyTorch reference, and cover the following scenarios:

- **Sorting precision**: p1 (UINT32 key) and p2 (UINT16 key).
- **Sparse strategies**: causal, non-causal, and different Position-Decay coefficients.
- **Input shapes**: different GQA head configurations, variable-length batches, non-whole-block lengths, and long sequences.
- **Boundary handling**: zero TopK, valid index ranges, output lengths, Sink/Window, and TopK boundary scores.

TopK boundary scores use relative tolerance `1e-3` and absolute tolerance `2.5e-5`; the number of differences exceeding the boundary tolerance
accounts for at most `0.5%` of all valid output elements. Structural errors do not apply this tolerance.

## Performance Comparison

![Stem Indexer DSL vs SI performance comparison](../../../figures/stem_indexer.png)

This is the performance comparison of Stem Indexer (CANNBot-DSL) and SI (AscendC) on 12 typical cases (collected by msprof, sorted by Stem Indexer duration in ascending order).
