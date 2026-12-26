# flash_kda_cp_preprocess

## Applicable Products

- Ascend 950PR&950DT series products: Supported.

## Description

`flash_kda_cp_preprocess` implements the first half of CP prefill for Kimi Delta Attention based on CANNBot-DSL. The operator completes intra-block matrix computation and intra-rank recursive summarization in one AICore kernel, returns eight tensors for the caller to perform cross-rank prefix scans, and then passes them to `flash_kda_cp_main`. The implementation resides in [`flash_kda_cp_preprocess.py`](flash_kda_cp_preprocess.py).

At call time, generate the scheduling metadata first, and then perform the computation:

1. [`flash_kda_cp_preprocess_metadata`](flash_kda_cp_preprocess_metadata.py): Generates scheduling information based on input shapes, layouts, and the current AICore quota.
2. `flash_kda_cp_preprocess`: Consumes the metadata, launches the AICore operator, and performs intra-block computation and intra-rank state summarization.

### Computation Process

First, normalize the inputs and compute the gated activation:

$$
Q=\operatorname{L2Norm}(Q_{\mathrm{raw}}),\qquad
K=\operatorname{L2Norm}(K_{\mathrm{raw}}),
$$

$$
g=\mathrm{lower\_bound}\cdot
\operatorname{sigmoid}\left(\exp(\mathrm{A\_log})\cdot(g_{\mathrm{raw}}+\mathrm{dt\_bias})\right),
\qquad
\beta=\operatorname{sigmoid}(\beta_{\mathrm{raw}}).
$$

The subscript raw denotes the original tensors passed through the API. `L2Norm` normalizes along the last axis, with epsilon of `1e-6`; $Q$, $K$, $g$, and $\beta$ in subsequent formulas are all the processed results described above.

Let the intra-block cumulative log gate be $G_t=\sum_{i\le t}g_i$, and the decay be $\gamma_t=\exp(G_t)$ ($i,t$ are intra-block token subscripts, per Key channel), and define:

$$
\tilde K=\gamma\odot K,\qquad
\bar K=\gamma^{-1}\odot K,\qquad
\tilde Q=\operatorname{scale}\cdot(\gamma\odot Q),
\qquad
K^r=e^{G_{\mathrm{end}}-G}\odot K,
$$

Here $G_{\mathrm{end}}$ is the cumulative log gate at the end of the block. Sequences are split into blocks of 64 tokens, and within each chunk the strict lower-triangular matrix and its inverse are computed first:

$$
T=\operatorname{stril}\!\left(\operatorname{diag}(\beta)\tilde K\bar K^{\top}\right),
\qquad A^{-1}=(I+T)^{-1},
$$

$$
U=A^{-1}\operatorname{diag}(\beta)V,
\qquad W=A^{-1}\operatorname{diag}(\beta)\tilde K,
\qquad M_{qk}=\operatorname{tril}\!\left(\tilde Q\bar K^{\top}\right).
$$

The output tensors correspond to the preceding formulas as follows: `qg` $=\tilde Q$, `kg` $=K^r$, `u` $=U$, `w` $=-W$ (the negative sign is already included, so that `flash_kda_cp_main` can add it directly), `mqk` $=M_{qk}$ (including the diagonal lower triangle), and `decay` $_c=e^{G_{\mathrm{end}}}$ (per-channel decay at the end of the block).

The second stage synthesizes all valid chunks within the rank into an affine state summary. The state is stored as `[Value *channel*, Key *channel*]`, consistent with `flash_kda_cp_main`. Let $H_c$ be the state after block $c$, and $L$ be the actual number of valid chunks of the current logical sequence; the recurrence is $H_c=H_{c-1}P_c+b_c$, where:

$$
P_c=\operatorname{diag}(\mathrm{decay}_c)-W_c^{\top}K_c^r,
\qquad
b_c=U_c^{\top}K_c^r,
$$

Then the return values are:

$$
\mathrm{transition}=P_1 P_2\cdots P_L,
\qquad
\mathrm{state\_ext}=\sum_{c=1}^{L}b_c\Big(\prod_{j=c+1}^{L}P_j\Big).
$$

The products are arranged from left to right in chunk order, and an empty product is the identity matrix. The summary of this rank is $H_{\mathrm{out}}=H_{\mathrm{in}}\,\mathrm{transition}+\mathrm{state\_ext}$. The caller performs an external CP exclusive prefix scan on the summaries of all ranks to obtain the composite summary $(\Phi_{<r},\Psi_{<r})$ before the current rank, and then computes `local_initial_state` $=H_{\mathrm{global}}\Phi_{<r}+\Psi_{<r}$ from the global initial state. The prefix of the first rank is the identity transform and a zero additive term; pass this initial state together with the preprocessing results to `flash_kda_cp_main`.

## Prototype

First call `flash_kda_cp_preprocess_metadata(q, v, layout_qkv, cu_seqlens)` in the metadata script of the same directory, and then pass the result as `metadata` to the main API.

```python
flash_kda_cp_preprocess.flash_kda_cp_preprocess.flash_kda_cp_preprocess(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    scale: float, A_log: torch.Tensor, dt_bias: torch.Tensor, lower_bound: float,
    layout_qkv: str, metadata: torch.Tensor, cu_seqlens: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

The module path is `flash_kda_cp_preprocess.flash_kda_cp_preprocess`.

## Parameters

`B` is the number of logical sequences, `Nqk` is the Query/Key head count, `Nv` is the Value head count, `S` is the length of each sequence in BNSD/BSND, `T` is the total token count of TND, `D = 128` is the unified head width, and `M` is the capacity returned by the metadata API. The chunk capacity `C` is `ceil(S / 64) + B - 1` for BNSD/BSND and `ceil(T / 64) + B - 1` for TND; metadata is scheduled by the actual `ceil(length_i / 64)` of each logical sequence.

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `q` | Tensor | Required | Original Query; the kernel normalizes by row. | bfloat16 | BNSD: `[B, Nqk, S, D]`; see the following table for other layouts |
| `k` | Tensor | Required | Original Key; the shape and layout are the same as `q`, and the kernel normalizes by row. | bfloat16 | Same as `q` |
| `v` | Tensor | Required | Value. | bfloat16 | BNSD: `[B, Nv, S, D]`; see the following table for other layouts |
| `g` | Tensor | Required | Original per-channel gate input; see Computation Process for the activation formula. | bfloat16 | Same as `v` |
| `beta` | Tensor | Required | Original per-token write logits; the kernel performs sigmoid. | bfloat16 | BNSD: `[B, Nv, S]`; see the following table for other layouts |
| `scale` | float | Required | Query-key scaling factor, usually `D ** -0.5`. | float32 | - |
| `A_log` | Tensor | Required | Log time scale of each Value head. | float32 | `[Nv]` |
| `dt_bias` | Tensor | Required | Gate bias of each Value head and each Key channel. | float32 | `[Nv, D]` |
| `lower_bound` | float | Required | Gate lower bound, with a value range of `[-5, 0]`. | float32 | - |
| `layout_qkv` | str | Required | Input layout, with the value `"BNSD"`, `"BSND"`, or `"TND"`. | - | - |
| `metadata` | Tensor | Required | Scheduling tensor returned by the accompanying metadata API. | int32 | `[M]`, where the capacity `M` is determined by the metadata API |
| `cu_seqlens` | Tensor | Required for TND; not passed for other layouts | Token boundaries of each logical sequence in TND, with the first item 0 and the last item `T`. | int32 | `[B+1]` |

Input shapes corresponding to each layout:

| `layout_qkv` | `q`, `k` | `v`, `g` | `beta` |
|:---|:---|:---|:---|
| `BNSD` | `[B, Nqk, S, D]` | `[B, Nv, S, D]` | `[B, Nv, S]` |
| `BSND` | `[B, S, Nqk, D]` | `[B, S, Nv, D]` | `[B, S, Nv]` |
| `TND` | `[T, Nqk, D]` | `[T, Nv, D]` | `[T, Nv]` |

### Recurrence Precision

The matrix multiplication operands, accumulation, and storage of local affine matrices and rank summaries are all FP32.
`transition`, `state_ext`, and `decay` use FP32; `qg`, `kg`, `u`, `w`, and `mqk` use BF16.

### metadata Input Parameters

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `q` | Tensor | Required | Query same as the main operator; only the shape, layout, and device information are read. | bfloat16 | Same as `q` of the main operator |
| `v` | Tensor | Required | Value same as the main operator; only the shape, layout, and device information are read. | bfloat16 | Same as `v` of the main operator |
| `layout_qkv` | str | Required | Layout consistent with the main operator. | - | - |
| `cu_seqlens` | Tensor | Required for TND | TND sequence boundaries consistent with the main operator. | int32 | `[B+1]` |

The metadata API only reads the attributes of `q/v` and does not read their values; under TND, it reads the boundary values of `cu_seqlens` to divide logical sequences.

### Metadata Reuse

`flash_kda_cp_preprocess` does not generate metadata. Metadata must be regenerated when `B`, `Nv`, the dense length `S`, the TND total length `T` or `cu_seqlens` boundaries, the layout, the valid AICore quota of the current stream, or the version of the built-in scheduling cost formula changes; the values of `q/v` do not affect scheduling. The network can generate metadata once at the beginning of forward and reuse it across layers with the same scheduling configuration.

Metadata records the number of chunks actually consumed by each logical sequence; the unified capacity of intermediate quantities can be computed with `chunk_capacity_upper_bound` exported by the same module: pass `(B, S)` for BNSD/BSND and `(B, T)` for TND, and the results are the `C` values corresponding to the preceding layouts respectively.

The two CP metadata entries follow the FlashKDA stage12w ABI and generate scheduling records on the device side; each script independently manages AICPU compilation and caching. Call the corresponding entries separately to generate the metadata of preprocess and main, and the main operator does not read back scheduling results on the Host.

## Return Value

The return order is `(transition, state_ext, decay, qg, kg, u, w, mqk)`. `qg`, `kg`, `u`, and `w` uniformly use BNSD storage for BNSD/BSND inputs; TND inputs and outputs are `[T, ...]`. Chunk-level quantities are allocated by the unified capacity, and all reside on the device of the inputs.

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `transition` | Tensor | Required | rank-local state affine transform; see Computation Process. | float32 | `[B, Nv, D, D]` |
| `state_ext` | Tensor | Required | rank-local state affine additive term; see Computation Process. | float32 | `[B, Nv, D, D]` |
| `decay` | Tensor | Required | Per-channel decay at the end of each block; `C` is the preceding unified capacity, and in metadata each sequence consumes only its own valid chunks. | float32 | `[B, Nv, C, D]` |
| `qg` | Tensor | Required | Decayed and scaled Query. | bfloat16 | BNSD/BSND inputs: `[B, Nv, S, D]`; TND inputs: `[T, Nv, D]` |
| `kg` | Tensor | Required | Key with decay recovered relative to the end of the block. | bfloat16 | BNSD/BSND inputs: `[B, Nv, S, D]`; TND inputs: `[T, Nv, D]` |
| `u` | Tensor | Required | Intra-block Value contribution. | bfloat16 | BNSD/BSND inputs: `[B, Nv, S, D]`; TND inputs: `[T, Nv, D]` |
| `w` | Tensor | Required | Intra-block Key contribution, with the negative sign included. | bfloat16 | BNSD/BSND inputs: `[B, Nv, S, D]`; TND inputs: `[T, Nv, D]` |
| `mqk` | Tensor | Required | Intra-block QK matrix including the diagonal lower triangle; trailing capacity slots remain unconsumed. | bfloat16 | `[B, Nv, C, 64, 64]` |

## Constraints

- BNSD and BSND fixed-length inputs and multi-sequence TND inputs are supported, with `S/T > 0`, and the tail block of each sequence can be less than 64; chunk intermediate quantities are requested by the `C` corresponding to the preceding layouts.
- For TND, the shape of `cu_seqlens` is `[B+1]`, boundaries increase monotonically, the first item is 0, and the last item is `T`; metadata, Stage1, and summary are scheduled by logical sequence in one launch.
- The current API is used for the first half of CP prefill computation, requiring `D = 128` and `B >= 1`.
- GQA is supported, requiring `1 <= Nqk <= Nv` and `Nv % Nqk == 0`; metadata scheduling requires that the number of tasks in a single round not exceed 861.
- All tensors reside on the same NPU and satisfy the dtypes in the parameter table; the stride of the last dimension of `q/k/v/g` is 1, and `A_log`, `dt_bias`, `metadata`, and `cu_seqlens` must be contiguous. When generating metadata, `q/v` must also be contiguous.
- The main operator and metadata use the same valid core count of the current stream; the full barrier synchronization in the kernel depends on this convention.

## Examples

```python
import math
import torch
import torch_npu
from flash_kda_cp_preprocess.flash_kda_cp_preprocess import flash_kda_cp_preprocess
from flash_kda_cp_preprocess.flash_kda_cp_preprocess_metadata import flash_kda_cp_preprocess_metadata

B, Nqk, Nv, S, D = 1, 1, 1, 1024, 128
q = torch.randn(B, Nqk, S, D).bfloat16().npu()
k = torch.randn_like(q)
v = torch.randn(B, Nv, S, D).bfloat16().npu()
g = torch.randn_like(v)
beta = torch.randn(B, Nv, S).bfloat16().npu()
A_log = torch.zeros(Nv, dtype=torch.float32).npu()
dt_bias = torch.zeros(Nv, D, dtype=torch.float32).npu()

metadata = flash_kda_cp_preprocess_metadata(q, v, "BNSD")
prepared = flash_kda_cp_preprocess(q, k, v, g, beta, 1 / math.sqrt(D),
    A_log, dt_bias, -5.0, "BNSD", metadata)
```

`prepared[0]` and `prepared[1]` are used by the caller to perform cross-rank prefix scans; other results are passed to `flash_kda_cp_main`.

## Precision Testing

Run the single-file test in the repository root directory. The test file embeds an independent FP32 chunked recurrence golden,
compares each of the eight outputs tensor by tensor with `atol=0.005, rtol=0.005`, and checks the 99.9th percentile normalized error.
Precision testing retains three white-box scenarios of BNSD, BSND, and TND and one minimal full scenario; it also covers the minimal
metadata scheduling capacity:

```bash
python -m pytest -q test/attention/flash_kda_cp_preprocess/test_flash_kda_cp_preprocess.py
```

## Performance

Measurement environment: Ascend 950PR, CANN 9.2.0, 32 AICs / 64 AIVs.
The following table lists the Task Duration of the independent kernel in μs; four interleaved rounds are compared, with each group warmed up 3 times and sampled 8 times, taking the median of the group medians.
Before each warm-up and sampling, 1 GiB software L2 eviction and synchronization complete; eviction, metadata, Host, and external prefix scans are excluded from the durations.

| Layout | B | S | Nv=Nqk | D | Duration (μs) |
|:---|--:|--:|--:|--:|--:|
| BSND | 1 | 16384 | 6 | 128 | 1042.894 |
| BSND | 1 | 16384 | 12 | 128 | 1967.678 |
| BSND | 1 | 1024 | 96 | 128 | 1008.822 |
| BNSD | 1 | 577 | 5 | 128 | 62.447 |
