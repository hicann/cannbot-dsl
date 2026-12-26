# fused_recurrent_kda_snapshot

Dependency version: CANNBot-DSL 0.8.0.

This is a Kimi Delta Attention decode fused operator based on CANNBot-DSL, targeting Ascend 950PR&950DT series products. The implementation is located in [`fused_recurrent_kda_snapshot.py`](fused_recurrent_kda_snapshot.py), and the public Python function name is `fused_recurrent_kda`. The operator reads the initial state from the state pool, computes all candidate tokens of the current round, and saves a complete recurrent state snapshot for each token.

## Description

The input Q/K/V have completed projection and convolution. The operator fuses row-level L2 normalize for Q/K, gate and beta activation, per-token KDA recurrence, and state snapshot write-back. For one batch and one head, tokens are numbered from 0; let $Q_t,K_t,V_t\in\mathbb{R}^{D}$ be the raw input of token $t$, and $S_t\in\mathbb{R}^{D_v\times D_k}$ be the recurrent state before processing that token, where $D_k=D_v=D=128$. Then

$$
q_t=\frac{Q_t}{\sqrt{\sum_{j=1}^{D}Q_{t,j}^{2}+10^{-6}}},\qquad
k_t=\frac{K_t}{\sqrt{\sum_{j=1}^{D}K_{t,j}^{2}+10^{-6}}}.
$$

$$
\beta_t=\sigma(\beta_t^{\mathrm{raw}}),\qquad
\ell_t=\operatorname{lower\_bound}\cdot
\sigma\!\left(e^{A_{\log}}(g_t+\operatorname{dt\_bias})\right),\qquad
d_t=e^{\ell_t}.
$$

$$
\begin{aligned}
\bar S_t&=S_t\operatorname{diag}(d_t),\\
u_t&=\beta_t\left(V_t-\bar S_t k_t\right),\\
S_{t+1}&=\bar S_t+u_t k_t^{\top},\\
o_t&=\operatorname{scale}\cdot S_{t+1}q_t.
\end{aligned}
$$

Here, $\sigma(x)=(1+e^{-x})^{-1}$. The gate and decay are computed per key channel, and $\beta_t$ is a scalar for each token and each head. Q/K normalization, activation, and the working state recurrence use FP32; the output is converted to BF16, and each snapshot is converted to the dtype of `state`. Writing back a BF16 snapshot does not truncate the FP32 working state used by subsequent tokens in the current round.

### State Slots and Acceptance Counts

All of the following indexes start from 0. Let $I=$ `ssm_state_indices` and $a_b=$ `num_accepted_tokens[b]`, and let $p_b$ be the token start of batch $b$: $p_b=bS$ for BSND/BNSD and $p_b=$ `cu_seqlens[b]` for TND. The initial state of the recurrence in the current round is

$$
S_0^{(b)}=\operatorname{state}\!\left[I\!\left[p_b+\max(a_b-1,0)\right]\right].
$$

After the $t$-th candidate is computed, $S_{t+1}^{(b)}$ is written to slot $I[p_b+t]$. `num_accepted_tokens` only selects snapshots from the previous round and does not truncate the output of the current round; the current round still computes all candidates and overwrites the corresponding slots. When the count is 0 or 1, the slot of the first token of that sequence is read in both cases, so 0 does not automatically restore a separate unaccepted state.

When `ssm_state_indices` is not passed, contiguous slots from 0 to the total number of tokens minus one are used; when `num_accepted_tokens` is not passed, each batch defaults to 1. Before the call, the selected initial state must be written to the corresponding slots. Before the next call, update the counts or the slot mapping based on the acceptance results.

## Quick Start

After you add `samples/attention` to `PYTHONPATH` in the repository root, run the following example. `state` is allocated by the caller and updated in place; `out` is newly created inside the operator.

```bash
export PYTHONPATH="$PWD/samples/attention${PYTHONPATH:+:$PYTHONPATH}"
```

```python
import torch
import torch_npu

from fused_recurrent_kda_snapshot.fused_recurrent_kda_snapshot import (
    fused_recurrent_kda,
)

B, S, N, D = 2, 8, 6, 128
q = torch.randn(B, S, N, D, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
# Each token sequentially stores all Q heads, all K heads, and all V heads.
mixedqkv = torch.cat((q, k, v), dim=2).flatten(2).contiguous()
g = torch.randn_like(q)
beta = torch.randn(B, S, N, 1, device="npu", dtype=torch.bfloat16)
A_log = torch.zeros(N, device="npu", dtype=torch.float32)
dt_bias = torch.zeros(N, D, device="npu", dtype=torch.float32)
state = torch.zeros(B * S, N, D, D, device="npu", dtype=torch.float32)
ssm_state_indices = torch.arange(B * S, device="npu", dtype=torch.int32)
num_accepted_tokens = torch.ones(B, device="npu", dtype=torch.int32)

updated_state, out = fused_recurrent_kda(
    mixedqkv, state, beta, g, None, A_log, dt_bias,
    layout_qkv="BSND",
    ssm_state_indices=ssm_state_indices,
    num_accepted_tokens=num_accepted_tokens,
)
# updated_state is the state after in-place update; the shape of out is [B, S, N, D].
```

## Prototype

```python
fused_recurrent_kda(
    mixedqkv: torch.Tensor,
    state: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float = -5.0,
    layout_qkv: str = "BSND",
    *,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

`scale` must be passed, and `None` can be used to select the default scaling value; parameters after `*` can be passed only by keyword.

## Parameters

`B` is the number of batches, `S` is the length of each sequence in dense layouts, `T` is the total number of packed tokens for TND, `N` is the number of heads shared by Q/K/V, `D=128`, and `P=N*D`. `C` is the number of slots in the state pool, and `L_b` is the valid length of batch $b$. Let `L=B*S` (BSND/BNSD) or `L=T` (TND).

| Parameter | BSND shape | Type | Required / Default Value | Description |
|:---|:---|:---|:---|:---|
| `mixedqkv` | `[B,S,3*P]` | BF16 | Required | Packed by the complete Q, K, and V segments; the input has completed projection and convolution. |
| `state` | `[C,N,D,D]` | BF16 / FP32 | Required | Pool shared by the initial state and per-token snapshots, updated in place; the last two dimensions are Dv and Dk in order. |
| `beta` | `[B,S,N,1]` | BF16 | Required | Raw write logits, with sigmoid executed inside the operator; the last dimension 1 must be retained. |
| `g` | `[B,S,N,D]` | BF16 | Required | Raw gate, activated by `A_log`, `dt_bias`, and `lower_bound`. |
| `scale` | Scalar | float / None | Required | Query scaling value; `None` uses $1/\sqrt{D}$. |
| `A_log` | `[N]` | FP32 | Required | Log time scale of each head. |
| `dt_bias` | `[N,D]` | FP32 | Required | Gate bias of each head and each key channel. |
| `lower_bound` | Scalar | float | `-5.0` | Lower bound of the gate, in the range `[-5,0]`. |
| `layout_qkv` | Scalar | str | `"BSND"` | `"BSND"`, `"BNSD"`, or `"TND"`. |
| `cu_seqlens` | `[B+1]` | int32 / None | `None`; required for TND | Prefix sum of packed tokens; BSND/BNSD do not use it to divide sequences. |
| `ssm_state_indices` | `[L]` | int32 / None | `None` | State slot corresponding to each token; contiguous mapping by default. |
| `num_accepted_tokens` | `[B]` | int32 / None | `None` | Number of tokens accepted in the previous round, used to select input snapshots; each batch defaults to 1. |

### Layout Description

| Tensor | BSND | BNSD | TND |
|:---|:---|:---|:---|
| `mixedqkv` | `[B,S,3*N*D]` | `[B,3*N,S,D]` | `[T,3*N*D]` |
| `g` and `out` | `[B,S,N,D]` | `[B,N,S,D]` | `[T,N,D]` |
| `beta` | `[B,S,N,1]` | `[B,N,S,1]` | `[T,N,1]` |
| `ssm_state_indices` | `[B*S]` | `[B*S]` | `[T]` |

For BNSD, the head dimension is arranged as `N` heads each for Q, K, and V; BSND/TND flatten these three segments within each token. The state pool is `[C,N,D,D]` for all three layouts. Slot indexes in dense layouts are always flattened by batch and token, independent of the physical positions in the head dimension.

For TND, `cu_seqlens` is the `[B+1]` prefix sum, where $L_b=$ `cu_seqlens[b+1] - cu_seqlens[b]`; each sequence independently selects the initial state and performs the recurrence.

## Return Value

The Python function returns `(state, out)`.

| Return Value | Shape | Type | Description |
|:---|:---|:---|:---|
| `state` | `[C,N,D,D]` | Same as the passed-in `state` | The same tensor as the input; the mapped slots have been written with the per-token snapshots of the current round, and other slots remain unchanged. |
| `out` | Same as `g` | BF16 | Output of all candidate tokens newly created inside the operator, with the same layout as `g`. |

The module also provides `fused_recurrent_kda_functional` with the same signature, which likewise updates in place and returns `state`; functional in the name does not mean copying the state pool.

## Constraints

- Ascend 950PR&950DT series products is supported; `B>0`, sequence lengths are positive, `1<=N<=96`, and `Dk=Dv=128`. The head counts of Q/K/V must be the same.
- All public input tensors must be contiguous and reside on the same NPU, and their dtypes and shapes must satisfy the preceding table.
- BSND/BNSD require `C>=B*S`; TND requires `C>=T`. Each item of `ssm_state_indices` must be in `[0,C)`, and slots used in the same call must not repeat, to avoid snapshot overwriting or cross-sequence read/write conflicts.
- `num_accepted_tokens[b]` must be in `[0,L_b]`. It is used to select historical snapshots and does not mean that only these tokens are computed in the current round.
- For TND, `cu_seqlens` must increase strictly from 0 to `T`, and each sequence must be non-empty. Values of the indexes, acceptance counts, and NPU prefix sums are not copied back to the host machine for verification; you must guarantee their validity.
- `lower_bound` must be in `[-5,0]`. The current API does not have the `block_num` parameter of ReplaySSM, and the operator schedules based on the workload and the AIV quota of the current stream.

## Precision Test

Run in the repository root; the test requires an Ascend NPU:

```bash
python -m pytest -q test/attention/fused_recurrent_kda_snapshot/test_fused_recurrent_kda_snapshot.py
```

The current regression includes three precision scenarios, BSND, BNSD, and TND, uses FP32 state, and covers non-contiguous slot mappings and acceptance counts 0, 4, and 8. Both the outputs and the updated state pool are compared with the standalone PyTorch golden, with the tolerance `atol=rtol=5e-3`.

## Performance

The test uses CANN 9.2, a Release build, and msprof `Task Duration` collection. The fixed shape is `B=16,N=6,S=8,D=128`, with BSND, FP32 state, and `accepted=4`; first run 10 warmups, and then retain 100 Snapshot tasks.

| Task Duration median (us) | Minimum (us) | Average (us) | P90 (us) | Maximum (us) |
|--:|--:|--:|--:|--:|
| 18.0585 | 16.758 | 17.9963 | 18.702 | 19.258 |
