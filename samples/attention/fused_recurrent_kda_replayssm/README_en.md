# fused_recurrent_kda_replayssm

Dependency version: CANNBot-DSL 0.8.0.

An independent ReplaySSM verify operator based on CANNBot-DSL, targeting Ascend 950PR&950DT series products. The implementation is located at [`fused_recurrent_kda_replayssm.py`](fused_recurrent_kda_replayssm.py). The operator computes all candidate tokens from a read-only FP32 checkpoint, returns the KDA output, and writes the replay records used by the subsequent Commit.

## Description

The input Q/K/V have completed projection and convolution. The operator fuses row-level L2 normalization of Q/K, gate and beta activations, FP32 state recurrence, and replay record writing. For one batch and one head, tokens are numbered from 0. Let $Q_t,K_t,V_t\in\mathbb{R}^{D}$ be the raw inputs of the t-th token, $S_t\in\mathbb{R}^{D_v\times D_k}$ the recurrent state before processing that token, and $D_k=D_v=D=128$. Then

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

Here $\sigma(x)=(1+e^{-x})^{-1}$ and $S_0=$ `recurrent_state[b]`. Gate and decay are computed per key channel, and $\beta_t$ is a scalar per token per head. Recurrence uses FP32, and the output is converted to BF16. The records are saved as

$$
\operatorname{replay\_u}_t=\operatorname{FP16}(u_t),\qquad
\operatorname{replay\_k}_t=\operatorname{FP16}(k_t),\qquad
\operatorname{replay\_decay}_t=\operatorname{FP32}(d_t).
$$

The saved K is the normalized key, decay is the exponential value after activation, and U is the correction vector already multiplied by beta. FP16 U/K are only used to export records. Recurrence of subsequent tokens in the current round continues to use the FP32 working state.

### Verify and Commit

Verify does not modify `recurrent_state` and does not receive accepted arguments. After accepting candidates, call the independent [`commit_recurrent_kda_replayssm`](../commit_recurrent_kda_replayssm/README_en.md) to commit the accepted prefixes in order from the same checkpoint. For the first $a_b$ tokens of each batch, Commit uses the saved records to execute

$$
S\leftarrow S\operatorname{diag}(\operatorname{replay\_decay}_t)
+\operatorname{replay\_u}_t\operatorname{replay\_k}_t^{\top},\qquad
t=0,\ldots,a_b-1.
$$

When $a_b=0$, the checkpoint remains unchanged. Before reusing the record buffers, the Commit of the accepted prefix of the previous round must be completed. The next Verify overwrites the records corresponding to the valid tokens of the current round. Commit uses U/K rounded by FP16, and the results are compared with the FP32 working state of Verify by numeric tolerance.

## Quick Start

Add `samples/attention` to `PYTHONPATH` in the repository root directory and then run the following sample. The caller must pre-allocate the three replay record tensors and pass them by keyword. `out` is created inside the operator.

```bash
export PYTHONPATH="$PWD/samples/attention${PYTHONPATH:+:$PYTHONPATH}"
```

```python
import torch
import torch_npu

from fused_recurrent_kda_replayssm.fused_recurrent_kda_replayssm import (
    fused_recurrent_kda_replayssm,
)
from commit_recurrent_kda_replayssm.commit_recurrent_kda_replayssm import (
    commit_recurrent_kda_replayssm,
)

B, S, N, D = 2, 8, 6, 128
q = torch.randn(B, S, N, D, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
mixedqkv = torch.cat((q, k, v), dim=2).flatten(2).contiguous()
g = torch.randn_like(q)
beta = torch.randn(B, S, N, 1, device="npu", dtype=torch.bfloat16)
A_log = torch.zeros(N, device="npu", dtype=torch.float32)
dt_bias = torch.zeros(N, D, device="npu", dtype=torch.float32)
checkpoint = torch.zeros(B, N, D, D, device="npu", dtype=torch.float32)
replay_u = torch.empty(B, S, N, D, device="npu", dtype=torch.float16)
replay_k = torch.empty_like(replay_u)
replay_decay = torch.empty(B, S, N, D, device="npu", dtype=torch.float32)

out = fused_recurrent_kda_replayssm(
    mixedqkv, checkpoint, beta, g, None, A_log, dt_bias,
    layout_qkv="BSND",
    replay_u=replay_u, replay_k=replay_k, replay_decay=replay_decay,
)
# After Verify, the checkpoint is unchanged; the shape of out is [B, S, N, D].
accepted_tokens = torch.tensor([4, 0], device="npu", dtype=torch.int32)
commit_recurrent_kda_replayssm(
    checkpoint, replay_u, replay_k, replay_decay, accepted_tokens,
)
# Commit updates the checkpoint in place: the first batch commits 4 tokens, and the second stays unchanged.
```

## Prototype

```python
fused_recurrent_kda_replayssm(
    mixedqkv: torch.Tensor,
    recurrent_state: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float = -5.0,
    layout_qkv: str = "BSND",
    *,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    block_num: int | None = None,
) -> torch.Tensor
```

`scale` must be passed, and `None` can be used to select the default scaling value. Parameters after `*` can only be passed by keyword. Dynamic graphs and the `torch.compile` graph mode use the same Python function, and the graph mode registration name is `torch.ops.cannbotdsl_fused_recurrent_kda_replayssm.fused_recurrent_kda_replayssm`.

## Parameters

`B` is the number of batches, and `S` is the length of each sequence in dense layouts. For TND, `S` denotes the replay record capacity per batch. `T` is the total number of packed tokens of TND, `N` is the number of heads shared by Q/K/V, `D=128`, and `P=N*D`.

| Parameter | BSND Shape | Type | Required / Default | Description |
|:---|:---|:---|:---|:---|
| `mixedqkv` | `[B,S,3*P]` | BF16 | Required | Packed in complete Q, K, and V segments; the input has completed projection and convolution. |
| `recurrent_state` | `[B,N,D,D]` | FP32 | Required | Read-only checkpoint; the last two dimensions are Dv and Dk in order. |
| `beta` | `[B,S,N,1]` | BF16 | Required | Raw write logits, sigmoid executed inside the operator; the last dimension 1 must be kept. |
| `g` | `[B,S,N,D]` | BF16 | Required | Raw gate, activated by `A_log`, `dt_bias`, and `lower_bound`. |
| `scale` | Scalar | float / None | Required | Finite Query scaling value; `None` uses $1/\sqrt{D}$. |
| `A_log` | `[N]` | FP32 | Required | Log time scale of each head. |
| `dt_bias` | `[N,D]` | FP32 | Required | Gate bias per head per key channel. |
| `lower_bound` | Scalar | float | `-5.0` | Gate lower bound, range `[-5,0]`. |
| `layout_qkv` | Scalar | str | `"BSND"` | `"BSND"`, `"BNSD"`, or `"TND"`. |
| `replay_u` | `[B,S,N,D]` | FP16 | Required, keyword argument | Allocated by the caller, writes the correction vector U already multiplied by beta in place. |
| `replay_k` | `[B,S,N,D]` | FP16 | Required, keyword argument | Allocated by the caller, writes the normalized K in place. |
| `replay_decay` | `[B,S,N,D]` | FP32 | Required, keyword argument | Allocated by the caller, writes the exponential decay values after activation in place. |
| `cu_seqlens` | `[B+1]` | int32 / None | `None`; required for TND | Prefix sum of packed tokens; BSND/BNSD do not use it to partition sequences. |
| `block_num` | Scalar | int / None | `None` | AIC equivalent quota, which can be 8, 24, 28, or 32. Automatically selected by the current stream by default. |

### Layouts and Record Capacity

| Tensor | BSND | BNSD | TND |
|:---|:---|:---|:---|
| `mixedqkv` | `[B,S,3*N*D]` | `[B,3*N,S,D]` | `[T,3*N*D]` |
| `g`, `out` | `[B,S,N,D]` | `[B,N,S,D]` | `[T,N,D]` |
| `beta` | `[B,S,N,1]` | `[B,N,S,1]` | `[T,N,1]` |
| `replay_u`, `replay_k`, `replay_decay` | `[B,S,N,D]` | `[B,S,N,D]` | `[B,S,N,D]` |

The head dimension of BNSD is arranged as `N` heads each for Q, K, and V. BSND/TND flatten the three segments within each token. Replay records are always stored by batch, token, head, and channel, and do not change with the input layout.

BSND/BNSD usually allocate records as `[B,S,N,D]`, and each batch writes to `[0,S)`. A larger second dimension can also be reserved, and the unwritten suffix keeps the original values. For TND, $L_b=$ `cu_seqlens[b+1] - cu_seqlens[b]` and `1<=L_b<=S` is required. The record of packed token `cu_seqlens[b]+t` is written to `[b,t]`, and each batch starts from record position 0. The `[L_b,S)` suffix of the records keeps the original values.

## Return Value

Verify returns one `out` tensor. The three replay records are output in place through the passed buffers and are not returned again in the return value.

| Output | Shape | Type | Description |
|:---|:---|:---|:---|
| `out` | Same as `g` | BF16 | Output of all candidate tokens created inside the operator, with the same layout as `g`. |
| `replay_u`, `replay_k` | `[B,S,N,D]` | FP16 | Output in place for Commit; only the records of valid tokens in the current round are overwritten. |
| `replay_decay` | `[B,S,N,D]` | FP32 | Output in place for Commit; unused suffixes remain unchanged. |

`recurrent_state` is always read-only in Verify. Only the subsequent Commit writes the accepted results in place into the checkpoint.

## Constraints

- Supports Ascend 950PR&950DT series products, `B>0`, positive sequence lengths, `1<=N<=96`, and `Dk=Dv=128`. The head counts of Q/K/V must be the same.
- All tensors must be contiguous and on the same NPU, and dtypes and shapes must satisfy the preceding table. The three replay records use independent buffers, and their capacities and shapes must be identical.
- The physical batch count of BSND/BNSD must be consistent with `recurrent_state`. The `cu_seqlens` of TND must be int32 `[B+1]`, strictly increasing from 0 to `T`, and the length of each sequence must not exceed `S`. The caller ensures the validity of the NPU prefix sum values.
- `scale` must be finite, and `lower_bound` must be within `[-5,0]`. Sequence lengths are determined by the actual inputs and the record capacity, and are not fixed at 8.
- When `block_num=None`, the largest supported value within the current stream quota is selected. Explicit values can only be 8, 24, 28, or 32 and must not exceed the valid quota. The kernel launches at most `2*block_num` AIVs, and the actual number shrinks by the workload.
- Verify always computes all candidate tokens. The `num_accepted_tokens[b]` of Commit must be within `[0,L_b]`, and unwritten record suffixes must not be committed. The count is only passed to Commit.
- A dynamic compiled callable reuses the input layout, shape, and launch quota.

## Accuracy Testing

Run in the repository root directory. The tests require an Ascend NPU:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python -m pytest -q test/attention/fused_recurrent_kda_replayssm/test_fused_recurrent_kda_replayssm.py
```

Three accuracy cases cover BSND/BNSD/TND, 32/64/128-row tiling, cross-wave scheduling,
variable-length sequences, different accepted prefixes, and record suffix preservation. There is also a minimal full accuracy case with
`B=1,N=1,S=1,D=128`.
An independent CPU FP32 reference checks the outputs, the U/K/decay records, and the state after Commit, with the accuracy tolerance
`atol=rtol=0.005`. Read-only checkpoints, accepted=0, and unused record suffixes use zero tolerance.
