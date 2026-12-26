# commit_recurrent_kda_replayssm

Dependency version: CANNBot-DSL 0.8.0.

## Applicable Products

- Ascend 950PR&950DT series products: Supported
- Core control: the public parameters support AIC equivalent quotas of 8, 24, 28, and 32; the kernel launches no more than `2*block_num` AIVs

## Description

`commit_recurrent_kda_replayssm` commits the accepted tokens of each batch to the recurrent state in order, based on the replay record saved by Mega ReplaySSM. The implementation is located in [`commit_recurrent_kda_replayssm.py`](commit_recurrent_kda_replayssm.py).

### Computation Process

For the first `num_accepted_tokens[b]` tokens of batch `b`, the operator executes the following in sequence:

$$
S \leftarrow S \odot decay + U K^{\top}.
$$

The operator updates `recurrent_state` in place and does not modify the replay record.

A dynamic compiled callable covers all positive `B`, `S`, and `N` values and the four core control configurations. The module provides both native binary registration and `torch.compile` graph mode registration.

## Prototype

```python
commit_recurrent_kda_replayssm.commit_recurrent_kda_replayssm.commit_recurrent_kda_replayssm(
    recurrent_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    block_num: Optional[int] = None,
) -> None
```

The module path is
`commit_recurrent_kda_replayssm.commit_recurrent_kda_replayssm`.
Except for `block_num`, all parameters are required.
The dynamic graph directly calls the preceding Python function; the graph mode still calls the same function, and Dynamo replaces it with
`torch.ops.cannbotdsl_commit_recurrent_kda_replayssm.commit_recurrent_kda_replayssm`.
The native binary registration name is `commit_recurrent_kda_replayssm`.

## Parameters

`B`, `S`, and `N` are positive runtime dimensions, and `D = 128`.

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `recurrent_state` | Tensor | Required | Input checkpoint; the operator commits the accepted tokens in place. | float32 | `[B, N, D, D]` |
| `replay_u` | Tensor | Required | U saved by ReplaySSM. | float16 | `[B, S, N, D]` |
| `replay_k` | Tensor | Required | K saved by ReplaySSM. | float16 | `[B, S, N, D]` |
| `replay_decay` | Tensor | Required | decay saved by ReplaySSM. | float32 | `[B, S, N, D]` |
| `num_accepted_tokens` | Tensor | Required | Number of tokens committed for each batch. | int32 | `[B]` |
| `block_num` | int | Optional | AIC quota; value can be `8`, `24`, `28`, or `32`; automatically selected by default. | - | - |

## Return Value

The operator does not return a tensor. The computation result is written to `recurrent_state`.

## Constraints

- `B`, `S`, and `N` are only required to be positive, and `D = 128` is fixed; no artificial upper limits are imposed on batch, sequence, or head.
- Each element of `num_accepted_tokens` must be in `[0, S]`.
- All input tensors must be contiguous, reside on the same NPU, and satisfy the dtype and shape requirements in the parameter table.
- When `block_num=None`, the operator reads the effective AIC quota of the current stream and selects the largest supported value that does not exceed the quota.
- The explicit `block_num` must not exceed the effective AIC quota of the current stream on the device.
- The commit kernel launches at most `2 * block_num` AIVs; the actual number is determined by `B` and the number of tasks.
- The operator modifies only `recurrent_state` in place.
- Accepted values are not copied back to the host machine for verification; you must ensure that each value is in `[0,S]`.
- A compiled callable reuses the runtime B, S, N, and the four core control configurations; under the same compilation cache directory, these shapes share one `.so`.

### State and Scheduling Semantics

For each batch, only `[0,num_accepted_tokens[b])` is processed in token order. Each token executes `state = state * decay + U K^T` for all heads; when `num_accepted_tokens[b]=0`, the checkpoint of that batch remains unchanged. The replay record and accepted counts are read-only.

The kernel splits the state rows by batch/head and selects 32, 64, or 128 row tasks based on the workload. The public AIC equivalent quota maps to the AIV launch grid, and the actual number of AIVs shrinks or saturates at `2 * block_num` based on the number of tasks. A dynamic-B binary covers all branches and does not allocate a GM workspace.

## Deterministic Computation

The current sample does not provide bitwise determinism guarantees; the precision test verifies results with numerical tolerance.

## Examples

```python
import torch
import torch_npu

from commit_recurrent_kda_replayssm.commit_recurrent_kda_replayssm import (
    commit_recurrent_kda_replayssm,
)

B, S, N, D = 16, 8, 6, 128
recurrent_state = torch.zeros(B, N, D, D, dtype=torch.float32).npu()
replay_u = torch.randn(B, S, N, D, dtype=torch.float16).npu()
replay_k = torch.randn(B, S, N, D, dtype=torch.float16).npu()
replay_decay = torch.rand(B, S, N, D, dtype=torch.float32).npu()
num_accepted_tokens = torch.full((B,), 4, dtype=torch.int32).npu()

commit_recurrent_kda_replayssm(
    recurrent_state,
    replay_u,
    replay_k,
    replay_decay,
    num_accepted_tokens,
    block_num=32,
)
```

## Precision Test

Run the standalone test in the repository root:

```bash
python -m pytest -q \
  test/attention/commit_recurrent_kda_replayssm/test_commit_recurrent_kda_replayssm.py
```

The test uses CPU FP32 recurrence as the golden and covers `B=1/7/16/32/256`, `N=1/6/32/96`, `S=1/4/8/16`, `num_accepted_tokens=0/1/S`, mixed accepted token counts, `block_num=8/24/28/32`, the dynamic graph API, and `torch.compile(fullgraph=True)` registration.
State is verified with numerical tolerance, and the replay record and accepted counts remain unchanged.

## Performance

The following results were collected on 2026-10-08 on the current Ascend NPU using CANN 9.2, CANNBot-DSL,
and msprof. The shape is `B=16, N=6, S=8, D=128`, and accepted is 4; each
core control configuration is warmed up 10 times and then sampled 30 consecutive times, and the table reports the minimum `Task Duration` as required.

| B | N | S | accepted tokens | `block_num` | Actual AIVs | Minimum Task Duration (us) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 6 | 8 | 4 | 32 | 64 | 7.087 |
| 16 | 6 | 8 | 4 | 28 | 56 | 7.639 |
| 16 | 6 | 8 | 4 | 24 | 48 | 8.122 |
| 16 | 6 | 8 | 4 | 8 | 16 | 16.955 |
