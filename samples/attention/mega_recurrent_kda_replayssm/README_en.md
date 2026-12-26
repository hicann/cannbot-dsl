# mega_recurrent_kda_replayssm

Dependency version: CANNBot-DSL 0.8.0.

## Applicable Products

- Ascend 950PR&950DT series products.
- TP4, TP8, and TP16; the model batch is 1 to 32, with `S=8`, `H=7168`, and a head dimension of 128.
- AIC core counts: 8, 16, 24, 28, and 32 are supported; the operator checks both the physical AIC/AIV core counts and the valid quota of the current stream, and selects the maximum supported core count within the safe range; at least 8 AICs and 16 AIVs are required.

## Description

`mega_recurrent_kda_replayssm` executes ReplaySSM verify and fuses QKV, decay, beta,
output-gate projections, causal Conv1D + SiLU, recurrent KDA, RMSNorm, output
gating, and the output projection into one mixed AIC/AIV kernel call. The implementation resides in
[`mega_recurrent_kda_replayssm.py`](mega_recurrent_kda_replayssm.py).

The operator reads the FP32 checkpoint `recurrent_state`, computes all 8 candidate tokens,
and writes the replay record required by Commit:

- `replay_u`: FP16 `[B, 8, N, 128]`;
- `replay_k`: FP16 `[B, 8, N, 128]`;
- `replay_decay`: FP32 `[B, 8, N, 128]`.

The operator does not modify `recurrent_state`. Conv1D uses independent `conv_state_indices` and
`conv_num_accepted_tokens`, and updates `conv_state` in place.

All implementations reside in the same operator file, the public API contains 21 parameters, and the core count is determined by the device quota. One compiled callable covers TP4/8/16 and 8/16/24/28/32 AICs; the module also provides native binary registration and `torch.compile` graph mode registration.

### TP and Batch Correspondence

`N=96/TP`, `D=128`, and `P=N*D`. The actual input is `[B,8,7168]`, where `B=model_batch*TP`. The model batch and the first dimension B of the operator input have different meanings:

| TP | N | P | Model Batch | Operator B |
|---:|---:|---:|:---|:---|
| 4 | 24 | 3072 | 1 to 32 | 4, 8, …, 128 |
| 8 | 12 | 1536 | 1 to 32 | 8, 16, …, 256 |
| 16 | 6 | 768 | 1 to 32 | 16, 32, …, 512 |

`rms_norm_eps` controls the output RMSNorm and is passed as a runtime FP32 scalar; Q/K normalization uses `1e-6` by default.

### Computation Process

The operator executes in the following order:

1. Projects hidden states into Q/K/V, decay, beta, and the output gate.
2. Performs causal Conv1D and SiLU on Q/K/V, and normalizes Q/K.
3. Computes 8 candidate tokens from `recurrent_state` and writes the U/K/decay replay record.
4. Performs RMSNorm, sigmoid gating, and the output projection on the KDA output.

## Prototype

```python
mega_recurrent_kda_replayssm(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5) -> torch.Tensor
```

The module path is `mega_recurrent_kda_replayssm.mega_recurrent_kda_replayssm`.
Except for `rms_norm_eps`, all other parameters are required.
Eager mode directly calls the preceding Python function; graph mode still calls the same function, and Dynamo replaces it with
`torch.ops.cannbotdsl_mega_recurrent_kda_replayssm.mega_recurrent_kda_replayssm`.
The native binary registration name is `mega_recurrent_kda_replayssm`.

## Parameters

The input layout is fixed to BSH. B, N, and P in the following table are determined by the preceding TP correspondence, with `S=8`, `H=7168`, and `D=128`.

| Parameter | Type | Optional/Required | Description | Data Type/Storage | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `hidden_states` | Tensor | Required | Input hidden states. | bfloat16 / ND | `[B, S, H]` |
| `qkv_projection_weight` | Tensor | Required | Q/K/V projection, with the output order Q, K, V. | bfloat16 / NZ | `[3*P, H]` |
| `decay_projection_a_weight` | Tensor | Required | First-level projection of decay. | bfloat16 / NZ | `[D, H]` |
| `decay_projection_b_weight` | Tensor | Required | Second-level projection of decay. | bfloat16 / NZ | `[P, D]` |
| `beta_projection_weight` | Tensor | Required | beta projection of each head. | bfloat16 / NZ | `[N, H]` |
| `output_gate_projection_weight` | Tensor | Required | output-gate projection. | bfloat16 / NZ | `[P, H]` |
| `output_norm_weight` | Tensor | Required | RMSNorm weight shared by all heads. | float32 / ND | `[D]` |
| `output_projection_weight` | Tensor | Required | Output projection. | bfloat16 / NZ | `[H, P]` |
| `conv1d_weight` | Tensor | Required | Conv1D weight of Q/K/V; the first shape is recommended. | bfloat16 / ND | `[3, N, 4, D]`; compatible with `[4, 3*P]` and `[3, 4, D]` |
| `conv_state` | Tensor | Required | Conv state pool, updated in place. | bfloat16 / ND | `[C, L, 3*P]` |
| `recurrent_state` | Tensor | Required | Read-only checkpoint used by Verify. | float32 / ND | `[B, N, D, D]` |
| `replay_u` | Tensor | Required | U replay record output. | float16 / ND | `[B, S, N, D]` |
| `replay_k` | Tensor | Required | K replay record output. | float16 / ND | `[B, S, N, D]` |
| `replay_decay` | Tensor | Required | decay replay record output. | float32 / ND | `[B, S, N, D]` |
| `conv_state_indices` | Tensor | Required | Conv state slot of each batch. | int32 / ND | `[B]` |
| `conv_num_accepted_tokens` | Tensor | Required | accepted count that selects the Conv history start point. | int32 / ND | `[B]` |
| `A_log` | Tensor | Required | log decay parameter of each head. | float32 / ND | `[N]` |
| `dt_bias` | Tensor | Required | decay bias of each head and each channel. | float32 / ND | `[N, D]` |
| `scale` | float | Required | Finite query scale. | float32 | - |
| `lower_bound` | float | Required | decay gate lower bound, within the range `[-5, 0]`. | float32 | - |
| `rms_norm_eps` | float | Optional | Finite RMSNorm epsilon greater than zero, with the default value `1e-5`. | float32 | - |

## Return Value

Returns a contiguous BF16 tensor with shape `[B,S,H]`, located on the device of the inputs. `conv_state`, `replay_u`, `replay_k`, and `replay_decay` are also updated in place, and `recurrent_state` remains unchanged.

## Constraints

- `TP` is 4, 8, or 16, `B / TP` is an integer from 1 to 32, and `N = 96 / TP`. `S = 8`, `H = 7168`, and `D = 128` are fixed.
- All tensors must be contiguous and reside on the same NPU.
- The six projection weights must use `FRACTAL_NZ`, with the logical shape keeping output channels first.
  Allocation-root tensors must be passed, and views cannot be passed; call
  `.detach()` on `torch.nn.Parameter` first.
- The beta weight must perform the NZ conversion on the complete logical `[N,H]` allocation root, preserving physical padding.
- `conv1d_weight` and `output_norm_weight` use ND. Compatible Conv layouts are converted at each call, and preparing `[3,N,4,D]` in advance is recommended.
- `conv_state` requires `L >= S + 2`. Each element of `conv_state_indices` must be within
  `[0, C)`, and non-zero slots in the same call cannot repeat.
- Each element of `conv_num_accepted_tokens` must be within `[0, 8]`.
- `scale`, `lower_bound`, and `rms_norm_eps` are all passed as runtime FP32 scalars;
  modifying these values does not trigger recompilation. `scale` must be finite, `lower_bound` must be within
  `[-5,0]`, and `rms_norm_eps` must be finite and greater than zero.
- The operator computes all 8 proposal tokens and overwrites the complete replay record; the accepted results are consumed by the subsequent Commit API, and the verify output is not truncated.
- The operator automatically reads the valid AIC quota of the current stream and selects the maximum supported value (8/16/24/28/32) that does not exceed the quota; when the quota is below 8, execution is rejected.
- Indexes and accepted values are not copied back to the host for validation, and callers must satisfy the preceding ranges.
- Each device keeps one compiled callable, and switching TP, batch, or quota does not trigger recompilation. Workspaces are cached by device, batch, and head count, and overlapping calls must be serialized by the caller.

### State Semantics

The Conv index range is `[0,C)`. Slot 0 is a non-writable empty slot, corresponding to zero Conv output; non-zero indexes in the same
call cannot repeat. The history start point is
`max(conv_num_accepted_tokens[b]-1,0)`, requiring `L>=10` and the start point plus 3 not exceeding L.
The selected history of the last two rows of a non-empty slot is written to `[0:2]`, and the raw QKV projection of this round is written to `[2:10]`.

`recurrent_state[b]` is the read-only FP32 checkpoint of batch `b`. Verify computes all 8 candidate tokens from the
checkpoint but does not commit the state in place. The FP16 U, FP16 normalized K, and FP32 post-activation decay of each token are written to `replay_u`,
`replay_k`, and `replay_decay` respectively, and are committed by the independent
[`commit_recurrent_kda_replayssm`](../commit_recurrent_kda_replayssm/README_en.md)
according to the accepted prefix.

### Workspace

The 7 BF16 regions of the GM workspace have widths of
`(P,P,P,P,P,ceil_div(N,16)*16,128)`, plus an FP32 `[128,128]` norm scratch.
Replay U/K/decay are independent outputs provided by the caller and are not part of the workspace.

## Deterministic Computation

The current sample does not provide bit-wise determinism guarantees, and precision tests validate with numerical tolerance.

## Examples

When executing in the repository root directory, set `PYTHONPATH=samples/attention`, or add `samples/attention` to the Python module search path. Prepare the following variables according to the parameter table, convert the six projection weights to NZ at initialization, and reuse them directly afterwards:

```python
import torch
import torch_npu

from mega_recurrent_kda_replayssm.mega_recurrent_kda_replayssm import mega_recurrent_kda_replayssm


def to_nz(weight):
    value = weight.detach().to(device="npu", dtype=torch.bfloat16).contiguous()
    return torch_npu.npu_format_cast(value, torch_npu.Format.FRACTAL_NZ)


qkv_weight = to_nz(qkv_weight)
decay_a_weight = to_nz(decay_a_weight)
decay_b_weight = to_nz(decay_b_weight)
beta_weight = to_nz(beta_weight)
output_gate_weight = to_nz(output_gate_weight)
output_projection_weight = to_nz(output_projection_weight)

out = mega_recurrent_kda_replayssm(hidden_states, qkv_weight, decay_a_weight, decay_b_weight, beta_weight,
    output_gate_weight, output_norm_weight, output_projection_weight, conv1d_weight, conv_state, recurrent_state,
    replay_u, replay_k, replay_decay, conv_state_indices, conv_num_accepted_tokens,
    A_log, dt_bias, 128**-0.5, -5.0, 1e-5)
```

## Compilation and Precision Testing

A usable CANN, CANNBot-DSL, PyTorch, and torch_npu environment is required. Run the following commands in the repository root directory:

```bash
PYTHONPATH=samples/attention python -c 'from mega_recurrent_kda_replayssm.mega_recurrent_kda_replayssm import export_mega_recurrent_kda_replayssm; export_mega_recurrent_kda_replayssm()'
python -m pytest -q test/attention/mega_recurrent_kda_replayssm/test_mega_recurrent_kda_replayssm.py -m npu
```

The test script inlines an independent CPU golden as the reference for NPU outputs and states, without depending on the test files of other operators. It covers TP4/8/16, the 8/16/24/28/32 quotas supported by the current hardware and stream, short batches, tail blocks, and repeated calls. Before switching streams, explicitly wait for the initialization of inputs and reference states to complete. The numerical tolerance is `atol=rtol=0.005`, and immutable slots use zero tolerance.

ReplaySSM checks Conv, U/K/decay, checkpoint invariance, and the Commit state of accepted 0 to 8.

## Performance

The test device is Ascend 950PR&950DT series products, with CANN 9.2.0-beta.2.

Performance tests cover TP4/8/16 × model batch 1/8/16/32 × 8/16/24/32 AICs, with 48 representative points in total, and all precision checks pass. The core count in the table is the AIC count, and the corresponding AIV quota is twice that; the 32 AIC column uses 32 AICs / 64 AIVs.

The following table lists the mean device durations of representative points in μs. Each point collects 20 samples, with the initial state restored and 224 MiB L2 evicted each time; state restoration, L2 clearing, and collection export are excluded from device durations.

| TP | Model Batch | Operator Batch | 8 AIC avg μs | 16 AIC avg μs | 24 AIC avg μs | 32 AIC avg μs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 4 | 259.710 | 166.754 | 173.526 | 127.117 |
| 4 | 8 | 32 | 1056.668 | 567.641 | 454.515 | 324.819 |
| 4 | 16 | 64 | 2048.092 | 1052.527 | 805.304 | 508.952 |
| 4 | 32 | 128 | 4030.142 | 2039.602 | 1489.796 | 961.111 |
| 8 | 1 | 8 | 194.294 | 129.681 | 123.526 | 96.394 |
| 8 | 8 | 64 | 1050.179 | 563.454 | 422.861 | 281.624 |
| 8 | 16 | 128 | 2040.717 | 1068.667 | 777.891 | 496.500 |
| 8 | 32 | 256 | 4040.991 | 2054.159 | 1426.657 | 951.494 |
| 16 | 1 | 16 | 163.504 | 119.357 | 83.624 | 73.583 |
| 16 | 8 | 128 | 984.716 | 491.637 | 362.898 | 278.304 |
| 16 | 16 | 256 | 1938.819 | 938.666 | 668.475 | 501.879 |
| 16 | 32 | 512 | 3861.376 | 1851.845 | 1274.259 | 941.099 |

The table counts only the Verify mixed kernel; the execution cost of the subsequent Replay Commit is counted separately.
