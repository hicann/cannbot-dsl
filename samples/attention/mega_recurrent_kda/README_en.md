# mega_recurrent_kda

Dependency version: CANNBot-DSL 0.8.0.

## Applicable Products

- Ascend 950PR&950DT series products
- TP4, TP8, and TP16; the model batch is 1~32, with `S=8`, `H=7168`, and a head dimension of 128
- Supported AIC quotas are 8, 16, 24, 28, and 32, and the corresponding AIV quota is at least twice the AIC quota

## Description

`mega_recurrent_kda` fuses QKV, decay, beta, and output-gate projections, causal Conv1D + SiLU, Q/K normalization, recurrent KDA, RMSNorm, output gating, and the output projection into a single mixed AIC/AIV kernel call.

The entire implementation is in [`mega_recurrent_kda.py`](mega_recurrent_kda.py). The public API contains 20 parameters, and the core count is determined by the device quota. The operator reads the effective AIC quota of the current stream on the input device and launches at most 32 when the quota exceeds 32; the truncated quota must belong to the preceding supported set, and the AIV quota must also satisfy the requirement.

### Mapping Between TP and Batch

`N=96/TP`, `D=128`, and `P=N*D`. The actual input of this sample is `[B,8,7168]`, where `B=model_batch*TP`. The model batch and the first dimension B of the operator input have different meanings:

| TP | N | P | Model batch | Operator B |
|---:|---:|---:|:---|:---|
| 4 | 24 | 3072 | 1~32 | 4, 8, ..., 128 |
| 8 | 12 | 1536 | 1~32 | 8, 16, ..., 256 |
| 16 | 6 | 768 | 1~32 | 16, 32, ..., 512 |

`rms_norm_eps` controls the output RMSNorm and is passed as a runtime FP32 scalar; Q/K normalization always uses `1e-6`.

## Prototype

```python
mega_recurrent_kda(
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
    conv_state_indices: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5) -> torch.Tensor
```

The module path is `mega_recurrent_kda.mega_recurrent_kda`. All parameters are required except `rms_norm_eps`.

## Parameters

The input layout is fixed to BSH. In the following table, B, N, and P are determined by the preceding TP mapping, with `S=8`, `H=7168`, and `D=128`.

| Parameter | Type | Optional/Required | Description | Data Type/Storage | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `hidden_states` | Tensor | Required | Input hidden states. | bfloat16 / ND | `[B,S,H]` |
| `qkv_projection_weight` | Tensor | Required | Q/K/V projection, with the output channel order Q, K, and V. | bfloat16 / NZ | `[3*P,H]` |
| `decay_projection_a_weight` | Tensor | Required | First-stage decay projection. | bfloat16 / NZ | `[D,H]` |
| `decay_projection_b_weight` | Tensor | Required | Second-stage decay projection. | bfloat16 / NZ | `[P,D]` |
| `beta_projection_weight` | Tensor | Required | Beta projection per head. | bfloat16 / NZ | `[N,H]` |
| `output_gate_projection_weight` | Tensor | Required | output-gate projection. | bfloat16 / NZ | `[P,H]` |
| `output_norm_weight` | Tensor | Required | RMSNorm weight shared by all heads. | float32 / ND | `[D]` |
| `output_projection_weight` | Tensor | Required | Projects the gated head output back to the hidden dimension. | bfloat16 / NZ | `[H,P]` |
| `conv1d_weight` | Tensor | Required | Q/K/V Conv1D weight; the first shape is recommended. | bfloat16 / ND | `[3,N,4,D]`; compatible with `[4,3*P]` and `[3,4,D]` |
| `conv_state` | Tensor | Required | Conv state pool, updated in place. | bfloat16 / ND | `[C,L,3*P]` |
| `recurrent_state` | Tensor | Required | recurrent state pool, updated in place. | float32 / ND | `[R,N,D,D]` |
| `conv_state_indices` | Tensor | Required | Conv state slot of each batch. | int32 / ND | `[B]` |
| `ssm_state_indices` | Tensor | Required | recurrent state slot corresponding to batch-major tokens. | int32 / ND | `[B*S]` |
| `conv_num_accepted_tokens` | Tensor | Required | accepted count used to select the Conv history start. | int32 / ND | `[B]` |
| `num_accepted_tokens` | Tensor | Required | accepted count used to select the initial recurrent state. | int32 / ND | `[B]` |
| `A_log` | Tensor | Required | log decay parameter per head. | float32 / ND | `[N]` |
| `dt_bias` | Tensor | Required | decay bias per head and per channel. | float32 / ND | `[N,D]` |
| `scale` | float | Required | Finite query scale; the common value is `128 ** -0.5`. | float32 | - |
| `lower_bound` | float | Required | Lower bound of the decay gate, in the range `[-5,0]`. | float32 | - |
| `rms_norm_eps` | float | Optional | Output RMSNorm epsilon that is finite and greater than zero; the default value is `1e-5`. | float32 | - |

## Return Value

Returns a contiguous BF16 Tensor with the shape `[B,S,H]`, on the input device. `conv_state` and `recurrent_state` are updated in place at the same time.

## Constraints

- All Tensors must be contiguous and reside on the same NPU, and B must satisfy the range and divisibility constraints of the corresponding TP.
- The six projection weights use `FRACTAL_NZ`, and the logical shape keeps the output channel first. Pass allocation-root Tensors, not views; call `.detach()` on `torch.nn.Parameter` first.
- The beta weight converts the complete `[N,H]` allocation root to NZ, retaining physical padding.
- `conv1d_weight` and `output_norm_weight` remain ND. The compatible Conv layout is converted on every call, so preparing `[3,N,4,D]` in advance is recommended.
- `scale` is finite; `lower_bound` is in `[-5,0]`; `rms_norm_eps` is finite and greater than zero. All three scalars are passed as runtime FP32 values.
- All S proposal tokens are computed; the accepted counts select the initial history and state and do not truncate the output.
- The compiled callable is reused on one device. The workspace is cached by device and shape; calls sharing a workspace must be serialized by the caller.

### State Pool Semantics

The Conv index range is `[0,C)`. Slot 0 is a non-writable empty slot, corresponding to zero Conv output; non-zero indexes in the same call must not repeat. The history start is `max(conv_num_accepted_tokens[b]-1,0)`, requiring `L>=S+2` and the start plus 3 not exceeding L. For each non-empty slot, `[0:2]` stores the last two rows of the selected history, and `[2:S+2]` stores the current raw QKV; other rows and unselected slots remain unchanged.

The Recurrent index range is `[0,R)`, slot 0 is valid, and `R>=B*S`. The initial state comes from `ssm_state_indices[b*S+max(num_accepted_tokens[b]-1,0)]`; the new state of each token is written to `ssm_state_indices[b*S+t]`. Recurrent slots used by different batches must not overlap.

### Workspace

The GM workspace contains 7 BF16 regions, each with `B*S` rows and widths of `(P,P,P,P,P,16*ceil(N/16),128)`, plus an FP32 `[128,128]` norm scratch.

To handle three NZ weight layouts within the same compilation contract, storage descriptions of unused weight slots are retained internally; a complete TP sweep retains about 370 MiB of unused slot storage. The actual weights of the current TP are passed in directly and are not copied into these slots. Include this cache in the device memory budget.

## Examples

When running in the repository root, set `PYTHONPATH=samples/attention`, or add `samples/attention` to the Python module search path. The following variables are prepared in advance according to the parameter table, and the six projection weights are converted to NZ during initialization for direct reuse afterwards:

```python
import torch
import torch_npu

from mega_recurrent_kda.mega_recurrent_kda import mega_recurrent_kda


def to_nz(weight):
    value = weight.detach().to(device="npu", dtype=torch.bfloat16).contiguous()
    return torch_npu.npu_format_cast(value, torch_npu.Format.FRACTAL_NZ)


qkv_weight = to_nz(qkv_weight)
decay_a_weight = to_nz(decay_a_weight)
decay_b_weight = to_nz(decay_b_weight)
beta_weight = to_nz(beta_weight)
output_gate_weight = to_nz(output_gate_weight)
output_projection_weight = to_nz(output_projection_weight)

out = mega_recurrent_kda(hidden_states, qkv_weight, decay_a_weight, decay_b_weight, beta_weight,
    output_gate_weight, output_norm_weight, output_projection_weight, conv1d_weight, conv_state, recurrent_state,
    conv_state_indices, ssm_state_indices, conv_num_accepted_tokens, num_accepted_tokens,
    A_log, dt_bias, 128**-0.5, -5.0, 1e-5)
```

To specify an effective core quota, set the current stream by the caller and then call the same entry; the operator API remains unchanged:

```python
stream = torch.npu.Stream()
torch.npu.synchronize()
torch.npu.set_stream_limit(stream, cube_num=16, vector_num=32)
try:
    with torch.npu.stream(stream):
        out = mega_recurrent_kda(*arguments, 128**-0.5, -5.0, 1e-5)
        torch.npu.synchronize()
finally:
    torch.npu.synchronize()
    torch.npu.reset_stream_limit(stream)
```

In the example, `arguments` represents the first 17 Tensor parameters. Ensure that inputs are ready before switching the stream; wait for the computation to complete before reading the results.

## Compilation and Precision Test

A usable CANN, CANNBot-DSL, PyTorch, and torch_npu environment is required. Run the following in the repository root:

```bash
PYTHONPATH=samples/attention python -c 'from mega_recurrent_kda.mega_recurrent_kda import export_mega_recurrent_kda; export_mega_recurrent_kda()'
python -m pytest -q test/attention/mega_recurrent_kda/test_mega_recurrent_kda.py -m npu
```

The test script inlines a standalone CPU golden as the reference for NPU outputs and states, and does not depend on test files of other operators. Coverage includes TP4/8/16, the 8/16/24/28/32 quotas supported by the current hardware and stream, short batches, tail blocks, and repeated calls. Explicitly wait for input and reference state initialization before switching the stream. The numerical tolerance is `atol=rtol=0.005`, and immutable slots use zero tolerance.

Snapshot checks cover the FP32 state snapshots of all 8 tokens and the complete Conv state pool, including the regression case with TP8 model batch 25.

## Performance

The test device is Ascend 950PR&950DT series products with CANN 9.2.0-beta.2.

The performance test covers TP4/8/16 × model batch 1/8/16/32 × 8/16/24/32 AIC, 48 representative points in total, with all precision checks passing. The core count in the table is the AIC count, and the corresponding AIV quota is twice that; the 32 AIC column uses 32 AIC / 64 AIV.

The following table lists the average device latency of representative points in μs. Each point collects 20 samples, and each sample restores the initial state and evicts 224 MiB of L2; state restoration, L2 clearing, and collection export are not counted in the device latency.

| TP | Model batch | Operator batch | 8 AIC avg μs | 16 AIC avg μs | 24 AIC avg μs | 32 AIC avg μs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 4 | 269.818 | 180.236 | 186.214 | 141.687 |
| 4 | 8 | 32 | 1037.511 | 567.784 | 476.270 | 380.544 |
| 4 | 16 | 64 | 2009.339 | 1055.065 | 842.428 | 636.223 |
| 4 | 32 | 128 | 3963.959 | 2041.346 | 1550.625 | 1236.537 |
| 8 | 1 | 8 | 194.358 | 133.502 | 131.743 | 104.715 |
| 8 | 8 | 64 | 1035.579 | 563.970 | 438.012 | 336.539 |
| 8 | 16 | 128 | 2000.528 | 1059.746 | 808.080 | 596.761 |
| 8 | 32 | 256 | 3972.262 | 2045.795 | 1498.241 | 1176.206 |
| 16 | 1 | 16 | 208.798 | 160.513 | 148.304 | 75.407 |
| 16 | 8 | 128 | 1039.502 | 568.232 | 440.519 | 321.586 |
| 16 | 16 | 256 | 2053.105 | 1065.384 | 819.283 | 599.755 |
| 16 | 32 | 512 | 4096.337 | 2101.541 | 1560.862 | 1168.986 |
