# block_attn_res_update_rms_norm

## Applicable Products

- Ascend 950PR&950DT series products: Supported.

## Description

`block_attn_res_update_rms_norm` implements the fused computation of Block Attention Residual Update and RMSNorm based on CANNBot-DSL, and the implementation resides in [block_attn_res_update_rms_norm.py](block_attn_res_update_rms_norm.py).

The operator first adds the layer increment `delta` to the current residual block `partial_block`, then computes the score of the current block based on `pseudo_query`, and merges it with the online-softmax accumulated result of the existing block to obtain `h`. Finally, the operator performs RMSNorm on `h` along the hidden dimension, multiplies the result by the scaling weight `gamma`, and returns `y`.

Only `partial_block` is updated in place; other inputs such as `numerator`, `logit_max`, and `exp_sum` are not modified. The intermediate result `h` stays on-chip and is not written back to the device memory separately.

### Computation Process

The following computation is performed independently for each token, with both `sum` and `mean` reduced along the hidden dimension `D`:

```text
p = partial_block + float32(delta)
score = sum(p * pseudo_query) / sqrt(mean(p * p) + score_eps)
m = max(logit_max, score)
a = exp(logit_max - m)
b = exp(score - m)
inv_denom = 1 / (exp_sum * a + b)
alpha = a * inv_denom
beta = b * inv_denom
h = bfloat16(numerator * alpha + p * beta)
rstd = 1 / sqrt(mean(float32(h) ** 2) + norm_eps)
y = bfloat16(float32(h) * rstd * float32(gamma))
```

The preceding formulas describe the mathematical computation process, and intermediate computations use FP32 except for the explicit BF16 conversions. `partial_block` is updated to `p`. RMSNorm uses `h` that has already been rounded to BF16, not the FP32 weighted sum before rounding.

`numerator` is the weighted accumulated numerator of the existing block, not the normalized mean; it represents the online-softmax state of the existing block together with `logit_max` and `exp_sum`. `score_eps` is used for RMS normalization when computing block scores, and `norm_eps` is used for the RMSNorm of the output `h`; the two are independent of each other.

## Prototype

```python
def block_attn_res_update_rms_norm(
    partial_block: torch.Tensor,
    delta: torch.Tensor,
    pseudo_query: torch.Tensor,
    numerator: torch.Tensor,
    logit_max: torch.Tensor,
    exp_sum: torch.Tensor,
    gamma: torch.Tensor,
    score_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    ...
```

## Parameters

`T` is the token count, and `D` is the hidden dimension size, currently fixed at `7168`.

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|:---|
| `partial_block` | Tensor | Required | The current residual block; `delta` is added in place, and the update result is stored in FP32. | float32 | `[T, D]` |
| `delta` | Tensor | Required | The increment accumulated by this layer into the current residual block. | bfloat16 | `[T, D]` |
| `pseudo_query` | Tensor | Required | The query vector used to compute the score of the current block, shared by all tokens. | float32 | `[D]` |
| `numerator` | Tensor | Required | The weighted numerator accumulated by the existing block with `logit_max` as the baseline, read-only. | float32 | `[T, D]` |
| `logit_max` | Tensor | Required | The maximum of the existing block scores of each token, read-only. | float32 | `[T]` |
| `exp_sum` | Tensor | Required | The exponent sum accumulated by the existing block of each token with `logit_max` as the baseline, read-only. | float32 | `[T]` |
| `gamma` | Tensor | Required | The scaling weight of the output RMSNorm, passed by the caller, for example, the learnable weight of the corresponding RMSNorm layer in the network. | bfloat16 | `[D]` |
| `score_eps` | float | Optional | The numerical stability term when computing block scores, default `1e-6`. | - | - |
| `norm_eps` | float | Optional | The numerical stability term of the output RMSNorm, default `1e-6`. | - | - |

## Return Value

| Parameter | Type | Description | Data Type | Dimension (shape) |
|:---|:---|:---|:---|:---|
| `y` | Tensor | RMSNorm output, located on the device of the inputs. | bfloat16 | `[T, D]` |

The function returns only `y`, not `h` or `rstd`. The updated residual block is obtained through the original input `partial_block`.

## Constraints

- `T >= 0` and `D = 7168`; `T` is not limited to the values listed in precision tests.
- All input tensors must be contiguous, reside on the same NPU, and satisfy the shapes and dtypes in the parameter table.
- `delta` and `gamma` support only bfloat16, and FP16/FP32 inputs are not converted automatically.
- `score_eps` and `norm_eps` must be finite positive numbers.
- When `T = 0`, a BF16 empty tensor of `[0, 7168]` is returned and the device kernel is not launched.
- The caller should avoid storage aliasing between input tensors; during repeated calls, `partial_block` continues accumulating on top of the previous update.

## Deterministic Computation

The current sample does not provide bit-wise determinism guarantees, and existing precision tests validate with numerical tolerance.

## Examples

Install dependencies and load the CANN environment as described in [Environment Preparation](../../../docs/zh/guide/getting-started/environment.md) first. The current mainline uses the OpKit export API, so you also need to install the OpKit that matches CANNBot-DSL. After starting Python in the repository root directory, execute the following code to call the API in the sample source code:

```python
import torch
import torch_npu

from samples.vector.block_attn_res_update_rms_norm.block_attn_res_update_rms_norm import (
    block_attn_res_update_rms_norm,
)

T, D = 32, 7168
device = "npu:0"
partial_block = torch.randn(T, D, device=device, dtype=torch.float32)
delta = torch.randn(T, D, device=device, dtype=torch.bfloat16)
pseudo_query = torch.randn(D, device=device, dtype=torch.float32)
numerator = torch.randn(T, D, device=device, dtype=torch.float32)
logit_max = torch.zeros(T, device=device, dtype=torch.float32)
exp_sum = torch.ones(T, device=device, dtype=torch.float32)
gamma = torch.ones(D, device=device, dtype=torch.bfloat16)

y = block_attn_res_update_rms_norm(
    partial_block, delta, pseudo_query, numerator,
    logit_max, exp_sum, gamma,
    score_eps=1e-6, norm_eps=1e-6,
)
torch.npu.synchronize()
# y is the RMSNorm output, and partial_block has been updated in place.
```

## Precision Testing

Run the [test script](../../../test/vector/block_attn_res_update_rms_norm/test_block_attn_res_update_rms_norm.py) in the repository root directory:

```bash
DEVICE_ID=0 python3 -m pytest \
    test/vector/block_attn_res_update_rms_norm/test_block_attn_res_update_rms_norm.py -v -s
```

Precision tests fix `D = 7168` and cover `T = 1, 2, 4, 8, 32, 64, 254, 512` respectively. The `T = 1` test case also checks the empty input `T = 0`, dynamic length `T = 3`, and validation of illegal `D` and `delta` data types.

Tests use the built-in Torch / NumPy CPU golden. The Update part aligns with the computation order of the AscendC companion `spec.py`, and then performs FP32 RMSNorm on `h` rounded to BF16; it also validates the updated `partial_block` and the final output `y`.

The precision criterion is `np.isclose(rtol=0.001, atol=0)`, with the proportion of non-conforming elements not exceeding `0.001`, and non-finite values judged as failures; it also checks the output shape/dtype/device and that read-only inputs remain unchanged.

## Performance

The following are the on-board measurement results of 2026-09-20:

- Environment: Ascend 950PR&950DT series products (64 Vector cores), CANN 9.2.0, CANNBot-DSL, PyTorch / torch_npu 2.10.
- Execution method: uses the native binary exported by this implementation, with fixed `D = 7168`, BF16 `delta/gamma`, and both epsilons of `1e-6`.
- Each shape is measured for 3 rounds, with 50 warmups and 200 samples per round, 600 valid samples in total. Input buffers are reused and L2 is not cleared; `partial_block` is restored before each call.
- The metric is the device kernel `TaskDuration` collected by msprof, in microseconds; it excludes warm-up, input restoration, precision validation, or Host call overheads and does not represent end-to-end latency.

| T | p10 (μs) | p50 (μs) | p90 (μs) |
|---:|---:|---:|---:|
| 1 | 3.037 | 3.129 | 3.194 |
| 2 | 3.179 | 3.223 | 3.294 |
| 4 | 3.702 | 3.767 | 3.848 |
| 8 | 3.783 | 3.859 | 3.961 |
| 32 | 4.151 | 4.431 | 4.690 |
| 64 | 4.932 | 5.303 | 5.763 |
| 254 | 8.951 | 9.328 | 9.812 |
| 512 | 14.306 | 14.712 | 15.269 |
