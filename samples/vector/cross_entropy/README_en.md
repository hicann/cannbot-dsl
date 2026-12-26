# Cross Entropy loss / LSE

A row-wise cross entropy forward and explicit backward sample on Ascend 950PR&950DT series products (dav-3510), using CANNBot-DSL SIMD vector APIs.

```python
from samples.vector.cross_entropy.cross_entropy import (
    cross_entropy_forward,
    cross_entropy_backward,
)

loss, lse = cross_entropy_forward(logits, target)
dlogits = cross_entropy_backward(logits, target, grad_loss, lse)
# When the buffer can be reused, directly overwrite the passed logits
dlogits = cross_entropy_backward(logits, target, grad_loss, lse, inplace=True)
```

## API

```python
cross_entropy_forward(
    logits, target, *, ignore_index=-100, out=None, tile_size=16384, core_num=None
) -> (loss, lse)

cross_entropy_backward(
    logits, target, grad_loss, lse, *, ignore_index=-100,
    inplace=False, out=None, tile_size=16384, core_num=None
) -> dlogits
```

| Parameter | Shape / Type | Description |
| --- | --- | --- |
| `logits` | `[N,V]`, BF16, FP16, FP32 | Contiguous NPU tensor, with V in `[1, 2**31-1]` |
| `target` | `[N]`, INT32, INT64 | Index of the correct class or `ignore_index` |
| `loss` | `[N]`, FP32 | Cross entropy of each row |
| `lse` | `[N]`, FP32 | `log(sum(exp(logits)))` of each row, for backward use |
| `grad_loss` | `[N]`, FP32 | Row-wise upstream gradients provided by the caller, which can include supervision weights and normalization factors |
| `dlogits` | Same shape and type as logits | Gradient of logits |
| `out` (forward) | `(loss, lse)` | Optional, directly writes into the two caller buffers |
| `out` (backward) | Same shape and type as logits | Optional, can fully reuse logits in place; partial overlaps are rejected |
| `inplace` | bool | Defaults to false. When true, overwrites logits; mutually exclusive with the backward `out` |
| `tile_size` | Multiple of 64 in 64 to 16384 | Vocabulary blocking capacity. Automatically limited to 8192 for FP32 |
| `core_num` | Positive integer or None | Optional vector core upper limit, defaulting to the current device / stream quota |

All tensors are on the same device. Inputs can be contiguous views with non-zero storage offsets. N can be zero.
Calls use the current device stream. Inputs must be detached, and the backward is executed explicitly by the caller.

## Computation and Storage

The forward scans the vocabulary of each row in blocks and maintains the online maximum and exponential sum in FP32. When the maximum of a new block changes, the existing exponential sum is first scaled by `exp(old_max-new_max)` and then merged with the current block. Blocks that are all `-inf` contribute zero to the exponential sum. Double buffering moves in the next vocabulary block in advance, and each row is computed independently. The forward writes out the FP32 LSE and `(maximum-logits[target])+log(total)` separately. In loss, the common offset of logits is eliminated first, and then the log normalization term is added.

The backward reads the passed FP32 LSE and performs FP32 computation by `(exp(logits-LSE)-one_hot(target))*grad_loss`, rounding to the output type on the last pass. It can directly overwrite the in-place logits. The loss and gradient of ignored labels are zero, even when the upstream gradient of that row is NaN, and the LSE is still computed as usual. The loss and gradient of out-of-range, non-ignored labels output NaN.

The forward allocates only two FP32 `[N]` outputs and does not generate the complete `[N,V]` log_prob or probability. Device intermediate values are kept in fixed-capacity UB / registers. Taking `[512,155648]` BF16 as an example, the complete log_prob is 152 MiB, and the LSE is 2 KiB.

The operator receives logits, and the caller is responsible for their lifecycle. To avoid keeping logits across forward and backward, the outer layer saves hidden states, projection weights, labels, and the LSE, recomputes logits in backward, and then calls the explicit backward of this sample.

The current API applies to integer label scenarios without class weights, label smoothing, or z-loss. It outputs row-wise loss, and the caller completes sum / mean and vocabulary parallelism communication. This sample uses independent Python functions, and autograd and `torch.compile` registration are integration work of the caller.

## Testing

First install CANN, CANNBot-DSL, PyTorch, and TorchNPU by following [environment preparation](../../../docs/zh/guide/getting-started/environment.md). Run in the repository root directory

```bash
python3 -m pytest test/vector/cross_entropy/test_cross_entropy.py -x -q
python3 test/vector/cross_entropy/benchmark_cross_entropy.py \
    --rows 128 512 --vocab 155648 --output /tmp/cross_entropy_perf.json
# Only CPU PyTorch and NumPy are needed to generate the shareable binary golden
python3 test/vector/cross_entropy/generate_golden.py /tmp/cross_entropy_golden
# Add the complete large-vocabulary case of BF16
python3 test/vector/cross_entropy/generate_golden.py /tmp/cross_entropy_golden_large \
    --large-rows 128 512
```

Accuracy tests use a CPU FP64 golden with fixed seed=42. Coverage includes three float types, two label types, empty batches, a single class, non-full-block vocabularies, large vocabularies, ignored / out-of-range labels, FP32 upstream gradients, offset LSEs, contiguous output views, in-place backward, and illegal buffer rejection. The loss / LSE tolerance is an absolute error of `1e-4`, and gradient tolerances are described in the tests.

The golden generator outputs raw inputs, row-wise loss / LSE, FP32 upstream gradients, and dlogits, and records shapes, dtypes, and SHA256 in `manifest.json`. All files are saved in little-endian row-major order, and BF16 uses 16-bit raw bit patterns. The backward reference reads the FP32 LSE written to disk, thereby verifying the actual contract of the explicit backward API.

The performance script must run on an idle device and records the median API latency of NPU events, including possible dispatch intervals. The old API also outputs the complete log_prob, and the output storage of the two APIs differs. The CE-only time does not include LM head, dHidden, or dWeight GEMM.
