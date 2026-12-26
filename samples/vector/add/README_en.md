# Add

## Applicable Products

- Ascend 950PR&950DT series products: Supported, implemented with SIMT

## Description

`add` adds two tensors with the same shape element by element, computes `y[i] = x1[i] + x2[i]`, and returns an independently allocated output. The implementation is located in [`add.py`](add.py).

Inputs must be non-empty contiguous tensors with identical shapes on the same NPU, and zero-dimensional tensors are supported. Broadcasting, non-contiguous layouts, empty tensors, in-place computation, `out`, `alpha`, and automatic differentiation are not supported.

| Input Type | Output Type |
| --- | --- |
| Both inputs are float32 | float32 |
| Both inputs are int32 | int32 |

The two inputs must have the same type, and type promotion is not performed. float32 uses single-precision floating-point addition; int32 uses 32-bit integer addition, with overflow wrapping around according to the bit width.

## Prototype

```python
add(x1, x2, *, core_num=None, thread_num=None)
```

`core_num` is the optional upper limit of Vector Core counts, selected by default according to the platform and workload. `thread_num` supports 32, 64, 128, 256, 512, and 1024, with a default of 1024.

## Implementation Description

All valid inputs uniformly use AddDmaKernel, executed as **GM → UB → SIMT addition → GM**, without switching kernels by element count.

Tiling selects the core count and tiles based on the platform core count, thread count, UB capacity, and workload of each core. Core intervals are allocated in 32-byte units,
and the last core and last block are cropped to the actual valid length. Three UB RingBuffers each use two slots, organizing prefetch, computation, moving out, and draining.
Scalars, inputs smaller than 32 bytes, and contiguous storage offset views all use the same copy flow.

## Examples

```python
import torch
import torch_npu
from samples.vector.add.add import add

x1 = torch.randn(2, 4, 128, dtype=torch.float32).npu()
x2 = torch.randn_like(x1)
y = add(x1, x2)
```

## Accuracy Testing

Install the [dependencies for operator accuracy tests](../../../docs/en/build/prepare_environment.md#dependencies-for-operator-accuracy-tests), then run the following command from the repository root.

```bash
python3 -m pytest test/vector/add/test_add.py -v
```

For more test cases, see the [`test/`](../../../test/README_en.md) directory.
