# gather_v2

## Applicable Products

- Ascend 950PR&950DT series products: Supported.

## Description

`gather_v2` retrieves elements of `x` along the specified `axis` by `indices`, supporting the batch dimension, negative axes, and optional negative indexes. The implementation resides in [`gather_v2.py`](gather_v2.py). After normalizing `axis` and `batch_dims`, the output shape is `x.shape[:axis] + indices.shape[batch_dims:] + x.shape[axis + 1:]`, and the output dtype and device are the same as `x`.

Let the index axis length be `A`. By default, index validity is judged by `[0, A)`; after `negative_index_support` is enabled, negative indexes are added by `A` once. Positions that are still out of bounds after normalization output zero, and an empty index axis also outputs zero. Data is moved through integer views of the same bit width, preserving NaN payloads, negative zero, and complex bit patterns; inputs are not modified in place, and only forward computation is supported.

## Prototype

```python
gather_v2(
    x: torch.Tensor,
    indices: torch.Tensor,
    axis: int,
    *,
    batch_dims: int = 0,
    negative_index_support: bool = False,
    core_num: int | None = None,
    thread_num: int | None = None,
) -> torch.Tensor
```

`x` has at least one dimension and supports float16, bfloat16, float32, float64, int8, uint8, int16, uint16, int32, int64, bool, and complex64. `indices` supports int32/int64 and can be a scalar; both inputs must be contiguous and reside on the same NPU, and `x.requires_grad` must be `False`.

The range of `axis` is `[-x.ndim, x.ndim)`. `batch_dims` allows negative values and is normalized by `indices.ndim`; after normalization, it must satisfy `0 <= batch_dims <= min(axis, indices.ndim)`, and the shapes of the first `batch_dims` dimensions of both inputs must be the same. `core_num` is the optional upper limit of the Vector Core count. `thread_num` is the optional SIMT thread count per core, supporting 32, 64, 128, 256, 512, 1024, and 2048, with 2048 launched as 1024; the entry selects it by default.

## Testing

Configure the CANN environment and enter a Python environment with PyTorch, torch_npu, cannbotdsl, and pytest installed, and then execute from the repository root directory:

```bash
python -m pytest -q test/vector/gather_v2/test_gather_v2.py
```

By default, 15 NPU test cases and 5 host validations execute. NPU test cases include 10 functional and performance cases of specified specifications, plus 5 boundary scenario tests covering batch negative indexes, empty gather axes, 64-bit special bit patterns, DMA cache reuse and eviction, short-byte row tail blocks, and extreme-value indexes. Device tests are skipped when the NPU is unavailable. To run only cases of specified specifications or host-side tests, execute:

```bash
python -m pytest -q test/vector/gather_v2/test_gather_v2.py -k test_functional_precision_case
python -m pytest -q test/vector/gather_v2/test_gather_v2.py -m "not npu"
```

Inputs and CPU reference results are generated in memory with fixed random seeds, and neither inputs nor reference arrays are saved. After functional validation passes, cases of specified specifications warm up once and collect device durations twice, with results written to the pytest temporary directory by default; you can use `CANNBOT_CASE_RESULTS` to specify the output directory of the current run. Running the test script directly also executes all tests and additionally summarizes `performance.csv`.

## Performance

The following are the paired results collected on 2026-10-14 under Ascend 950DT, Python 3.12, and the same CANN environment. Ascend C and DSL use the same inputs; durations are the minimum device-side Task Duration and exclude compilation, host calls, and input movement overheads. The Ascend C kernel mode collects 31 samples, the ACLNN mode collects 30 samples; DSL collects 30 samples per case. All DSL cases pass independent CPU reference validation.

`dsl/ascendc = DSL duration / Ascend C duration`, and a value smaller than 1 indicates that DSL is faster.

| Case | Ascend C (μs) | DSL (μs) | dsl/ascendc |
|:---|--:|--:|--:|
| `gather_v2_0307` | 1.834 | 1.466 | 0.7993 |
| `gather_v2_0016` | 17.978 | 13.964 | 0.7767 |
| `gather_v2_0052` | 1.544 | 1.422 | 0.9210 |
| `gather_v2_0343` | 68.647 | 67.843 | 0.9883 |
| `gather_v2_0003` | 1.416 | 1.285 | 0.9075 |
| `gather_v2_test_case_0` | 2.660 | 2.462 | 0.9256 |
| `gather_v2_test_case_1` | 1.974 | 1.006 | 0.5096 |
| `gather_v2_test_case_2` | 1.709 | 1.024 | 0.5992 |
| `gather_v2_test_case_3` | 1.992 | 1.074 | 0.5392 |
| `gather_v2_test_case_4` | 1.968 | 1.278 | 0.6494 |

The first 5 Ascend C baselines use `ops-nn` kernels, and the last 5 use the CANN ACLNN API; ACLNN values are still device operator durations. Out-of-bounds indexes output zero according to the rules of this operator.

This table uses paired inputs and the preceding sampling method. The test script regenerates inputs and uses 2 samples, so its standalone measurement results cannot be directly combined with the Ascend C durations in the table to compute ratios.
