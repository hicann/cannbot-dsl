# scatter_elements

## Applicable Products

- Ascend 950PR&950DT series products: Supported.

## Description

`scatter_elements` writes `updates` into a copy of `data` along the specified `axis` according to `indices`. The implementation is located at [`scatter_elements.py`](scatter_elements.py). For a position `p` of `indices`, the target position consists of the non-index-axis coordinates of `p` and the index-axis coordinate `indices[p]`. `reduction="none"` replaces target values, and `"add"` and `"mul"` accumulate and multiply on the original values respectively. The output has the same shape, dtype, and device as `data`. Inputs are not modified in place, and only forward computation is supported.

Indexes must satisfy `0 <= indices[p] < data.shape[axis]`, and negative indexes are not normalized. The device kernel skips out-of-range values to avoid illegal memory access, but out-of-range values are not valid inputs. The replacement operation preserves the original bit patterns through integer views, including NaN payloads, negative zero, and complex values.

## Prototype

```python
scatter_elements(
    data: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor,
    axis: int,
    *,
    reduction: str = "none",
    core_num: int | None = None,
    deterministic: bool = False,
) -> torch.Tensor
```

The three inputs must be contiguous, on the same NPU, and have the same rank, with the rank range 1 to 8. The dtypes of `data` and `updates` are identical, and neither allows `requires_grad=True`. `indices` supports int32/int64. Each dimension must satisfy `indices.shape[d] <= updates.shape[d]`, and non-index axes must also satisfy `indices.shape[d] <= data.shape[d]`. The `axis` range is `[-data.ndim, data.ndim)`, and `core_num` is the optional Vector Core count upper limit.

`none` supports float16, bfloat16, float32, float64, int8, uint8, int16, int32, int64, bool, and complex64. `add` and `mul` support those types except float64 and complex64. Empty indexes return a copy of `data`.

When `deterministic=True`, duplicate targets are processed in the flattened order of `indices`, and the last write of the replacement operation takes effect. The default non-deterministic replacement does not guarantee the write order of duplicate targets, and the result should come from some valid update of that target. The summation order of float32 atomic adds may also differ from the CPU ordered reference.

## Testing

Configure the CANN environment and enter a Python environment with PyTorch, torch_npu, cannbotdsl, and pytest installed, then run from the repository root directory:

```bash
python -m pytest -q test/vector/scatter_elements/test_scatter_elements.py
```

By default, 10 NPU cases and 13 host checks run. NPU cases include 5 functional and performance cases of specified specifications, as well as 5 boundary scenario tests: raw bit pattern preservation, int64 high-digit addition and multiplication, float16 ordered multiplication, and float32 deterministic addition with axis=0. Device tests are skipped when the NPU is unavailable. To run only the specified specification cases or host-side tests, run:

```bash
python -m pytest -q test/vector/scatter_elements/test_scatter_elements.py -k test_functional_precision_case
python -m pytest -q test/vector/scatter_elements/test_scatter_elements.py -m "not npu"
```

Inputs and CPU reference results are generated in memory with fixed random seeds, and inputs or reference arrays are not saved. After the functional validation passes, the specified specification cases warm up once and collect the device time twice, with results written to the pytest temporary directory by default. You can use `CANNBOT_CASE_RESULTS` to specify the output directory of the current run. Running the test script directly also executes all tests and additionally summarizes `performance.csv`.

## Performance

The following are results collected in pairs on 2026-10-14 on Ascend 950DT, Python 3.12, and the same CANN environment. Ascend C and DSL use the same inputs. The times are the minimum device-side Task Duration, excluding compilation, host calls, and input movement. The Ascend C kernel mode collects 31 samples, the ACLNN mode collects 30 samples, and DSL collects 30 samples per case. All DSL cases pass independent CPU reference validation.

`dsl/ascendc = DSL time / Ascend C time`. A value less than 1 means DSL is faster.

| Case | Ascend C (μs) | DSL (μs) | dsl/ascendc |
|:---|--:|--:|--:|
| `scatter_elements_determ_none_008` | 3.980 | 2.780 | 0.6985 |
| `scatter_elements_none_027` | 5.662 | 4.474 | 0.7902 |
| `scatter_elements_add_014` | 4.580 | 3.544 | 0.7738 |
| `aclnnScatter_fp16_int64_nd_infnan_random_000016` | 5.276 | 4.052 | 0.7680 |
| `ScatterElements_int64_int32_ND_fuzz_000075` | 4.343 | 3.362 | 0.7741 |

The 5 Ascend C baselines all use `ops-nn` kernels, including the cases with `aclnnScatter` in their names. All indexes have been adjusted to valid ranges.

This table uses paired inputs and the preceding sampling method. The test script regenerates inputs and uses 2 samples. Its standalone measurement results cannot be directly combined with the Ascend C times in the table to compute ratios.
