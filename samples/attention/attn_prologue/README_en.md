# attn_prologue

An MXFP8 attention prologue fusion operator based on CANNBotDSL, targeting Ascend 950PR&950DT series products.
A single MIX kernel completes QA/KV projection, RMSNorm, QR dynamic quantization, QB projection, tail RoPE, and KV cache write-back.
The fixed production dimensions are `(H,R,D,Dr)=(5120,1280,512,64)`. The Q head count `N` supports 16 and 64, and `T=batch*sequence` generalization supports both decode and prefill.

## Description

The input is computed along the Q and KV branches. In the following, `Deq` denotes logical dequantization combined with E8M0 scales,
`Quant32` denotes dynamic quantization where every 32 elements along the feature axis share a scale, and `@` denotes matrix multiplication:

```text
X = Deq(x, descale_x)
qa = X @ Deq(wqa, descale_wqa).T                         # [T,R]
kv = X @ Deq(wkv, descale_wkv).T                         # [T,D]

qr_bf16 = BF16(RMSNorm(qa, norm_weight_qr))              # [T,R] public output
qr_fp8, descale_qr = Quant32(qr_bf16)                    # internal, for QB
q_proj = Deq(qr_fp8, descale_qr) @ Deq(wqb, descale_wqb).T    # [T,N*D]
q = BF16(TailRoPE(reshape(q_proj, [T,N,D])))

kv_rope = TailRoPE(RMSNorm(kv, norm_weight_kv))
kv_payload, kv_scale = QuantKV32(kv_rope)              # one BF16 scale per 32 elements
kv_cache[cache_index[t] // BS, cache_index[t] % BS, 0, :] =
    concat(ByteView_uint8(kv_payload[t]), ByteView_uint8(kv_scale[t]))
```

The Cube executes the three matrix multiplications; the Vector performs reduction, normalization, quantization, and RoPE.
The device matrix multiplication directly consumes FP8 payloads and scales and uses FP32 intermediate accumulation.
The input of QB is the quantized QR. KV uses one BF16 scale per 32 elements, and the payload and scale are written to the cache together.
The operator returns `(q, qr, descale_qr)`; other operators complete the subsequent attention computation.

### RMSNorm and Dynamic Quantization

RMSNorm computes the complete feature row of each token independently and does not subtract the mean. The row width is R for QA and D for KV:

```text
RMSNorm(v, gamma)[j] = v[j] * gamma[j] / sqrt(mean(v^2) + norm_eps)
```

QR groups every 32 elements and follows the same rule as HF `round_scale`:

```text
amax = max(abs(group))
a = max(amax, 1e-4)
s0 = a * (1/448)
scale = ceil_pow2(s0)                 # smallest power of 2 not less than s0
payload = E4M3FN(clamp(group / scale, -448, 448))
encoded byte of scale = exponent(scale) + 127
```

`ceil_pow2` is implemented with FP32 exponent/mantissa bits (rounding up) and does not depend on the log2 boundary. For all-zero groups, the lower bound of `a` keeps the scale nonzero and the payload all 0. E4M3FN conversion uses round-to-nearest-even.
Adjacent scales are stored in pairs, so R elements per row correspond to a `[R/64,2]` scale.

### KV Cache Quantization and Row Layout

Each token vector of KV is grouped every 32 elements along the D axis (16 groups in total for D=512), and each group uses an independent BF16 scale:

```text
a = max(amax, 1e-4)                          # amax=max(abs(group)), FP32
s0 = a * (1/448)                             # FP32
s_bf16 = ceil_pow2(s0)                       # smallest power of 2 not less than s0, stored in BF16
s_used = bf16_to_fp32(s_bf16)
payload = E4M3FN(clamp(group / s_used, -448, 448))
```

`ceil_pow2` is implemented with FP32 exponent/mantissa bits (rounding up) and does not depend on the log2 boundary. For all-zero groups, the lower bound raises `amax` to `1e-4`, so the scale is not 0 and the payload is all 0. This follows the original `round_scale=True` semantics of the network.

Each cache row is fixed at 544 bytes:

```text
Bytes 0..511    : E4M3FN payload, in group=32 order
Bytes 512..543  : 16 BF16 scales (little-endian, 2 bytes), in group order
```

Groups 0..13 are quantized before RoPE. Groups 14 and 15 (elements 448..511) are quantized after tail RoPE.

### Tail RoPE

Each head of Q and the KV vector keep the first `D-Dr` dimensions, and only the last Dr dimensions are transformed. The position table has the full width `[T,Dr]` (the input can be `[T,1,1,Dr]`). cos/sin are taken by adjacent pairs `(2i, 2i+1)`, and the output keeps the interleave arrangement:

```text
out[2*i]   = z[2*i] * cos[t,2*i]   - z[2*i+1] * sin[t,2*i]
out[2*i+1] = z[2*i+1] * cos[t,2*i+1] + z[2*i] * sin[t,2*i+1]
```

The API directly receives the normal sin table, so the caller does not need to add negative signs in advance. The position table of the same token is broadcast to all Q heads. The sliding window layer uses `cos_sin["win"]`, and the compressed attention layer uses `cos_sin["comp"]`.

## Prototype

```python
from samples.attention.attn_prologue import attn_prologue

q, qr, descale_qr = attn_prologue(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6,
)
```

Inside the repository, import from `samples.attention.attn_prologue`. To use this operator alone, add `samples/attention` to `PYTHONPATH` and use `from attn_prologue import attn_prologue`. A process fixes one source package name so that the Torch registration and compilation cache can be reused. After you install the Native wheel, import from `ops.attn_prologue`.
All three package entries export `attn_prologue` and `export_attn_prologue`. The former runs the operator, and the latter collects AOT compilation requests for the Native build. When loading weights, you can use `torch_npu.npu_format_cast(weight, 29)` to convert `wqa`, `wqb`, and `wkv` on the NPU to FRACTAL_NZ.

## Parameters and Constraints

`T=batch*sequence` is the number of flattened tokens. `H=5120`, `R=1280`, `D=512`, and `Dr=64`. The Q head count `N` supports only 16 and 64 and is derived from `wqb.shape[0] // D`.
`P` is the number of cache pages, and `BS` is the number of token slots per page. The caller specifies both.
The tables show logical shapes. NZ changes only the physical layout and does not change the logical matrix orientation of the weights.

| Input | Shape | dtype / Layout | Description |
|---|---|---|---|
| `x` | `[T,H]` | E4M3FN / ND | token input features |
| `wqa` | `[R,H]` | E4M3FN / NZ | first Q projection weight |
| `wqb` | `[N*D,R]` | E4M3FN / NZ | second Q projection weight |
| `wkv` | `[D,H]` | E4M3FN / NZ | KV projection weight |
| `descale_x` | `[T,H/64,2]` | E8M0 / ND | grouped scales of the input |
| `descale_wqa` | `[R,H/64,2]` | E8M0 / ND | grouped scales of the QA weight |
| `descale_wqb` | `[N*D,R/64,2]` | E8M0 / ND | grouped scales of the QB weight |
| `descale_wkv` | `[D,H/64,2]` | E8M0 / ND | grouped scales of the KV weight |
| `norm_weight_qr` | `[R]` | FP32 / ND | RMSNorm weight of QR |
| `norm_weight_kv` | `[D]` | FP32 / ND | RMSNorm weight of KV |
| `rope_sin`, `rope_cos` | `[T,Dr]` each | FP32 / ND | position transformation coefficients per token |
| `cache_index` | `[T]` | INT64 / ND | flattened cache slots to update |
| `kv_cache` | `[P,BS,1,544]` | UINT8 / ND | cache updated in place, row width 544 |
| `norm_eps` | scalar | host real number | finite positive number, defaults to `1e-6`, shared by both branches |

E4M3FN and E8M0 correspond to `torch.float8_e4m3fn` and `torch.float8_e8m0fnu` respectively.
Inputs and weights share one scale per 32 payloads along the last dimension. A finite E8M0 encoded byte b corresponds to `2^(b-127)`, where `b=0..254`. Old `int8`/`uint8` encoded carriers should restore the FP8 dtype through `.view(...)`. Do not replace byte reinterpretation with numeric conversion.

| Output | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[T,N,D]` | `torch.bfloat16` | final Q after QB projection and tail RoPE |
| `qr` | `[T,R]` | `torch.bfloat16` | BF16 result after RMSNorm (before quantization, for downstream operators) |
| `descale_qr` | `[T,R/64,2]` | `torch.int8` | E8M0 encoded bytes of the internal MXFP8 quantization |
| In-place update `kv_cache` | `[P,BS,1,544]` | `torch.uint8` | payload 512B + 16×BF16 scales, rewrites only the hit slots |

`descale_qr` uses an int8 byte carrier, which differs from the E8M0 dtype of the input scales. The public `qr` is the BF16 value after RMSNorm. QB still consumes the internal E4M3FN payload and `descale_qr`, but the quantization result is no longer exposed as the public QR output.
KV does not return additional scales, nor does it return separate K and V tensors.

- All input tensors must be logically contiguous and on the same NPU. Set the corresponding current device before the call. ND corresponds to format 0 or 2, and NZ corresponds to format 29.
- H, R, and D must be multiples of 64. N must be 16 or 64. Dr must be positive and a multiple of 16, satisfying `Dr <= 64` and `Dr <= D/2`. The complete acceptance scope is T generalization over the preceding fixed production dimensions.
- The last dimension of `kv_cache` must equal `D + (D/32)*2` (544 for D=512). Missed slots must remain unchanged byte by byte.
- `x[t]`, the position tables, and `cache_index[t]` must correspond to the same token. The operator does not infer the position or the owning sequence from T.
- The caller must ensure `0 <= cache_index[t] < P*BS` and that a single call contains no duplicate slots. The host side validates only metadata and does not read device index values. Missed slots keep their original bytes unchanged.
- The public entry automatically selects tiling and queries the platform core count, and accepts only `norm_eps` as the optional keyword argument.

## Implementation Details

### Host-Side Preparation and Compilation Reuse

`prepare_attn_prologue` validates the shapes, dtypes, devices, and ND/NZ layouts of the static weights. Then `_run(spec)` completes dynamic T template selection, L1 fallback, scheduling, and L1/L0/UB capacity and NZ grid checks. Based on the binding result, `attn_prologue.py` allocates outputs and workspaces and pads the physical tail rows.
The L1 reuse path also pre-packs the QB weights into panels with output feature width 256 and reduction width 320, which involves one data round trip between the device and the host side.
These preparation operations are not counted in the kernel time.

`.run()` obtains the compilation artifacts on the first run and reuses them directly afterwards. Within the same process, artifacts are shared through `functools.cache` for identical run plans and tensor contracts (shape, stride, dtype, device, and ND/NZ layout).
`norm_eps` is a runtime FP32 parameter, and changing its value does not trigger recompilation. Use the `@host` launch entry and `cannbotdsl.compile()`. Kernel helper functions use `@jit`, and register computation uses `vf(mode="simd")`.
`_run(spec)` stores the private tiling, based on which the host launch entry is generated at compilation. The runtime physical buffers and the AOT TensorSpec derive from the same parameter definitions.
The L1 reuse path uses a separate entry. The generic entry combines the shared queue of stage A or early QA publishing with the resident or streaming policy of stage B. Path-independent primitives such as quantization and RoPE are located in the common base class, and device methods no longer contain `l1_reuse` or `b_resident` branches.

The prepared object holds static weights, pre-packed QB, and workspaces across calls. Prepare again after the weights change. Run the same instance sequentially on the same stream.
Each run validates all inputs, pads the physical tail rows, returns independent outputs, and updates the cache passed in that run. The dynamic template allows `1 <= T <= plan.token_count`, and the static template requires T to equal the value at preparation time.
The model side manages tokens, slots, and graph replay. Warm up before capturing the graph. During fixed-shape replay, the model side refreshes the captured logical inputs in place.

### Torch API and Graph Mode

The public `attn_prologue(...)` is registered as `torch.ops.cannbotdsl.attn_prologue` through `torch.library.custom_op` and declares in-place modification of `kv_cache`. The return value is still `(q, qr, descale_qr)`. The explicit prepared API uses the same output semantics.
The fake registration supports output shape and dtype inference for Meta tensors and `torch.compile` and does not trigger device compilation or execution.

```python
compiled_op = torch.compile(
    attn_prologue,
    backend="npugraph_ex",
    fullgraph=True,
    dynamic=False,
    options={"clone_input": False},
)
q, qr, descale_qr = compiled_op(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6,
)
```

When NZ weights are passed as direct call arguments, use `clone_input=False` to prevent the backend from changing the physical layout when cloning inputs. Keep the weight storage addresses unchanged after graph construction. Output buffers of graph replay follow the static reuse semantics of the backend. To keep the results of the previous round, run `clone()` first.

### Tiling and Data Reuse

All paths read the Cube core quota of the current NPU stream at each launch and pass it as the last integer argument of the host launch. Identical templates can reuse compiled programs under different quotas. The device side assigns tasks by the actual number of launched blocks. Existing L1 Native artifacts must be rebuilt with this signature.

The planner first tries L1 reuse and falls back to the generic path when conditions are not met or capacity is insufficient. At compilation, the generic path selects the stage A pipeline by the tiling of KV projection and QR post-processing, and selects the resident or streaming policy of stage B by `tiling.b_resident`. Each tiling generates one device entry, and the block count is set by the current stream quota at launch.

| Path | Selection Condition | Tiling and Reuse |
|---|---|---|
| L1 reuse | Fixed production dimensions and `1 <= T <= 256`; QB is complete NZ storage without extra padding and with offset 0; passes the capacity check | Uses 8 K partitions. Token blocks are aligned to 16 rows, with no more than 96 candidate rows. QA/KV share the resident X and L0A, A1/B reuse the L1/L0 channels, and QB uses pre-packed panels and weight prefetch. |
| Generic split-K | `T <= 256` and L1 reuse not adopted | Selects the number of K partitions by shape and capacity, including the 4-partition optimization. Each Cube outputs FP32 partial sums, which the Vector merges. |
| Generic split-T | `T > 256` | Assigns tasks mainly along the token axis. Large prefill uses a single K partition when capacity allows, reducing workspace and reduction overhead. |

In the generic path, `a1_window` keeps a wider X/scale window in L1 when capacity allows.
`b_resident` reuses QR/scales and RoPE tables by token block and uses double-slot weight prefetch across heads.
All candidates are checked for capacity, alignment, and the NZ grid. Internally padded rows serve only physical movement, and the public output still has T rows.

### Cube / Vector Pipeline and Synchronization

In the generic path, `branch` publishes QA first, then lets the Cube compute the KV projection while the Vector reduces and quantizes QR.
The two segments have `tiles_a1_kv` projection tasks and `ceil(token_count / bm_a2)` QR tasks respectively. At compilation, `branch` is selected if both sides can be assigned to multiple tasks; `shared` is selected if either side has only one task, merging QA/KV projection into one queue. This strategy reflects the tiling structure, and the actual time also depends on the launch quota.
For example, with H=1024, R=512, 16 heads, D=128, and Dr=32, both T=1 and T=128 have 16 QA tasks and 4 KV tasks. T=1 has only one QR block, so `shared` is selected. For T=128, `bm_a2=2` yields 64 QR blocks, so `branch` is selected.
After QR is ready, the Cube proceeds to QB, the Vector interleaves KV post-processing between the consumption of QB results, and the remaining KV tasks are completed at the end.
The L1 reuse path likewise allows QB to overlap with KV post-processing after QR is published.

Synchronization is set by data dependencies. The Cube publishes the projection workspace, and the Vector publishes QR/scales. Producer pipeline draining, same-type core rendezvous, and directed notifications ensure visibility.
Channels manage the production and consumption of L1/L0/UB buffer slots. After the RoPE tail block is assembled, `vmem_bar("vst_vld")` is retained to ensure the order of writing to UB before reading within the same VF. The actual overlap depends on the shape.

QA/KV partial sums are passed through the FP32 GM workspace. Let `work_rows=ceil(T/bm_a1)*bm_a1`. Then:

```text
ws_qa.shape = [work_rows * split_k, R]
ws_kv.shape = [work_rows * split_k, D]
workspace_bytes = 4 * work_rows * split_k * (R + D)
```

`prepared.workspace_bytes` counts only these two exchange areas, excluding outputs, padding buffers, and pre-packed weights.
Generic QA split-K uses compensated summation to reduce the impact of cancellation errors on RMSNorm and FP8 quantization; the L1 reuse path uses sequential summation.

### Code Location

| Module | Main Implementation |
|---|---|
| Tiling planning and path selection | [`make_tiling`](impl/attn_prologue_tiling.py) and [`run`](impl/attn_prologue_kernel.py); `prepared.plan` is kept as a compatibility diagnostic view |
| Physical parameter definitions | [Buffer preparation and compilation specifications](attn_prologue.py). The runtime reads the shape, dtype, and ND/NZ format of the actual tensors; AOT declares weight specifications based on the published template |
| Device entry classes | [`L1ReuseAttnPrologueKernel`](impl/attn_prologue_kernel_l1_reuse.py); `GenericBResident`, `GenericBStreaming` (shared), and `BranchBResident`, `BranchBStreaming` (branch) entries of [NonL1Reuse](impl/attn_prologue_kernel_non_l1_reuse.py) |
| QA/KV projection | Non-resident path [`_a1_tile`](impl/attn_prologue_kernel_non_l1_reuse.py) → `_mm_a`; L1 reuse path [`_resident_a_project`](impl/attn_prologue_kernel_l1_reuse.py) |
| QR partial sum reduction | Non-resident path `_acc_partial_qa`; L1 reuse path [`_acc_all_partials`](impl/attn_prologue_kernel_common.py) |
| QR RMSNorm and dynamic quantization | [`_quantize_qr` and `_pack_scale`](impl/attn_prologue_kernel_common.py) |
| QB projection and Q write-back | Non-resident path [`_stage_b`](impl/attn_prologue_kernel_non_l1_reuse.py); L1 reuse path [`_resident_b_cube`](impl/attn_prologue_kernel_l1_reuse.py) |
| KV reduction, post-processing, and write-back | Non-resident path `_service_kv`; L1 reuse path [`_reduce_normalize_a`](impl/attn_prologue_kernel_l1_reuse.py); common [`_finish_kv_row`](impl/attn_prologue_kernel_common.py) |
| Tail RoPE and cross-stage publishing | Common [`_rope_pair` and `_publish_qr`](impl/attn_prologue_kernel_common.py); non-resident [`_publish_a1`](impl/attn_prologue_kernel_non_l1_reuse.py) |
| Public entries, compilation cache, and Native export | [`attn_prologue`, `compile_cached`, and `export_attn_prologue`](attn_prologue.py) |

## Examples

Install the CANNBotDSL package that matches the current Python version, and load the CANN, PyTorch, and torch_npu environments.
Run the following sample in the repository root directory. Input construction reuses the test utilities and generates data with `batch=12, sequence=6, T=72`:

```python
import sys
import torch
import torch_npu
from samples.attention.attn_prologue import attn_prologue

sys.path.insert(0, "test/attention/attn_prologue")
from test_attn_prologue import Case, SharedWeights, make_case_inputs, device_input

torch.npu.set_device(0)
case = Case("decode", 12, 6)
weights = SharedWeights()

def weight_to_nz(weight):
    return torch_npu.npu_format_cast(weight, 29)

inputs = make_case_inputs(case, weights)
step = {
    name: device_input(name, getattr(inputs, name), "npu:0", weight_to_nz)
    for name in ("x", "descale_x", "rope_sin", "rope_cos", "cache_index", "kv_cache")
}
q, qr, descale_qr = attn_prologue(**weights.device_fields("npu:0", weight_to_nz), **step, norm_eps=1e-6)
torch.npu.synchronize()
# q and qr are BF16 outputs, descale_qr is the quantization scale, and step["kv_cache"] has been updated.
```

## Accuracy Verification

The test implementation is concentrated in [test_attn_prologue.py](../../../test/attention/attn_prologue/test_attn_prologue.py).
Input construction, the independent CPU golden, FP8 criteria, FP64 recheck, pytest cases, and the batch command line entry are all in this file.
pytest calls the operator directly, and batch running reuses the same complete output validation logic. Each case independently generates inputs and cache, and cases in the same batch share weights.
CPU testing and `--list` do not load the NPU runtime.

Run in the repository root directory:

```bash
# CPU: 17 checks cover the FP8 criteria and corruption detection for Q/QR/scale/KV/missed cache.
bash scripts/ci/run_tests.sh --ops=attention/attn_prologue --mode=cpu
# CI smoke: 21 NPU forward cases.
bash scripts/ci/run_tests.sh --ops=attention/attn_prologue --mode=npu
# Or call pytest directly; set ATTN_PROLOGUE_TEST_DEVICE=npu:1 for a non-default device.
python3 -m pytest test/attention/attn_prologue -m npu -v
# View the standard matrix (no NPU required).
python3 test/attention/attn_prologue/test_attn_prologue.py --list
# A single decode case.
python3 test/attention/attn_prologue/test_attn_prologue.py --case-id decode-b12-s6-t72 --device npu:0 --output results/attn_prologue_smoke.jsonl
# The complete 17 decode and 21 prefill cases.
python3 test/attention/attn_prologue/test_attn_prologue.py --device npu:0 --output results/attn_prologue_accuracy.jsonl
```

The standard matrix is decode with `batch∈{1,4,8,12,16,32}` and `sequence∈{1,6}`, and prefill with `batch∈{1,4,8,16,32}` and `sequence∈{1024,2048,4096,8192}`, with a maximum T of 262144.
The runner uses the current platform core count and does not automatically limit it to 32 cores.

All elements of Q must be finite, and the proportion of elements with `abs(got-ref) > 0.02 + 0.02*abs(ref)` must not exceed 0.1%.
When QR, scales, and KV differ from the FP32 reference at byte level, an independent FP64 reference is used to recheck the value range of entire rows, and the final hard mismatches must be 0. Missed cache slots must remain unchanged byte by byte.

On 2026-09-29, the source repository completed the following verification on Ascend950PR with 32 Cube / 64 Vector (not a rerun scope of this migration). All 32/32 standard cases, 14 boundary cases, and 35 input contract checks passed.
In addition, 12 repeated runs after pre-filling buffers with abnormal values passed, confirming that the computation does not depend on the initial buffer values. Compilation cache reuse and 3 runtime `norm_eps` values also passed verification.
The maximum out-of-tolerance proportion of Q is 0.009741%, and the QR/KV value range hard mismatches and missed cache rewrites are both 0.

## Performance

The following are measured records in the preceding 32 Cube / 64 Vector environment.
Before each call, an ArgMax read operation on a 256 MiB FP16 buffer evicts L2, followed by synchronization. For each case, the device time of the target kernel is collected 10 times and the median is taken.
Compilation, input preparation, and eviction are excluded from timing. `torch.npu.empty_cache()` cannot replace L2 eviction.

| T | Median Time (µs) | Range / Median |
|---:|---:|---:|
| 1 | 40.61 | 16.68% |
| 72 | 45.45 | 8.94% |
| 192 | 59.05 | 6.55% |
| 1024 | 241.05 | 1.80% |
| 2048 | 445.29 | 1.23% |
| 4096 | 882.45 | 1.06% |
| 262144 | 53604.47 | 1.66% |

Frequency was not locked during collection. T=1 still fluctuates greatly in repeated and independent collections, so it is for reference only.
These data are absolute times of the current version and are not used to infer stable gains relative to historical versions.
The preceding are historical performance records of the source repository and do not indicate that performance was re-measured in this CI verification.
