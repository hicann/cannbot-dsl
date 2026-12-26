# mega_mla

## Applicable Products

- Ascend 950PR&950DT series products (NPU ARCH 3510).
- The Query head count `H=8/16/64`, and the head dimension is 512. The hidden size is 5120, and the Q LoRA rank is 1280.
- Supports multi-request decode. Queries can be flattened as equal-length `T=B*S` or organized as packed Queries through `cu_seqlens_qo`, with empty requests supported.
- `grid` supports any positive integer from 1 to the available paired AIC/AIV core count of the current stream, using the corresponding `2*grid` AIVs.

## Description

A DeepSeek V4.1 attention fusion operator based on CANNBotDSL, merging Q/KV projection, RMSNorm,
RoPE, window cache update, and dual-path sparse Attention into one mixed AIC/AIV kernel call.

The input is the hidden states before projection. The operator first generates Q and KV and writes the current KV into the window cache,
then reads the records participating in Attention from the window cache and the compressed KV cache by index. The decoded KV of both paths
serve as Key and Value simultaneously. `attn_sink` participates only in the Softmax denominator, and the output is BF16 `[T,H,512]`.

Let `q` be the Query after normalization, RoPE, and scaling, and `v_j` the selected decoded KV. The mathematical expression is:

```text
s_j = q · v_j
Z = exp(attn_sink) + sum_j exp(s_j)
out = sum_j exp(s_j) * v_j / Z
```

The implementation uses stable Softmax, FP32 accumulation and normalization, and rounds to BF16 precision at intermediate stages and the output.
The output is zero when there is no valid KV or an invalid Query.

| Feature | Support Scope |
| :--- | :--- |
| Input / Output | BF16; input `[T,5120]`, output `[T,H,512]` |
| Projection weights | E4M3 NZ storage; every 32 values share one E8M0 scale |
| KV cache | window: FP8, 544 B/record; compressed: FP4, 320 B/record |
| Index | Physical indexes, or in-request logical indexes corresponding to two independent page tables |
| Request organization | Equal-length flattening or packed Query, with empty requests and valid lengths supported |
| Query metadata | Can be exported within the same inference step and reused across layers |

## API and Parameters

The public entry is [`mega_mla()`](mega_mla.py), and business tensors are passed directly.
All tensors are on the same
NPU. Except for NZ weights and the inter-page strides of the native caches described below, contiguous ND layouts are used.
`T` is the number of flattened Query tokens, `Pw/Pc` are the page sizes of the window/compressed caches,
`Kw/Kc` are the index column capacities of the two paths, and `K=Kw+Kc`. `Nw/Nc` are the physical page counts of the two caches.

The main device entry is `MegaMlaKernel.mega_mla` (`@kernel`).
Use `mega_mla_with_seqlens` when seqlens are provided.
Use `mega_mla_with_metadata` when Query metadata is exported or reused.

### Call Configuration

```python
out = mega_mla(**inputs, cmp_decode_strategy="auto")
```

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `grid` | `None` | Uses the allowed paired AIC/AIV core count of the current stream by default. A positive integer not exceeding the limit can be explicitly specified, and it does not need to be even or divide T |
| `cmp_decode_strategy` | `"auto"` | Reading strategy of the compressed cache; see Implementation Details |

`H` is derived from `attn_sink`, `T` from `hidden_states`, `Pw/Pc` from the respective caches, and `Kw/Kc` from the shapes of the two index
inputs. There is no need to construct an operator object. `H=8/16/64` is supported, and `Kw` must be a multiple of both 64 and Pw.
Count parameters must be positive integers, with `T>0`, `Kc>0`, and `K%128=0`. T does not need to divide the device core count.
`grid` denotes the number of AICs participating in the call, with AIVs paired at 1:2. Refresh the available core count through get_platform_info(stream=...) before each launch. When the AIC or paired AIV limit is exceeded,
an error is reported before allocating the workspace and compiling. The 20 Q projection tasks and 8 KV projection tasks of P1 are claimed cyclically by the participating cores, and computation completes even with fewer than 28 cores. Synchronization of each stage covers only the cores launched in this call.
The compute mode is fixed to attention, and the RoPE dimension is fixed to 64. The underlying class API is `MegaMlaOp`.

### Required Inputs

The table order matches the positional arguments of the function. `>=T` means more rows can be pre-allocated, and only the first T rows are actually read.

| Parameter | Shape | dtype / Layout | Description |
| :--- | :--- | :--- | :--- |
| `hidden_states` | `[T,5120]` | `bfloat16` | Input activations |
| `query_norm_weight` | `[1,1280]` | `float32` | Q RMSNorm weight |
| `kv_norm_weight` | `[1,512]` | `float32` | KV RMSNorm weight |
| `query_down_proj_weight` | Logical `[1280,5120]` | `float8_e4m3fn`, NZ | WqA weight |
| `kv_proj_weight` | Logical `[512,5120]` | `float8_e4m3fn`, NZ | WKV weight |
| `query_up_proj_weight` | Logical `[H*512,1280]` | `float8_e4m3fn`, NZ | WqB weight |
| `query_down_proj_scale` | `[1280,80,2]` | `float8_e8m0fnu` | WqA MX scale |
| `kv_proj_scale` | `[512,80,2]` | `float8_e8m0fnu` | WKV MX scale |
| `query_up_proj_scale` | `[H*512,20,2]` | `float8_e8m0fnu` | WqB MX scale |
| `k_cache` | `[Nw,Pw,1,544]` | `uint8`, contiguous within a page | Readable and writable window cache |
| `extra_k_cache` | `[Nc,Pc,1,320]` | `uint8`, contiguous within a page | Read-only compressed KV cache; the native layout supports Pc of 64/128 |
| `indices_in_kvcache` | `[>=T,Kw]` | `int32` | window indexes |
| `extra_indices_in_kvcache` | `[>=T,Kc]` | `int32` | compressed KV indexes |
| `attn_sink` | `[1,H]` | `float32` | Sink score of each head |
| `rope_cos`, `rope_sin` | `[>=T,32]` each | `float32` | The 32 pairs of RoPE coefficients pre-selected for the current token |
| `window_cache_slots` | `[>=T]` | `int32` | Physical row numbers where the current KV is written into the window cache |

The caller converts the three projection weights once outside the inference loop with
`torch_npu.npu_format_cast(weight, torch_npu.Format.FRACTAL_NZ)`.
The input `weight` should be an E4M3 ND tensor on the NPU. After conversion, the logical shape and the E4M3 dtype stay unchanged,
and the returned NZ root tensor is passed as the operator argument. Already prepared E4M3 NZ weights can be passed directly.
Scales keep the contiguous row-major layout in the table and are not converted to NZ with the weights.

### Native Cache Layout

The page sizes and inter-page strides of the two caches are independent and are obtained from the raw tensors. No extra scalar parameters are needed:

| Cache | Shape | stride (UINT8 elements, that is, bytes) |
| :--- | :--- | :--- |
| window | `[Nw,Pw,1,544]` | `[Sw,544,544,1]`, `Sw = k_cache.stride(0)` |
| Compressed KV | `[Nc,Pc,1,320]` | `[Sc,320,320,1]`, `Sc = extra_k_cache.stride(0)` |

Records within a page must be tightly packed, and padding between pages is allowed. `Sw >= Pw*544` and `Sc >= Pc*320`,
and pages must not overlap each other. Non-zero storage offsets of native tensors are supported.
For example, with the same window `Pw=128`, the compressed caches of different layers can be `Pc=128` or `Pc=64` respectively,
and their `Sc` can also differ. The operator does not run `.contiguous()` or repack caches.

Logical indexes first look up the page table with the corresponding page size, and then address by the corresponding page stride:

```text
physical_page = table[batch, index // P]
row_in_page  = index % P
address      = cache.data_ptr() + physical_page * S + row_in_page * record_bytes
```

For window, substitute `P=Pw,S=Sw,record_bytes=544`; for the compressed side, substitute `P=Pc,S=Sc,record_bytes=320`.
`data_ptr()` already includes the storage offset of the view, so the offset is not added again.
When no page table is provided, `index // P` is directly the physical page number.
The compilation cache includes the shapes and strides of the two raw caches. Switching the page layout of the same operator instance selects a different compilation artifact.

### Optional Parameters and Return Value

| Parameter | Shape / Type | Description |
| :--- | :--- | :--- |
| `out` | `[T,H,512]`, `bfloat16` | Optional pre-allocated output; must be contiguous and on the same device as the inputs |
| `topk_length` | `int32[N]` | Number of valid prefix columns of window indexes; when omitted, the full column capacity `Kw` is used |
| `extra_topk_length` | `int32[N]` | Number of valid prefix columns of compressed KV indexes; when omitted, the full column capacity `Kc` is used |
| `block_table` | `int32[B,Lw]` | Mapping from window logical pages to physical pages; must be provided or omitted together with `extra_block_table` |
| `extra_block_table` | `int32[B,Lc]` | Mapping from compressed KV logical pages to physical pages; must be provided or omitted together with `block_table` |
| `cu_seqlens_qo` | `int32[B+1]` | Request boundaries of packed Queries, with empty requests allowed |
| `seqused_q` | `int32[B]` | Actually valid Query prefix length of each request |
| `cache_seqlens` | `int32[B]` | Number of valid window KV logical records, used together with `block_table` |
| `extra_cache_seqlens` | `int32[B]` | Number of valid compressed KV logical records, used together with `extra_block_table` |
| `sequence_metadata` | `AttentionSequenceMetadata` | Query metadata exported by other layers within the same inference step |
| `return_sequence_metadata` | `bool`, defaults to `False` | When true, Query metadata is returned as well |

By default, a `[T,H,512]` BF16 tensor is returned, and `k_cache` is updated in place. When `out` is provided, that object is returned.
When omitted, an independent output is allocated. When `return_sequence_metadata=True`, `(out, metadata)` is returned.

### Index and Length Constraints

- When no page table is provided, the indexes of the two paths are the physical row numbers `page*P+offset` of their respective caches, where P takes the corresponding Pw/Pc.
  Negative indexes and columns outside the valid prefix are masked. The other physical indexes must be within the capacity of the corresponding cache.
- When page tables are provided, indexes are in-request logical record numbers, and physical row numbers are
  `block_table[b,index//P]*P+index%P`, with the two paths using Pw/Pc respectively.
  The indexes of the two paths are numbered independently. The compressed side uses compressed record numbers, and page strides do not participate in logical row number computation.
  Negative indexes, out-of-bounds logical indexes, and invalid physical page numbers are masked.
- `window_cache_slots` is always the window physical row number. Values less than Pw skip writing, and the other values must be less than
  `Nw*Pw`. Valid write positions in the same call must not conflict with each other, and write addresses use Sw.
- When packed boundaries are not provided, Queries are flattened as equal-length `T=B*S`, requiring `T%B=0`.
  `cu_seqlens_qo` must start at 0, end at T, and be non-decreasing. `seqused_q[b]` must not exceed the corresponding span.
- When the sequence length or Query metadata APIs are enabled, TopK lengths can be `[B]` or `[T]` respectively.
  Otherwise, `N>0` and `T%N=0` are required. When both paths provide them, the shapes must be identical, and token t uses the `t//(T/N)`-th item.
  The length values of the two paths are within `[0,Kw]` and `[0,Kc]` respectively.
- `cache_seqlens` limits the accessible KV record range, and TopK lengths limit the index column count. The two meanings are independent.
  KV lengths must not exceed the capacity of the corresponding logical page table. When omitted, the capacity is used.
- Invalid Queries output zero and do not write the cache. The operator does not additionally generate a causal mask, and temporal candidates are determined by business indexes.
  The host checks only tensor metadata. The caller should ensure that device-side indexes, lengths, and write positions satisfy the preceding numeric constraints.

## Quick Start

### Native wheel

This operator is registered in the `ds41` group of the unified packaging project, and the group build command is `python3 packaging/native/build.py --group ds41`.
The package roots of the repository source, the independent source package, and the Native wheel are `samples.attention.mega_mla`, `mega_mla`, and `ops.mega_mla` respectively.
All three methods require CANNBotDSL to be installed. The package root exports `mega_mla` for runtime calls and `export_mega_mla` for the Native build to collect compilation requests.
For the default precompilation configuration and custom profiles fields, see
[Native export entries](mega_mla.py). For the general build flow and binary hit modes, see
[Native packaging instructions](../../../packaging/README_en.md).

The source and the Native wheel should use the same version. When deployment enforces binary mode, update both the source and the corresponding wheel.

CANNBotDSL that supports the Layout resource API, PyTorch 2.7 or later, and the matching torch_npu and CANN are required.
PyTorch must provide both float8_e4m3fn and float8_e8m0fnu. E8M0 is used for the scales of the three-way projection.
Weights must be in FRACTAL_NZ format, with zero storage_offset, a dense logical layout, and complete storage coverage. Complete-storage aliases of the same shape can be reused.
Resources are declared with `Buffer/RingBuffer(mem_loc, dtype, make_layout(shape), ...)`.
Distribution packages are obtained from the [PyPI release page](https://pypi.org/project/cannbot-dsl/). For installation steps, see
[environment preparation](../../../docs/zh/guide/getting-started/environment.md).
Load the environment from the repository root directory and set the module path. When upgrading an old environment, replace the existing `samples/attention/mega_mla` entry with its parent directory `samples/attention`. The original `from mega_mla import mega_mla` can still be used.

```bash
source "${install_path}/ascend-toolkit/set_env.sh"
export PYTHONPATH="$PWD/samples/attention:${PYTHONPATH:-}"
```

Save the following sample as `mega_mla_example.py` and run it on a device supported above.
The sample uses nonzero activations and constant weights. Each Query selects only the window KV written in this call, and all indexes on the compressed side are
masked. The normalized KV is all 1, so the output should be close to all 1. The assertion at the end checks both the read/write chain and the computation result.
In business use, replace them with actual quantized weights, encoded caches, indexes, and position coefficients. Do not use numeric conversion from float to UINT8
to replace cache encoding.

```python
import torch
import torch_npu

from mega_mla import mega_mla

torch.npu.set_device(0)
device = torch.device("npu", 0)
T, H, P = 8, 8, 128

# Initialize E4M3 constant weights on the CPU, move them to the NPU, and convert to NZ outside the inference loop.
wa = torch_npu.npu_format_cast(
    torch.full((1280, 5120), 1 / 64, dtype=torch.float32).to(torch.float8_e4m3fn).to(device),
    torch_npu.Format.FRACTAL_NZ,
)
wkv = torch_npu.npu_format_cast(
    torch.full((512, 5120), 1 / 64, dtype=torch.float32).to(torch.float8_e4m3fn).to(device),
    torch_npu.Format.FRACTAL_NZ,
)
wb = torch_npu.npu_format_cast(
    torch.full((H * 512, 1280), 1 / 64, dtype=torch.float32).to(torch.float8_e4m3fn).to(device),
    torch_npu.Format.FRACTAL_NZ,
)


def unit_mx_scale(shape):
    # E8M0 encoding 127 denotes scale=1.
    return torch.full(shape, 127, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )


# Each Query reads only its own new KV; -1 masks the other index slots.
window_cache_slots = torch.arange(P, P + T, dtype=torch.int32, device=device)
window_indices = torch.full((T, P), -1, dtype=torch.int32, device=device)
window_indices[:, 0] = window_cache_slots

inputs = dict(
    hidden_states=torch.ones((T, 5120), dtype=torch.bfloat16, device=device),
    query_norm_weight=torch.ones((1, 1280), device=device),
    kv_norm_weight=torch.ones((1, 512), device=device),
    query_down_proj_weight=wa,
    kv_proj_weight=wkv,
    query_up_proj_weight=wb,
    query_down_proj_scale=unit_mx_scale((1280, 80, 2)),
    kv_proj_scale=unit_mx_scale((512, 80, 2)),
    query_up_proj_scale=unit_mx_scale((H * 512, 20, 2)),
    k_cache=torch.zeros((2, P, 1, 544), dtype=torch.uint8, device=device),
    extra_k_cache=torch.zeros((4, P, 1, 320), dtype=torch.uint8, device=device),
    indices_in_kvcache=window_indices,
    extra_indices_in_kvcache=torch.full((T, 4 * P), -1, dtype=torch.int32, device=device),
    attn_sink=torch.zeros((1, H), device=device),
    rope_cos=torch.ones((T, 32), device=device),
    rope_sin=torch.zeros((T, 32), device=device),
    window_cache_slots=window_cache_slots,
)
out = torch.empty((T, H, 512), dtype=torch.bfloat16, device=device)
result = mega_mla(**inputs, out=out)
torch.npu.synchronize()
assert result is out
torch.testing.assert_close(result, torch.ones_like(result), rtol=1e-2, atol=2e-3)
print(tuple(result.shape), result.dtype, result.float().mean().item())
# (8, 8, 512), torch.bfloat16, 1.0
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 mega_mla_example.py
```

## Implementation Details

### Code Structure

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](__init__.py) | Exports runtime and AOT entries, cache clearing APIs, the operator class, and the sequence metadata type |
| [`mega_mla.py`](mega_mla.py) | Provides the PyTorch entry, manages per-stream workspaces and on-demand JIT caches, defines the Native precompilation configuration, and exports AOT variants through the shared compilation entry |
| [`impl/__init__.py`](impl/__init__.py) | Marks `impl` as the internal implementation package |
| [`impl/attention_inputs.py`](impl/attention_inputs.py) | Validates business tensors and prepares output, workspace, and kernel positional arguments |
| [`impl/attention_workspace.py`](impl/attention_workspace.py) | Computes offsets, sizes, and type views of GM workspace regions |
| [`impl/attention_geometry.py`](impl/attention_geometry.py) | Validates geometry parameters and selects head partitioning and the compressed cache decode strategy |
| [`impl/attention_sequence_inputs.py`](impl/attention_sequence_inputs.py) | Validates sequence parameters and describes sequence configuration and query metadata reusable across layers |
| [`impl/attention_sequence_filter.py`](impl/attention_sequence_filter.py) | On the device, combines sequence valid lengths, page tables, and query metadata to prepare valid indexes and write slots |
| [`impl/mega_mla_kernel.py`](impl/mega_mla_kernel.py) | Defines the three device entries and their Host launch functions, scheduling projection, cache update, gather, and attention |
| [`impl/qkv_projection.py`](impl/qkv_projection.py) | Implements Q/KV projection and split-K accumulation |
| [`impl/mxfp8_matmul.py`](impl/mxfp8_matmul.py) | Provides the tiling and matrix multiplication primitives used by MXFP8 projection |
| [`impl/rotary_position_embedding.py`](impl/rotary_position_embedding.py) | Implements RoPE for normal coefficients and compact coefficients |
| [`impl/paged_cache.py`](impl/paged_cache.py) | Maps in-request page numbers to physical page numbers when the device reads the cache |
| [`impl/cache_decode.py`](impl/cache_decode.py) | Dequantizes window FP8 and compressed FP4 cache records |
| [`impl/compressed_cache_gather.py`](impl/compressed_cache_gather.py) | Decodes the compressed cache by index and writes to the gather workspace |
| [`impl/attention_matmul.py`](impl/attention_matmul.py) | Implements BF16 QK and PV, and the shared Cube pipeline buffer allocation |
| [`impl/attention_pipeline.py`](impl/attention_pipeline.py) | Organizes small-K QK, online Softmax, PV, and ring buffer pipelines |
| [`impl/dual_cache_vector_attention.py`](impl/dual_cache_vector_attention.py) | Implements the vector-side attention computation on window and compressed paged caches |

`MegaMlaOp.run()` prepares business tensors, and at compilation `_compile_launch()` selects one device entry for the current configuration.
Basic calls go through `mega_mla` (27 tensor arguments), calls with sequence lengths go through `mega_mla_with_seqlens` (31),
and calls that export or reuse query metadata go through `mega_mla_with_metadata` (32). Each call launches only one of the entries,
and the three entries share `_mega_mla_body()` to complete projection, cache update, and attention.

### KV Cache Format and Numerical Computation

Each record is stored as "quantized data + BF16 scale", and K/V share the same record:

| Cache | Quantized Data | scale | Total Size |
| :--- | :--- | :--- | ---: |
| window | 512 E4M3 values, 512 B | One group per 32 values, 16 BF16 values in total | 544 B |
| Compressed KV | 512 E2M1 values, packed into 256 B | One group per 16 values, 32 BF16 values in total | 320 B |

After the cache scale is selected by E8M0 rules, it is stored as numeric BF16 at the end of the record. The low/high nibbles of FP4
correspond to adjacent even/odd elements. This cache scale format differs from the E8M0 dtype of projection weights.

RoPE rotates only the last 64 dimensions of Q/KV, and the first 448 dimensions keep the original values. Projection results are rounded to BF16 first, and then
RMSNorm is executed in FP32 with epsilon `1e-20`. After RoPE, Q is multiplied by `1/sqrt(512)`.
The RoPE and scaling results are rounded to BF16 separately.

### Pipeline and Memory Reuse

The Cube executes projection, QK, and PV; the Vector executes normalization, RoPE, KV encoding/decoding, index processing, and Softmax.
Projection and compressed KV decoding overlap when scheduling conditions are met. Small tokens assign work by the actual core count.
Some H64 configurations use the Cube/Vector pipeline with QK/PV sharing L1 KV.

| `cmp_decode_strategy` | Behavior |
| :--- | :--- |
| `predecode` | Fully decodes the compressed cache first, and then selects KV by index |
| `indexed` | Reads and decodes only the compressed records selected by index |
| `auto` | Selects by token/head count, index width, cache capacity, and core count |

For the specific conditions, see [`attention_geometry.py`](impl/attention_geometry.py).
The two paths use the same inputs and cache formats.

Functions cache internal launchers by thread, device, stream, and tensor specification, and each stream uses an independent workspace.
Compilation artifacts are reused within the same thread and device. Indexes, page tables, lengths, and business data are re-read each time.
Weight preparation, first compilation, and workspace allocation should be outside the timing loop, and warm up with the same specification before graph capture.
To release function caches of the current thread, import and call `clear_caches()` from the same package root. The function waits for the related
streams to complete. Before clearing, first destroy captured computation graphs that reference these workspaces.

### Cross-Layer Query Metadata

Set `return_sequence_metadata=True` to export the Query metadata of the current inference step. Later layers reuse it through
`sequence_metadata=metadata`, replacing `cu_seqlens_qo/seqused_q`. The two kinds of inputs must not be provided at the same time.
Each layer must still pass its own KV lengths, indexes, page tables, TopK lengths, and write positions.

Metadata has independent storage. Regenerate it after entering the next inference step, request reordering, or Query length changes.
When used across streams, the caller establishes the dependencies.

## Accuracy Verification

The tests use an independent PyTorch reference, covering projection and MX scales, cache encoding/decoding, paging and sequence lengths,
invalid indexes, metadata reuse, different head/token configurations, and repeated calls. The tests keep cache/gather
byte-by-byte comparison and projection tail block boundary checks.

Run from the repository root directory:

```bash
python3 -m pytest -q test/attention/mega_mla -m 'not npu and not ascendc_toolchain'
python3 -m pytest -q test/attention/mega_mla -m ascendc_toolchain
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m pytest -q test/attention/mega_mla -m npu
```

For test dependencies, coverage, and performance collection methods, see
[test description](../../../test/attention/mega_mla/README_en.md).

## Performance Testing

The existing test entry provides performance collection for normal execution and graph replay, and supports applying cache pressure before each call:

```bash
python3 test/attention/mega_mla/test_mega_mla.py benchmark \
  --tokens 8 --heads 16 --k 640 --warmup 10 --repeat 50 --pressure-mib 256 --graph
```

For the commands to collect device time with msprof, see the test description. When comparing results, keep the device, software versions, input specifications,
warmup count, and cache pressure consistent. Device timing does not include weight preparation and first compilation.

### Execution and Resource Constraints

The zero rows used by invalid KV are initialized inside the kernel by the AIV of P0 and published to all consumers through B0. Host preparation does not run a zeroing kernel.
The A, scale-A, and atomic outputs of P1 are trimmed by the valid M row count, supporting T>64 with M tail blocks.
Batch Softmax selects the row batch by deducting a 16 KiB margin from the current UB capacity. The margin is used for allocation alignment, synchronization scratch, and compiler temporary resources.
FP4 unrolling of 1/2/4 reuses the same scale preparation helper, and the data decoding order stays consistent with each unroll width.

The optional environment variable QBMM_MX_L2_SIZE_BYTES is the L2 bypass threshold (bytes) of the MXFP8 matrix multiplication, read at construction.
The default value is 134217728. Missing, non-integer, or non-positive values use the default and do not affect module import.
