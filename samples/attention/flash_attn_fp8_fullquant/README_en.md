# Flash Attention FP8 FullQuant

An FP8 full-quantization attention operator implemented based on CANNBotDSL. It supports GQA, PageAttention KV cache, full attention, and causal attention, targeting the Ascend NPU.

## Operator Introduction

The computation process:

$$
S = (Q_{fp8} @ K_{fp8}^{T}) \cdot deqQ \cdot deqK \cdot scale
$$

$$
P_{fp8} = cast_{fp8}(exp(S-m)), \qquad O = acc \cdot deqV / l
$$

Here `m`, `l`, and `acc` are updated online per KV block, representing the running maximum, the exponential sum, and the output numerator respectively. `acc` accumulates the max-corrected `P_fp8 @ V_fp8`. `quant_scale_p` controls the quantization magnitude of P through the maximum offset `-log(quant_scale_p)`, and the denominator uses the exponential sum before quantization.

| Features and Constraints | Description |
| :--- | :--- |
| mask_mode | `on`: bottom-right aligned causal; the KV length of each batch must not be less than the Q length. `off`: full attention; the KV tail block padding is still masked |
| Data types | Q/K/V/P: FP8 E4M3FN; dequantization scales: float32; output: float16 |
| Layout | Q/O support BNSD `[B,Nq,S1,D]` and TND `[T,Nq,D]`; S1 of BNSD must be a multiple of 128; K/V use a paged cache |
| GQA | Supported. `Nq` must be a multiple of `Nkv`; MHA when they are equal |
| D | 128 |
| Tiling | Q tile 128 rows, KV tile 256 rows, physical cache block 128 rows |
| Variable-length input | TND supports different batch lengths and non-full-block tails |
| Supported architecture | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

For implementation details, see [flash_attn_fp8_fullquant.py](flash_attn_fp8_fullquant.py). The Host tiling generates core partition ranges and sequence boundaries based on the shape, core count, and Host length parameters.

## Quick Start

Load the actually installed CANN environment, and ensure that the Python environment has CANNBotDSL, PyTorch, and torch_npu installed. Run in the repository root directory:

```bash
source /path/to/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/samples/attention/flash_attn_fp8_fullquant:$PYTHONPATH"
```

The following constructs BNSD inputs and two pages of KV cache and completes one call:

```python
import torch
import torch_npu
from flash_attn_fp8_fullquant import flash_attn_fp8_fullquant

B, Nq, Nkv, S1, S2, D = 1, 8, 2, 128, 256, 128
block_size = 128
fp8 = torch.float8_e4m3fn
torch.manual_seed(0)
q = torch.randn(B, Nq, S1, D)
k = torch.randn(B, Nkv, S2, D)
v = torch.randn(B, Nkv, S2, D)

# Q/K are quantized per token, and V is quantized per KV head; deq denotes dequantization scales.
deq_q = q.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448
deq_k = k.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448
deq_v = v.abs().amax(dim=(0, 2, 3), keepdim=True).clamp_min(1e-8) / 448
q8 = (q / deq_q).clamp(-448, 448).to(fp8)
k8 = (k / deq_k).clamp(-448, 448).to(fp8)
v8 = (v / deq_v).clamp(-448, 448).to(fp8)

# In this example, B=1 and S2=256, and the two pages are stored in order; the last 4 rows of each page are reserved.
k_cache = torch.zeros(2, Nkv, block_size + 4, D, dtype=torch.uint8)
v_cache = torch.zeros_like(k_cache)
for page in range(2):
    start, end = page * block_size, (page + 1) * block_size
    k_cache[page, :, :block_size] = k8[0, :, start:end].view(torch.uint8)
    v_cache[page, :, :block_size] = v8[0, :, start:end].view(torch.uint8)
    scale_bytes = deq_k[0, :, start:end, 0].contiguous().view(torch.uint8)
    k_cache[page, :, block_size:] = scale_bytes.reshape(Nkv, 4, D)
block_table = torch.tensor([[0, 1]], dtype=torch.int64)

output = flash_attn_fp8_fullquant(
    q8.npu(), k_cache.npu(), v_cache.npu(), block_table.npu(),
    deq_q.npu(), deq_v.reshape(Nkv).npu(),
    s1=S1, s2=S2, n_kv_heads=Nkv,
    layout="BNSD", mask_mode="on", quant_scale_p=1.0,
)
# output: [1, 8, 128, 128], torch.float16, on the NPU.
```

Key parameters of `flash_attn_fp8_fullquant()`:

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| `q_fp8` | — | FP8 Q; BNSD `[B,Nq,S1,D]` or TND `[T,Nq,D]` |
| `k_cache_u8` | — | uint8 packed K cache, `[num_blocks,Nkv,132,128]` |
| `v_cache_u8` | — | uint8 packed V cache, same shape as the K cache |
| `block_table` | — | int64 mapping from logical blocks to physical blocks, `[B,max_blocks]` |
| `deq_q` | — | float32 per-token dequantization scales of Q; BNSD `[B,Nq,S1,1]`, TND `[Nq,T,1]` |
| `deq_v` | — | float32 per-KV-head dequantization scales of V, `[Nkv]` |
| `s1` / `s2` | — | Maximum sequence lengths of Q / KV; for variable-length inputs, each must equal the maximum of the actual Q / KV lengths across batches respectively |
| `n_kv_heads` | — | Number of KV heads |
| `scale` | `1/sqrt(D)` | Attention score scaling factor |
| `block_dim` | `None` | Number of Cube cores to launch; automatically queried by default |
| `mask_mode` | `"on"` | `on`: bottom-right aligned causal; `off`: full attention |
| `layout` | `"BNSD"` | Layouts of Q and the output; supports `BNSD` and `TND` |
| `actual_seq` | `None` | TND only: Host integer list of cumulative Q end positions, without leading 0s |
| `actual_seq_kv` | `None` | Host integer list of KV lengths of batches; not a prefix sum |
| `quant_scale_p` | `1.0` | A finite positive number, or a single-element float32 Tensor; controls the quantization magnitude of P |
| Return value `output` | — | Same shape as Q, dtype float16, on the NPU |

### KV Cache and Variable-Length Input

- The first 128 rows of each K/V cache page store the byte views of FP8 data. The last 4 rows of a K page store the byte views of 128 FP32 K scales. The tail of a V page is reserved, and V scales are passed separately through `deq_v`.
- `block_table[b,i]` denotes the physical page number corresponding to the i-th logical page of batch `b`. The caller ensures that valid page numbers are within `[0,num_blocks)`.
- The Host validates only specifications such as the dtype and shape of tensors and does not read device tensor content. The caller ensures that the tensor form of `quant_scale_p` is finite and positive, and its log is computed on the device.
- TND concatenates Q tokens by batch. For example, if the Q lengths are `[119,181,131]`, then `T=431`, `actual_seq=[119,300,431]`, and `s1=181`. If the KV lengths are `[256,512,384]`, then `actual_seq_kv=[256,512,384]` and `s2=512`.

## Accuracy Testing

The test script is located at [test_flash_attn_fp8_fullquant.py](../../../test/attention/flash_attn_fp8_fullquant/test_flash_attn_fp8_fullquant.py). Run it in the repository root directory in the NPU environment:

```bash
python -m pytest test/attention/flash_attn_fp8_fullquant/test_flash_attn_fp8_fullquant.py -v -s
```

There are 16 accuracy cases, including 2 network shapes, 2 performance shapes, and 12 typical shapes. The cases cover full attention and bottom-right aligned causal attention under BNSD and TND, as well as equal-length and variable-length inputs, MHA/GQA/MQA, random page tables, Q/KV tail blocks, and scalar or tensor forms of `quant_scale_p`, and verify explicit `block_dim` (1, 2, 4, 8, 12, 16) and non-default `scale`.

The current test criteria are per-element `rtol=0.005` and `atol=2.5e-5`. The pass rate must not be lower than 99.5%, and the maximum normalized relative error of failed elements must be less than 10. See the test script for the detailed definitions.

## Performance Comparison

![FlashAttention FP8 FullQuant performance comparison](../../../docs/figures/flash_attn_fp8_fullquant.png)

The performance figure selects 2 network shapes, 6 typical shapes, and 2 performance shapes, and compares the main core time (µs) of CANNBotDSL and the CANN built-in FIA on Ascend 950DT. Cases are sorted by DSL time in ascending order, and variable-length cases are annotated with `max S1/S2` for the maximum Q and KV lengths across batches. Both sides use 32 Cube cores. Each side warms up 3 times, `msprof` collects 10 runs, and the minimum Task Duration is taken.
