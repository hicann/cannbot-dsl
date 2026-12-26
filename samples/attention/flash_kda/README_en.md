# FlashKDA

Dependency version: CANNBot-DSL 0.8.0, targeting Ascend 950PR&950DT series products.

A Kimi Delta Attention prefill fusion operator based on CANNBot-DSL, with one implementation shared by training and inference:

- `flash_kda` is the public entry of the operator and always returns `(out, final_state, chunk_states)`.
- `flash_kda_metadata` is the public API for generating scheduling metadata. Set `enable_grad` to match the running mode of the main operator: False for inference and True for training.
- The running mode is determined by `torch.is_inference_mode_enabled()`. `torch.no_grad()` does not switch to the inference branch. Training forward is currently supported, and automatic backward is not yet implemented.

All implementation files are located in this directory:

- [`flash_kda.py`](flash_kda.py): Public operator entry and internal forward implementation.
- [`flash_kda_metadata.py`](flash_kda_metadata.py): Host template selection, AICPU metadata generation, and decoding.
- [`flash_kda_staged.py`](flash_kda_staged.py): Staged scheduling by chunk group, exchanging stage results through the workspace.
- [`flash_kda_persistent.py`](flash_kda_persistent.py): One core continuously processes the chunks of sequence heads, keeping the recurrent states resident.
- [`flash_kda_validation.py`](flash_kda_validation.py): Parameter and scheduling validation shared by the main entry, metadata, and Meta/FakeTensor.

## Description

Fuses on demand row-level L2 normalization of Q/K, gate activation, and beta sigmoid. Sequences are split into chunks of 64 tokens. Within a chunk, the causal QK matrix and the lower triangular inverse matrix are constructed, and the FP32 state is then recurrent across chunks. Unaligned tail blocks and GQA are supported. In training mode, caches required for backward are generated according to the switches.

In the following, $Q,K$ denote the inputs after normalization according to the switches, and $g,\beta$ denote the values after the corresponding activations. Each chunk independently accumulates the log decay. Let

$$
G_t=\sum_{i=0}^{t}g_i,\quad \gamma_t=\exp(G_t),\quad
\tilde K=\gamma\odot K,\quad \bar K=\gamma^{-1}\odot K,\quad
\tilde Q=\operatorname{scale}\cdot(\gamma\odot Q).
$$

The intra-block solution is

$$
T_c=\operatorname{stril}\!\left(\operatorname{diag}(\beta)\tilde K\bar K^\top\right),\quad
A_c=(I+T_c)^{-1},\quad
U=A_c\operatorname{diag}(\beta)V,\quad
W=A_c\operatorname{diag}(\beta)\tilde K,
$$

$$
M_{qk}=\operatorname{tril}(\tilde Q\bar K^\top),\quad
K_{\mathrm{restored},t}=\exp(G_{\mathrm{last}}-G_t)\odot K_t.
$$

$\operatorname{stril}$ takes the strict lower triangle, and $\operatorname{tril}$ keeps the lower triangle and the diagonal. Let the dimensions of the chunk entry state $H_c$ be $D_v\times D_k$, consistent with the public state tensor, and let $H_0=$ `initial_state`. Then

$$
V_{\mathrm{new}}=U-WH_c^\top,\qquad
O_c=\tilde QH_c^\top+M_{qk}V_{\mathrm{new}},
$$

$$
H_{c+1}=H_c\operatorname{diag}(\gamma_{\mathrm{last}})
       +V_{\mathrm{new}}^\top K_{\mathrm{restored}}.
$$

The internal training caches `Aqk`, `Akk`, `w`, `u`, and `v_new` correspond to $M_{qk}$, $A_c$, $W$, $U$, and $V_{\mathrm{new}}$ respectively. `qg` corresponds to $\gamma\odot Q$ without the scale multiplication, `kg` corresponds to $K_{\mathrm{restored}}$, and `g_cumsum` corresponds to $G$. The public `chunk_states` stores the entry state $H_c$ of each chunk and is returned according to the switch only in inference mode. Training caches are managed internally by the implementation and are not returned through public APIs. See Return Value for the public return items. States use FP32 recurrence.

Based on the layout, valid lengths, `enable_grad`, and scheduling configuration, the Host entry of metadata uses the original cost model to automatically select the staged/persistent template and the grouping limit. The AICPU generates the scheduling table based on the selection result. The two templates share the public API and cache layout. The public metadata API does not accept `template`. Targeted template tests use internal build functions; see the test cases in the same repository.

## Quick Start

Set `export PYTHONPATH="$PWD/samples/attention:$PYTHONPATH"` in the repository root directory and then run. The following uses the BNSD layout, the full sequence length, and default scaling values:

```python
import torch
import torch_npu

from flash_kda.flash_kda import flash_kda
from flash_kda.flash_kda_metadata import flash_kda_metadata

B, Nqk, Nv, S, D = 1, 1, 2, 65, 128
q = torch.randn(B, Nqk, S, D, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(B, Nv, S, D, device="npu", dtype=torch.bfloat16)
g = torch.randn_like(v)
beta = torch.randn(B, Nv, S, device="npu", dtype=torch.float32)
initial_state = torch.zeros(B, Nv, D, D, device="npu", dtype=torch.float32)
A_log = torch.zeros(Nv, device="npu", dtype=torch.float32)
dt_bias = torch.zeros(Nv, D, device="npu", dtype=torch.float32)

# Inference: explicitly enter inference_mode and generate inference metadata.
with torch.inference_mode():
    metadata = flash_kda_metadata(
        batch_size=B, nheads_qk=Nqk, nheads_v=Nv, seqlens=S,
        enable_grad=False, layout="BNSD",
    )
    out, final_state, chunk_states = flash_kda(
        q, k, v, g, beta, metadata, initial_state, A_log, dt_bias,
        layout="BNSD", output_final_state=True,
        return_intermediate_states=True,
    )

# Training: use the same flash_kda entry outside inference_mode.
metadata = flash_kda_metadata(
    batch_size=B, nheads_qk=Nqk, nheads_v=Nv, seqlens=S,
    enable_grad=True, layout="BNSD",
)
out, final_state, chunk_states = flash_kda(
    q, k, v, g, beta, metadata, initial_state, A_log, dt_bias,
    layout="BNSD", output_final_state=True,
)
assert chunk_states is None
```

## Parameters

The public signature of `flash_kda`:

```python
def flash_kda(
    q, k, v, g, beta, metadata,
    initial_state=None, A_log=None, dt_bias=None,
    cu_seqlens=None, seqused=None, *,
    scale=128 ** -0.5,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
): ...
```

`B` is the number of logical sequences, `Nqk` and `Nv` are the numbers of Q/K and Value heads, `S` is the stored sequence length, `T` is the total number of packed tokens, and `Dk=Dv=D=128`.

| Parameter | BNSD Shape / Value | Type | Required/Optional | Description |
|:---|:---|:---|:---|:---|
| `q`, `k` | `[B,Nqk,S,D]` | BF16 | Required | Query/Key; can be normalized in the kernel or pre-processed by the caller. |
| `v` | `[B,Nv,S,D]` | BF16 | Required | Value. |
| `g` | Same as `v` | BF16 / FP32 | Required | Raw gate or pre-processed log decay; FP32 inputs are converted to BF16. |
| `beta` | `[B,Nv,S]` | BF16 / FP32 | Required | Raw logits or pre-processed beta; in-kernel activation uses FP32 operands. |
| `metadata` | `[M]` | int32 Tensor | Optional | A valid scheduling tensor must be passed at call time. Omitting it raises TypeError, and explicitly passing None raises ValueError. |
| `initial_state` | `[B,Nv,Dv,Dk]` | FP32 | Optional | Can be None, in which case an all-zero state is used. A passed state must conform to the specifications. |
| `A_log` | `[Nv]` | FP32 / None | Conditionally Required | Required when the kernel activates the gate; can be None for external activation. |
| `dt_bias` | `[Nv,Dk]` | FP32 / None | Optional | Gate bias; None is treated as zero. |
| `cu_seqlens` | `[B+1]` | int32 / None | Conditionally Required | Prefix sum of valid lengths. Required for TND; the first item is 0 and the last item is T. |
| `seqused` | `[B]` | int32 / None | Optional | Valid length of each sequence. When cu is also provided, it must be consistent with adjacent differences. |
| `scale` | Defaults to `D ** -0.5` | float / None | Optional | When None is passed, the scaling is computed from the head dimension. |
| `output_final_state` | Defaults to False | bool | Optional | Controls whether to return the final state. |
| `return_intermediate_states` | Defaults to False | bool | Optional | Returns the entry state of each chunk only in inference and when True. |
| `use_qk_l2norm_in_kernel` | Defaults to True | bool | Optional | True executes L2Norm. In training, the internal implementation saves norm/rstd. |
| `use_gate_in_kernel` | Defaults to True | bool | Optional | When False, g is already activated, and `A_log`, `dt_bias`, and `lower_bound` are ignored. |
| `use_beta_sigmoid_in_kernel` | Defaults to True | bool | Optional | True executes sigmoid. In training, the internal implementation saves the activation results. |
| `allow_neg_eigval` | Defaults to False | bool | Optional | When True, the sigmoid beta is multiplied by 2; requires beta sigmoid to be enabled. |
| `disable_recompute` | Defaults to False | bool | Optional | Controls saving of intermediate caches for the training forward. When True, internal caches used to avoid recomputation are kept, and the public return items do not change. |
| `lower_bound` | Defaults to None, numeric range `[-5,0)` | int / float / None | Optional | When the gate is enabled, None uses -exp(A_log) × softplus(g + dt_bias), and a finite number uses the bounded sigmoid; ignored when the gate is disabled. |
| `layout` | `"BNSD"` / `"BSND"` / `"TND"` | str | Optional | Defaults to `TND`. |

For BSND, `q/k` is `[B,S,Nqk,D]`, `v/g` is `[B,S,Nv,D]`, and `beta` is `[B,S,Nv]`. For TND, they are `[T,Nqk,D]`, `[T,Nv,D]`, and `[T,Nv]` respectively.

`flash_kda_metadata` receives size attributes and optional length tensors to generate the scheduling metadata passed to `flash_kda`. The public signature:

```python
def flash_kda_metadata(
    cu_seqlens=None, seqused=None, *,
    batch_size, nheads_qk, nheads_v, seqlens,
    headdim_qk=128, headdim_v=128, enable_grad=False, layout="TND",
): ...
```

| Parameter | Shape / Value | Type | Required/Optional | Description |
|:---|:---|:---|:---|:---|
| `cu_seqlens` | `[B+1]` / None | int32 Tensor / None | Conditionally Required | Required for the TND layout; prefix sum of valid lengths, with the first item 0 and the last item T. Can be omitted for BNSD/BSND. The tensor must be contiguous and on the current NPU. |
| `seqused` | `[B]` / None | int32 Tensor / None | Optional | Valid length of each sequence. When `cu_seqlens` is also provided, it must be consistent with adjacent differences. The tensor must be contiguous and on the current NPU. |
| `batch_size` | `B >= 1` | int | Required (keyword) | Number of logical sequences. |
| `nheads_qk` | `1 <= Nqk <= Nv` | int | Required (keyword) | Number of Query/Key heads. |
| `nheads_v` | `Nv <= 96` and `Nv % Nqk == 0` | int | Required (keyword) | Number of Value heads. |
| `seqlens` | Positive integer | int | Required (keyword) | Stored length S for BNSD/BSND, or total token count T for TND. |
| `headdim_qk` | Defaults to 128, currently only 128 is supported | int | Optional | Query/Key head dimension. |
| `headdim_v` | Defaults to 128, currently only 128 is supported | int | Optional | Value head dimension. |
| `enable_grad` | Defaults to False | bool | Optional | False for inference and True for the training forward; keep consistent with the running mode of the main operator. |
| `layout` | `"BNSD"` / `"BSND"` / `"TND"` | str | Optional | Defaults to `"TND"`; keep consistent with the layout of the main operator. |

`seqlens` must be explicitly provided at call time: the stored length S for BNSD/BSND, and the total length T for TND. TND must pass contiguous INT32 `[B+1]` `cu_seqlens`. Padded layouts can use cu or `seqused` to specify valid lengths; when neither is passed, the valid length is S.

The given length tensors must be on the current NPU, and the generated metadata is also on the current NPU. The metadata and the main operator must use consistent length parameters. The main operator does not replace the `cu_seqlens` / `seqused` arguments based on metadata alone.

`enable_grad=False` is used for inference, and True is used for training. The main operator does not switch the running mode based on `enable_grad`. Regenerate the metadata after the mode, device, device valid core count, shape, layout, or valid length changes. Metadata can be reused under the same scheduling configuration. The real forward blocks to read back the metadata and the given length tensors and validates the sequence boundaries and scheduling of the current call. Meta/FakeTensor only performs static checks. Invalid parameters such as dimensions, lengths, contiguity, and GQA raise `ValueError`.

The sixth input `metadata` of the main operator can be passed by position or keyword. Omitting it raises `TypeError`, and explicitly passing None raises `ValueError: metadata is required`. Attributes from `scale` onward are passed by keyword. The signature default of `scale` is `128 ** -0.5`, and explicitly passing None still uses this scaling value.

## Return Value

`flash_kda` always returns the following three items, and disabled optional outputs are None:

```python
(out, final_state, chunk_states)
```

Let `J=ceil(S/64)` for BNSD/BSND, and the capacity of TND be `J=ceil(T/64)+B`:

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (shape) |
|:---|:---|:---|:---|:---|:---|
| `out` | Tensor | Required | Sequence output with the same layout as `v`; output values are undefined outside the valid sequence range marked by metadata. | bfloat16 | Same as `v` |
| `final_state` | Tensor or None | Optional | Returns the final recurrent state of each sequence when `output_final_state=True`, effective for both training and inference; does not modify `initial_state` in place. | float32 | `[B,Nv,Dv,Dk]` |
| `chunk_states` | Tensor or None | Optional | Entry state of each chunk; returned only in inference and when `return_intermediate_states=True`, and None in training. | float32 | BNSD/BSND: `[B,J,Nv,Dv,Dk]`; TND: `[J,Nv,Dv,Dk]` |

Non-None tensors are on the device of the inputs. State recurrence, `initial_state`, `final_state`, and the saved `chunk_states` all use FP32. Training intermediate caches are managed by the internal implementation and are not public return items.

For TND, chunk states locate the first slot of each sequence by `token_start//64 + logical_batch`, and the capacity may contain unused slots. Only valid sequences and valid chunk ranges are consumed. The invalid tail area of out is undefined. The internal out is 64-aligned, and the public out may be a non-contiguous view in unaligned scenarios.

`flash_kda_metadata` returns a one-dimensional int32 tensor `metadata` on the current NPU, with shape `[M]`, where M is determined by the scheduling capacity. Pass it as the sixth input of `flash_kda`.

## Constraints

- Supports Ascend 950PR&950DT series products, `Dk=Dv=128`, `B>=1`, and sequence lengths greater than 0. Supports BNSD, BSND, TND, and unaligned tail blocks.
- The current implementation supports GQA and requires `1 <= Nqk <= Nv <= 96` and `Nv % Nqk == 0`.
- Public inputs that participate in computation and validation must be contiguous. Device consistency among inputs is not validated. States, `A_log`, and `dt_bias` use FP32, and Q/K/V use BF16.
- The TND prefix sum starts at 0, ends at T, and strictly increases. The valid lengths of BNSD/BSND must be within `[1,S]`.
- Metadata must be generated by the companion modules in this directory and match the current layout, shape, length, running mode, and device valid core count. Use `flash_kda_metadata` to generate it. Old inference metadata from before the merge or metadata of other ABI versions must not be mixed.
- The chunk cache of TND is allocated with the capacity `ceil(T/64)+B`, and only the chunks actually used by each sequence are valid.

Custom parameter interception uniformly raises `ValueError`. Types, shapes, dtypes, devices, and contiguity of inputs that participate in computation are checked. The seven switches must strictly be bool, and `allow_neg_eigval=True` requires beta sigmoid to be enabled. `scale` can be None or a finite number, and bool is not accepted. Disabling outputs does not exempt the computation input checks.

The Host checks the specifications and content of length tensors, and the metadata device kernel also reports invalid lengths. The main entry reads the lengths and verifies the current call consistency of ABI4 metadata, and checks the specifications and accessible ranges of internal buffers before launch. Exceptions of the underlying device, allocation, compilation, and execution keep the original diagnostics.

## Verification and Testing

Run the tests of `flash_kda` and `flash_kda_metadata` in the repository root directory:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q \
    test/attention/flash_kda/
```

The default accuracy tolerance is `atol=rtol=5e-3`. `test/attention/flash_kda/test_flash_kda.py` directly calls the Python entries and checks the return contract, Meta outputs, and NPU forward accuracy.

The eager forward reads and validates lengths and metadata. When using an NPU graph, generate the metadata outside the graph, warm up with the same configuration, and then directly capture the public entry. Capturing uses the Host scheduling information already validated at generation.

```python
metadata = flash_kda_metadata(**metadata_args)
flash_kda(**inputs, metadata=metadata)
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    outputs = flash_kda(**inputs, metadata=metadata)

inputs["v"].copy_(next_v)
graph.replay()
```

From generating the metadata to the last replay, keep the original metadata and length tensors, and keep their content, shape, and scheduling configuration fixed. Regenerate the metadata and capture again when sequence boundaries change.

## Historical Performance Records

The following keeps the measurement records of the inference and training versions before the merge. The unified implementation has not been re-measured. The two record groups differ in dependency versions and cache handling.

### Inference Version

Measurement environment: Ascend 950PR, cannbotdsl 0.8.0, PyTorch 2.10.0, CANN 9.2.1, 32 AICs.

`B=1`, `Nqk=Nv=96`, `S=16384`, `Dk=Dv=128`, BF16 inputs, FP32 states, and automatic template routing.

Each round warms up 50 times and samples 40 times, 3 rounds in total. The following table shows the median of 120 device kernel Task Durations. Before each timing, 1 GiB of data is used for software L2 eviction followed by synchronization. L2 clearing, metadata generation, compilation, and host allocation times are not counted in the latency.

| Layout | Q/K/V Shape | Latency (μs) |
|:---|:---|---:|
| BNSD | `[1, 96, 16384, 128]` | 2455.312 |
| BSND | `[1, 16384, 96, 128]` | 2487.249 |
| TND | `[16384, 96, 128]` | 2484.931 |

### Training Forward Version

Measurement environment: Ascend 950PR, cannbotdsl 0.7.1, PyTorch 2.10.0, CANN 9.2.0, 32 AICs.

`B=1`, `Nqk=Nv=96`, `S=16384`, `Dk=Dv=128`, BF16 inputs, FP32 states, and automatic template routing.

The training forward in the original records enabled `disable_recompute=True` and `output_final_state=True`. Q/K normalization, gate activation, and beta sigmoid were completed in the kernel, with `allow_neg_eigval=False`. The intermediate state switch in the old records is now uniformly named `return_intermediate_states`. The current API publicly returns `chunk_states` only in inference mode.

Each round warms up 50 times and samples 40 times, 3 rounds in total. The following table shows the median of 120 device kernel Task Durations. No extra cache clearing was performed, and metadata generation, compilation, and host allocation times are not included.

| Layout | Q/K/V Shape | Latency (μs) |
|:---|:---|---:|
| BNSD | `[1, 96, 16384, 128]` | 6114.947 |
| BSND | `[1, 16384, 96, 128]` | 6451.615 |
| TND | `[16384, 96, 128]` | 6435.956 |
