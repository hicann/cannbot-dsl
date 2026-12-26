# GroupMatmul

This is the non-quantized GroupedMatmul (grouped matmul) operator implemented based on CANNBot-DSL, which supports float16 and bfloat16 data types and targets Ascend NPUs.

## Operator Description

Computation formula (where `g` is the group count and `i=1...g`):

$$
y_i[m_i, n_i] = x_i[m_i, k_i] \times weight_i[k_i, n_i]
$$

Grouping methods:

- M-axis grouping (group_type=0): `group_list` divides the M axis into g groups, with the same `k_i` and `n_i` for all groups and possibly different `m_i`;
- K-axis grouping (group_type=2): `group_list` divides the K axis into g groups, with the same `m_i` for all groups and possibly different `k_i`;
- No grouping (group_type=-1): `m_i`, `k_i`, and `n_i` can all differ across groups.

Supported scenarios ("single/multiple" refers to the tensor count in the tensorlist):

| Scenario | group_type | x | weight | y | split_item | group_list |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| S1 | -1 | Multiple `[m_i, k_i]` | Multiple 2-D | Multiple | 0/1 | Must be None |
| S2 | 0 | Single `[M, K]` | Single 3-D `[G, K, N]` | Single | 2/3 | Required |
| S3 | 0 | Single `[M, K]` | Multiple 2-D | Single | 2/3 | Required |
| S4 | 0 | Multiple `[m_g, K]` | Multiple 2-D | Single | 2 | Optional |
| S5 | 2 | Single transposed `[M, K_total]` | Single `[K_total, N]` | Single 3-D | 2/3 | Required |
| S6 | 2 | Single transposed `[M, K_total]` | Multiple 2-D | Multiple | 0/1 | Optional |

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | float16 and bfloat16 (x/weight/y are the same) |
| group_type | -1 (no grouping), 0 (M-axis grouping), and 2 (K-axis grouping) |
| group_list_type | 0 (cumsum) and 1 (count); when group_list is None, grouping is implicit by the first dimension of each group tensor |
| transpose | Determined by input views: weight supports transposed/non-transposed (the states of all groups must be consistent); SPLIT_K requires x to be a transposed view and weight non-transposed; in other scenarios x is not transposed |
| Inter-group Shape | M-axis grouping allows different M per group; K-axis grouping allows different K per group; S1 allows different M/K/N for each group; zero-size groups are supported |
| No Padding Design | In-kernel slicing and reading/writing follow the actual group boundaries, with no host-side padding or alignment constraints |
| Zero Materialization | The input tensorlist is passed to the kernel as-is, without cat/stack/contiguous |
| Multi-core Parallelism | Adaptive sliding-window multi-core scheduling + even-row N reversal, with count balancing loads across groups |
| L2 cache | Adaptively enabled or disabled based on matrix reuse (tail small groups determined group by group) |
| Supported Architectures | NPU ARCH 3510 (Ascend 950PR&950DT series products) |

Operator structure: the host-side `GmmTiling` derives baseM/baseN/baseK,
L1/L0 partitioning, and double buffer parameters; the device kernel
completes the per-tile GM→L1→L0A/L0B→MMAD→L0C→GM pipeline through `BlockMmad`, and `GmmKernel` uniformly schedules all scenarios, reading `group_list` in-kernel to iterate over groups,
slicing each group to the real M/K range, with `tile_slice` cropping tail tiles to dynamic group boundaries. For the implementation, see `group_matmul.py`.

## Quick Start

```python
import torch
import torch_npu

from group_matmul import group_matmul

dtype = torch.float16
M, K, N, G = 512, 1024, 256, 2

# SPLIT_M (S2 scenario): x is a single tensor, weight is a single 3-D tensor, and y is a single tensor
x = torch.randn(M, K, dtype=dtype).npu()                    # (M, K)
weight = torch.randn(G, N, K, dtype=dtype).npu()            # (G, N, K), transB
weight = weight.transpose(-1, -2)                           # transposed view (G, K, N)
group_list = torch.tensor([256, 512], dtype=torch.int64).npu()  # cumsum

y = group_matmul([x], [weight], group_list=group_list,
                 group_type=0, group_list_type=0, split_item=2)
# y: List[Tensor], length 1, y[0] is (M, N)
```

```python
# SPLIT_K (S5 scenario): x is a single transposed-view tensor, weight is a single 2-D tensor, and y is a single 3-D tensor
K_total, M, N = 384, 128, 256
k_groups = [192, 128, 64]                                   # K of each group

x = torch.randn(K_total, M, dtype=dtype).npu()              # (K_total, M)
x = x.transpose(-1, -2)                                     # transposed view (M, K_total)
weight = torch.randn(K_total, N, dtype=dtype).npu()         # (K_total, N)
group_list = torch.tensor([192, 320, 384], dtype=torch.int64).npu()

y = group_matmul([x], [weight], group_list=group_list,
                 group_type=2, group_list_type=0, split_item=3)
# y: List[Tensor], length 1, y[0] is (G, M, N), and slice g is x[:, k_g slice] @ weight[k_g slice]
```

```python
# multiple x and multiple weight (S4 scenario): group_list can be omitted, with implicit grouping by the first dimension of each x
K, N = 512, 256
m_list = [128, 100]

x = [torch.randn(m, K, dtype=dtype).npu() for m in m_list]
weight = [torch.randn(K, N, dtype=dtype).npu() for _ in m_list]

y = group_matmul(x, weight, group_type=0, split_item=2)
# y: List[Tensor], length 1, y[0] is (sum(m_list), N)
```

Parameters of `group_matmul()`:

| Parameter | shape | dtype | Description |
| :--- | :---: | :---: | :--- |
| `x` | List[Tensor], see the scenario table | float16/bfloat16 | Input matrix list |
| `weight` | List[Tensor], see the scenario table | float16/bfloat16 | Weight matrix list |
| `group_list` | (G,) | int64 | Group list, cumsum (type 0) or count (type 1); must be None in S1, and can be omitted in S4/S6 |
| `group_list_type` | - | int | 0 (cumsum) or 1 (count) |
| `group_type` | - | int | -1 (no grouping), 0 (M-axis grouping), or 2 (K-axis grouping) |
| `split_item` | - | int | 0/1 (multiple output tensors) or 2/3 (single output tensor) |
| `output_dtype` | - | dtype | None or x.dtype |
| Return Value `y` | List[Tensor] | float16/bfloat16 | Always a list: split_item 0/1 returns G tensors; 2/3 returns a list of length 1 (the SPLIT_K element is 3-D `[G, M, N]`) |

## Precision Testing

The test code resides in `test/matmul/grouped_matmul/test_group_matmul.py`, driven by pytest, and the run command is as follows:

```bash
pytest test/matmul/grouped_matmul/test_group_matmul.py -v
```

The tests contain 13 test cases: 3 normal scenarios (S3/S5/S6, aligned), 3 network shapes (MoE expert matmul, with unaligned token counts of each expert
), 6 typical shapes (different K/N per group, uneven grouping, count-type group_list,
and zero-size groups), and 1 performance shape.

## Performance Data

The following is the performance comparison of the group_matmul operator implemented based on CANNBot-DSL and the GroupedMatmul
operator built into the 9.1.0 CANN package on some test cases:

![group_matmul_perf_compare](../../../figures/group_matmul.png)
