# dim3

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

指定纯SIMT核函数的启动配置。`kernel[grid, block](...)`中，第一个`dim3`指定各维度的线程块数，第二个指定每个线程块在各维度的线程数。

纯SIMT核函数支持以下启动形式。

```python
kernel[grid, block](...)
kernel[grid, block, dyn_ub_buf](...)
```

| 启动配置项 | 说明 |
| --- | --- |
| `grid` | `dim3`对象，指定各维度的线程块数。 |
| `block` | `dim3`对象，指定每个线程块在各维度的线程数，线程总数须为1～1024。 |
| `dyn_ub_buf` | 可选，动态共享内存大小，单位为字节，默认值为0。须为Python整数，取值范围为0～`2**63 - 1`。 |

## 函数原型

```python
cbd.dim3(x: int = 1, y: int = 1, z: int = 1) -> dim3
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `x` | 输入 | x维的大小，默认为1。 |
| `y` | 输入 | y维的大小，默认为1。 |
| `z` | 输入 | z维的大小，默认为1。 |

## 返回值说明

返回`Dim3`对象。`dims.as_tuple()`按`(x, y, z)`的顺序返回三个维度的大小。例如，`cbd.dim3(8, 4).as_tuple()`返回`(8, 4, 1)`。

## 约束说明

- 各维度均为编译期正整数，最大为2³² − 1。每个线程块的线程总数`x * y * z`不能超过1024。
- 纯SIMT核函数在[vf](../../utils/decorators/vf.md)中省略`thread`。

## 调用示例

启动一个线程块，每行8个线程，共4行。每个线程将自己的线性编号写入对应位置。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def write_ids(out: cbd.Tensor):
    with cbd.vf(mode="simt"):
        x, y, z = cbd.simt.thread_idx()
        out[y, x] = y * 8 + x


@cbd.host
def run(out):
    write_ids[cbd.dim3(1), cbd.dim3(8, 4)](out)


out = torch.empty((4, 8), dtype=torch.int32, device="npu")
run(out)
assert out.cpu().tolist() == torch.arange(32).reshape(4, 8).tolist()
```
