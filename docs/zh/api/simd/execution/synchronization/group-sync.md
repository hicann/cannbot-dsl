# GroupSync（试验）

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

多个核共用一块缓冲区时，`GroupSync`用于控制读写顺序。所有写入方写完后，读取方才能读取数据。所有读取方读完后，写入方才能覆盖原有数据。

| 参与方 | 访问前 | 访问完成后 |
| --- | --- | --- |
| 写入方 | 调用[acquire](./acquire.md)等待缓冲区可写 | 调用[commit](./commit.md)通知读取方已写完 |
| 读取方 | 调用[wait](./wait.md)等待数据可读 | 调用[release](./release.md)通知写入方已读完 |

## 函数原型

```python
cbd.GroupSync(workspace: Tensor, *, depth: int | None = None, producers: int | None = None, consumers: int | None = None) -> GroupSync
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `workspace` | 输入/输出 | 用作工作空间的GM Tensor，只保存同步计数器。各核通过另行分配的数据缓冲区传递数据。 |
| `depth` | 输入 | 交替使用的数据缓冲区数量。 |
| `producers` | 输入 | 每轮写入方合计需要调用`commit`的次数。 |
| `consumers` | 输入 | 每轮读取方合计需要调用`release`的次数。 |

`depth`、`producers`和`consumers`均须显式指定为编译期正整数。

## 返回值说明

返回`GroupSync`对象。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 在核函数的VF区域外调用。
- `workspace`的起始地址须按64字节对齐，容量至少为`128 * depth`字节。调用方须在执行前将其清零，并在所有参与核完成前保留这块空间。
- 各核按相同的轮次顺序使用同一块缓冲区。每块缓冲区的写入和读取累计次数均不得超过`2**63 - 1`。

> [!CAUTION]注意
> `commit`和`release`只更新同步计数器。调用`commit`前，须确保写入已完成且数据对读取方可见。调用`release`前，须确保读取已完成。

## 调用示例

一个AIV依次写入1、2、3，另一个AIV按顺序读出并保存到`out`。两个AIV交替使用`data[0]`和`data[1]`。第三次写入要复用`data[0]`，因此必须等读取方读完1，才能写入3。

本例每轮写入和读取各一次，设置`producers=1`、`consumers=1`。两块缓冲区对应`depth=2`，所需的`workspace`为256字节。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def transfer(workspace, data, out):
    sync = cbd.GroupSync(workspace, depth=2, producers=1, consumers=1)
    if cbd.get_block_idx() == 0:
        for q in range(3):
            # slot 是本轮的缓冲区编号，三轮依次为 0、1、0。
            write_ticket = sync.acquire(q)
            cbd.data_barrier(scope="gm")
            cbd.scalar.vec_store_bypass(data.ptr(write_ticket.slot), cbd.dtypes.int32(q + 1))
            cbd.data_barrier(scope="gm")
            # data_barrier 等待标量写入完成，再通知读取方。
            sync.commit(write_ticket)
            cbd.data_barrier(scope="gm")
    else:
        for q in range(3):
            # 等本轮写入完成后，读取同一块缓冲区的数据。
            read_ticket = sync.wait(q)
            cbd.data_barrier(scope="gm")
            value = cbd.scalar.load_bypass(data.ptr(read_ticket.slot))
            cbd.scalar.vec_store_bypass(out.ptr(q), value)
            cbd.data_barrier(scope="gm")
            # 通知写入方本轮已读完，可以复用这块缓冲区。
            sync.release(read_ticket)
            cbd.data_barrier(scope="gm")


@cbd.host
def run(workspace, data, out):
    transfer[2](workspace, data, out)


def main():
    # 32 个 int64 元素共 256 字节，初始计数为 0。
    workspace = torch.zeros(32, dtype=torch.int64, device="npu")
    data = torch.empty(2, dtype=torch.int32, device="npu")
    out = torch.empty(3, dtype=torch.int32, device="npu")
    run(workspace, data, out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [1, 2, 3]
    print("group-sync example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
group-sync example passed
```
