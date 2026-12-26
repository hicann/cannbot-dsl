# GroupSync.acquire（试验）

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

写入方在写入第`q`轮的数据前调用`acquire(q)`。首次使用一块缓冲区时可直接写入。再次使用这块缓冲区时，需等上一次使用它的读取方全部调用[release](./release.md)。

## 函数原型

```python
acquire(q: int | ScalarValue, *, blocking: bool = True) -> GroupSyncTicket | tuple[ScalarValue, GroupSyncTicket]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `q` | 输入 | 从0开始的轮次编号，支持整数常量和设备端整数。第`q`轮使用编号为`q % depth`的缓冲区。 |
| `blocking` | 输入 | 可选的编译期布尔值。默认为`True`，等待缓冲区可以写入。设为`False`时只检查一次，立即返回。 |

## 返回值说明

| 调用方式 | 返回值说明 |
| --- | --- |
| `ticket = sync.acquire(q)` | 等到可以写入时返回`ticket`。 |
| `ready, ticket = sync.acquire(q, blocking=False)` | 立即返回`(ready, ticket)`。`ready`为真时可以写入。若为假，暂时不能写入数据，请忽略本次返回的`ticket`，稍后重试。 |

`ticket`是`GroupSyncTicket`对象。`ticket.slot`表示本轮写入的缓冲区编号，`ticket.round`表示轮次`q`。写入完成后，将这个对象传给[commit](./commit.md)。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 在核函数的VF区域外调用。各参与核应按相同的轮次顺序使用同一块缓冲区。
- 使用同一个[GroupSync](./group-sync.md#约束说明)对象调用`acquire`和`commit`。每个`ticket`只能用于一次`commit`。
- 不能将`ticket`写入内存或作为参数传给单独编译的函数。在循环中使用时，不能将它传到下一次迭代。

## 调用示例

`depth=1`时，第0轮和第1轮使用同一块缓冲区。写入方在读取方调用`release`前后各检查一次能否写入第1轮的数据。

为演示两次检查的区别，本例在一个核上依次执行双方的同步操作。`workspace`是保存同步计数器的GM工作空间。`result`记录两次检查的结果，预期为`[0, 1]`，表示第一次还不能写入第1轮的数据，第二次可以。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def check_slot(workspace, result):
    sync = cbd.GroupSync(workspace, depth=1, producers=1, consumers=1)
    write_ticket = sync.acquire(0)
    sync.commit(write_ticket)
    cbd.data_barrier(scope="gm")
    read_ticket = sync.wait(0)

    # 第 0 轮还未读完，暂时不能写入第 1 轮的数据。
    before, _ = sync.acquire(1, blocking=False)
    cbd.scalar.vec_store_bypass(result.ptr(0), cbd.dtypes.int32(before))
    cbd.data_barrier(scope="gm")

    # 通知写入方第 0 轮已读完，再检查能否写入第 1 轮的数据。
    sync.release(read_ticket)
    cbd.data_barrier(scope="gm")
    after, next_write_ticket = sync.acquire(1, blocking=False)
    cbd.scalar.vec_store_bypass(result.ptr(1), cbd.dtypes.int32(after))
    if after:
        cbd.data_barrier(scope="gm")
        sync.commit(next_write_ticket)


@cbd.host
def run(workspace, result):
    check_slot[1](workspace, result)


def main():
    workspace = torch.zeros(16, dtype=torch.int64, device="npu")
    result = torch.full((2,), -1, dtype=torch.int32, device="npu")
    run(workspace, result)
    torch.npu.synchronize()
    assert result.cpu().tolist() == [0, 1]
    print("GroupSync.acquire example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
GroupSync.acquire example passed
```
