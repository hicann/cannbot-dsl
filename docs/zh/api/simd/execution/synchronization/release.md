# GroupSync.release（试验）

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

读取方完成一次读取后调用`release`，将本轮的读取完成次数加1。达到`consumers`指定的次数后，写入方就可以复用这块缓冲区。

## 函数原型

```python
release(ticket: GroupSyncTicket) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `ticket` | 输入 | 同一[GroupSync](./group-sync.md)对象的[wait](./wait.md)返回的`GroupSyncTicket`对象。`ticket.slot`指定缓冲区编号，`ticket.round`指定轮次。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 在核函数的VF区域外调用。调用`release`前，须保证本轮对这块缓冲区的读取已完成。
- `wait`和`release`一一对应。不要对同一个`ticket`重复调用`release`。
- 如果使用`ready, ticket = sync.wait(q, blocking=False)`，只有`ready`为真时，才能读取数据并调用`sync.release(ticket)`。

## 调用示例

本例只使用一块缓冲区，每轮只需一次`release`。读取方调用`wait(0)`后，写入方仍不能覆盖第0轮的数据。读取方调用`release`后，写入方才可以写入第1轮的数据。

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
    print("GroupSync.release example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
GroupSync.release example passed
```
