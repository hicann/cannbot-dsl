# GroupSync.commit（试验）

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

写入方完成一次写入后调用`commit`，将本轮的写入完成次数加1。达到`producers`指定的次数后，读取方就可以读取本轮数据。

## 函数原型

```python
commit(ticket: GroupSyncTicket) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `ticket` | 输入 | 同一[GroupSync](./group-sync.md)对象的[acquire](./acquire.md)返回的`GroupSyncTicket`对象。`ticket.slot`指定缓冲区编号，`ticket.round`指定轮次。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 在核函数的VF区域外调用。调用`commit`前，须保证写入已完成，且数据对读取方可见。
- `acquire`和`commit`一一对应。不要对同一个`ticket`重复调用`commit`。
- 如果使用`ready, ticket = sync.acquire(q, blocking=False)`，只有`ready`为真时，才能写入数据并调用`sync.commit(ticket)`。

## 调用示例

本例每轮只需一次`commit`。写入方调用`acquire(0)`后，读取方仍不能读取第0轮的数据。写入方调用`commit`后，读取方才可以读取。

为演示两次检查的区别，本例在一个核上依次执行双方的同步操作。`workspace`是保存同步计数器的GM工作空间。`result`记录两次检查的结果，预期为`[0, 1]`，表示第一次还不能读取第0轮的数据，第二次可以。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def check_slot(workspace, result):
    sync = cbd.GroupSync(workspace, depth=1, producers=1, consumers=1)
    write_ticket = sync.acquire(0)

    # 写入方还未调用 commit，第一次检查返回 False。
    before, _ = sync.wait(0, blocking=False)
    cbd.scalar.vec_store_bypass(result.ptr(0), cbd.dtypes.int32(before))
    cbd.data_barrier(scope="gm")

    # 写入方调用 commit 后，第二次检查返回 True。
    sync.commit(write_ticket)
    cbd.data_barrier(scope="gm")
    after, read_ticket = sync.wait(0, blocking=False)
    cbd.scalar.vec_store_bypass(result.ptr(1), cbd.dtypes.int32(after))
    if after:
        cbd.data_barrier(scope="gm")
        sync.release(read_ticket)


@cbd.host
def run(workspace, result):
    check_slot[1](workspace, result)


def main():
    workspace = torch.zeros(16, dtype=torch.int64, device="npu")
    result = torch.full((2,), -1, dtype=torch.int32, device="npu")
    run(workspace, result)
    torch.npu.synchronize()
    assert result.cpu().tolist() == [0, 1]
    print("GroupSync.commit example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
GroupSync.commit example passed
```
