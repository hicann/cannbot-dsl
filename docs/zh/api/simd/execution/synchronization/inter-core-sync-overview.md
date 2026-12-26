# 核间同步能力概述

一个核需要读取另一个核写入的数据时，读取方必须等待写入完成。如果多个核只访问各自独立的数据，就无需为这些访问进行核间同步。

## 如何选择核间同步方式

在Mix算子中，同一Block内配对的AIC与AIV通过`Buffer`或`RingBuffer`管理的UB或L1传递数据时，框架自动保证写完后再读、读完后再覆盖。详见[在计算阶段之间传递数据](../../../../guide/programming/model/cube-and-mix.md#在计算阶段之间传递数据)。

不同核通过全局内存（GM）工作区传递中间结果时，即使读写双方属于同一Block，也需要显式同步。可根据参与核的读写关系选择接口。

| 同步需求 | 接口 |
| --- | --- |
| 指定参与同步的核及通知方向，读取方等待所有相关核写完数据 | [BlockSync](./block-sync.md)通过`arrive`发送通知，通过`wait`等待通知 |
| 多轮计算复用一组缓冲区，需要分别记录每块缓冲区何时可读、何时可再次写入 | [GroupSync（试验）](./group-sync.md)按轮次统计写入和读取的完成次数 |
| AIV等待其他核更新GM中的标志 | [vec_busy_wait](./vec-busy-wait.md)轮询指定的GM元素，直到标志满足要求 |
| Mix核函数中，下一阶段需要在所有核完成前一阶段后重新分配片上空间 | [stage_boundary_reset](./stage-boundary-reset.md)等待全部参与核，再重置片上资源的分配起点 |

> [!NOTE]说明
> `BlockSync`的一次通知只保证一个方向的执行顺序。读取方等到所有写入方发出通知后，可以开始读取。复用同一块工作区时，可由读取方在读完后反向通知写入方，避免覆盖仍在使用的数据。

## 支持的核间同步场景

在Ascend 950PR&950DT系列产品上，Mix算子的每个Block包含一个AIC和两个AIV。图中每个灰色区域表示一个Block。同一Block内的三个核共用一个Block编号，两个AIV的子核编号分别为0和1。

![Mix算子的Block编号与AIV的子核编号](../../../figures/block_subblock_relationship_3510.svg)

`BlockSync`的`scenario`参数指定同步范围和通知方向。以AIV写入、AIC读取为例，AIC需要本Block内两个AIV的全部结果时，选择`block_vec_to_cube`。只需要其中一个AIV的结果时，选择`block_vec0_to_cube`或`block_vec1_to_cube`。

下表列出四种硬件同步模式及对应的`BlockSync`场景。

| 同步范围 | 硬件模式 | 同步过程 | `BlockSync`场景 |
| --- | --- | --- | --- |
| 所有AIC或所有AIV之间的全核同步 | 模式0 | 每个参与核发送一次通知，并等待所有参与核完成前序操作 | `all_cube_to_cube`、`all_vec_to_vec` |
| 同一Block内两个AIV之间的同步 | 模式1 | 两个AIV各发送一次通知，均等待本Block内两个AIV完成前序操作 | `block_vec_to_vec` |
| 同一Block内AIC与全部AIV之间的同步 | 模式2 | AIC通知一次，两个AIV各等待一次。反向同步时，两个AIV各通知一次，AIC等待一次 | `block_cube_to_vec`、`block_vec_to_cube` |
| 同一Block内AIC与单个AIV之间的同步 | 模式4 | 每个场景中，AIC只与指定的AIV同步。发送核通知一次，接收核等待一次 | `block_cube_to_vec0`、`block_cube_to_vec1`、`block_vec0_to_cube`、`block_vec1_to_cube` |

各模式的执行时序见[关键特性说明](./key-features.md)。
