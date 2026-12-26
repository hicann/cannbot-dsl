# 概述

## 同步控制概述

在Ascend 950PR&950DT系列产品上，计算单元和搬运单元可以并行执行。后一条指令开始执行时，前一条指令可能还在读写数据。存在数据依赖时，需要通过同步保证访问顺序。

### 核内同步与核间同步

- **核内同步**控制同一个矩阵计算核（AIC）或矢量计算核（AIV）内各执行单元的操作顺序。
- **核间同步**控制不同核之间的操作顺序。同一Block内的AIC与AIV之间的同步也属于核间同步。

下图展示Ascend 950PR&950DT系列产品上的计算单元、搬运单元和存储位置。

![Ascend 950PR&950DT系列产品上的计算单元、搬运单元和存储位置](../../../figures/npu_3510_hw_arch_sync.svg)

### 自动同步与手动同步

CANNBot-DSL支持核内和核间的[缓冲区自动同步](../../../../guide/programming/model/memory-model.md#自动同步的适用范围)。下表以常见的数据传递场景为例，说明哪些依赖由框架自动处理，哪些需要开发者手动插入同步指令。

| 同步范围 | 自动同步示例 | 手动同步示例 |
| --- | --- | --- |
| [核内同步](./intra-core/overview.md#如何选择核内同步方式) | 搬运与计算通过框架管理的同一块片上缓冲区传递数据 | 同一核内的不同流水通过全局内存（GM）工作区传递数据 |
| [核间同步](./inter-core-sync-overview.md#如何选择核间同步方式) | 同一Block内配对的AIC与AIV通过框架管理的UB或L1传递数据 | 不同核通过GM工作区传递数据 |

使用`Buffer`或`RingBuffer`管理片上缓冲区时，框架自动保证以下读写顺序，开发者无需为此手动插入同步指令。

- **写完后再读**。写入方完成本次写入后，读取方才能开始读取这批数据。
- **读完后再覆盖**。所有读取方都读完这批数据后，写入方才能复用这块缓冲区。

### 核内同步原理

#### 为什么需要核内同步

同一AIV上，Vector单元和DMA搬运单元可以并行执行。以矢量加法为例，输入和输出都要经过统一缓冲区（Unified Buffer，UB）。图中的编号与下面的步骤一一对应。

1. MTE2将输入从GM搬入UB。
2. Vector单元读取UB中的输入，将加法结果写入UB。
3. MTE3将结果从UB搬回GM。

![矢量加法数据流。GM经MTE2搬入UB，Vector单元从UB读取输入并写回结果，MTE3再将结果从UB搬回GM。](../../../figures/intra-core-vector-dataflow.svg)

下图按时间顺序展示三个单元的配合。MTE2写完输入后，Vector单元才能读取输入。Vector单元写完结果后，MTE3才能搬出结果。

![矢量加法的核内流水时序。Vector等待MTE2搬入数据，MTE3等待Vector写完结果。](../../../figures/intra-core-vector-timing.svg)

> [!NOTE]说明
> 在[矢量加法示例](../../../../guide/programming/model/vector/compute.md#矢量加法示例)中，搬入和计算共用输入缓冲区，计算和搬出共用输出缓冲区。框架自动处理图中的两处依赖。

#### 硬件流水

| 流水 | 典型操作 |
| --- | --- |
| `cbd.PIPE.S` | 标量计算与标量访存 |
| `cbd.PIPE.V` | Vector单元执行矢量计算 |
| `cbd.PIPE.M` | 矩阵计算 |
| `cbd.PIPE.MTE1` | 将L1中的操作数搬入L0A或L0B |
| `cbd.PIPE.MTE2` | 将GM数据搬入UB或L1 |
| `cbd.PIPE.MTE3` | 将UB数据搬出到GM |
| `cbd.PIPE.FIXPIPE` | 从L0C搬出矩阵计算结果 |

完整枚举见[PIPE](../../data-structures/pipeline.md)。

### 核间同步原理

#### 多核求和中的核间同步

以多核求和为例，每个AIV先对自己负责的数据求和，再通过原子加法将结果累加到GM的同一位置。

![各AIV将求和结果累加到GM，AIC等待所有AIV完成累加后读取总和](../../../figures/inter_core_sync_scenario_example.svg)

原子加法保证每次累加都生效，但一个AIV完成累加时，其他AIV可能仍在计算。AIC需要通过[BlockSync](./block-sync.md#选择同步场景)等待所有AIV完成累加，再从GM读取总和。

#### 核间同步控制模式

Mix算子同时包含矩阵计算和矢量计算。在Ascend 950PR&950DT系列产品上，Mix算子的AIC与AIV配比为1∶2，即每个Block包含一个AIC和两个AIV。下图展示四种硬件同步模式中参与同步的核。Block和子核的编号见[核间同步能力概述](./inter-core-sync-overview.md#支持的核间同步场景)。

![模式0、1、2、4对应的参与核和通知范围](../../../figures/3510_sync_control_mode_diagram.svg)

| 模式 | 同步范围 | `BlockSync`场景示例 |
| --- | --- | --- |
| 0 | 所有AIC或所有AIV之间的全核同步 | `all_cube_to_cube`、`all_vec_to_vec` |
| 1 | 同一Block内两个AIV之间的同步 | `block_vec_to_vec` |
| 2 | 同一Block内AIC与全部AIV之间的同步 | `block_cube_to_vec`、`block_vec_to_cube` |
| 4 | 同一Block内AIC与单个AIV之间的同步 | `block_cube_to_vec1`、`block_vec1_to_cube` |

各模式的同步原理见[关键特性说明](./key-features.md)。

## API列表

### 核内同步

| 接口 | 用途 |
| --- | --- |
| [vec_sync_notify](./vec-sync-notify.md)与[vec_sync_wait](./vec-sync-wait.md) | **多流水同步**。同一AIV内，目的流水等待源流水完成前序指令的读写操作 |
| [cube_sync_notify](./cube-sync-notify.md)与[cube_sync_wait](./cube-sync-wait.md) | **多流水同步**。同一AIC内，目的流水等待源流水完成前序指令的读写操作 |
| [vec_pipe_barrier](./vec-pipe-barrier.md)、[cube_pipe_barrier](./cube-pipe-barrier.md) | **单流水同步、全流水同步**。等待指定流水或本核所有流水的前序指令完成 |
| [data_barrier](./data-barrier.md) | **内存访问屏障**。等待本核标量单元完成此前对指定存储空间的访问 |
| [vmem_bar](../../compute/vector/synchronization/vmem-bar.md) | 在同一VF内，对访问重叠UB地址且存在数据依赖的矢量读写指令进行同步 |

多流水同步时，源流水完成前序操作后发出通知，目的流水等到通知后再执行后续操作。

SIMT线程之间的协作见[同步与内存栅栏](../../../simt/synchronization/index.md)。

### 核间同步

| 接口 | 用途 |
| --- | --- |
| [BlockSync](./block-sync.md) | 按`scenario`指定的范围进行核间同步。生产者调用[arrive](./block-sync-arrive.md)发送通知，消费者调用[wait](./block-sync-wait.md)等待通知 |
| [GroupSync（试验）](./group-sync.md) | 在GM工作空间`workspace`中记录各块缓冲区的写入和读取完成次数，支持多轮复用缓冲区 |

后续版本会废弃的同步接口及其替换方法见[其他同步接口](./other/overview.md)。
