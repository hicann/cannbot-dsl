# mega_mla 与 mega_mla_continuous

支持 Ascend 950PR&950DT系列产品（NPU ARCH 3510）及配套 PyTorch/torch_npu。Native wheel 要求 CANNBotDSL ≥ 0.8.5。
hidden size 为5120，Query LoRA rank 为1280，head dimension 为512。
T 为本次展平 Query 数；等长请求按 T=B*S，packed 请求通过边界描述。

本文分别介绍稀疏 MLA 和连续 KV 两种入口，编包沿用[仓库 Native 流程](../../../packaging/README.md)。

## 第一章：原始 MLA（mega_mla）

### 输入输出与计算范围

支持 H=8/16/64、正整数 T。输入是投影前的 BF16 `[T,5120]`，或上游已量化的 E4M3
`[T,5120]` 加 E8M0 scale；返回 BF16 `[T,H,512]`，并原地更新 window cache。

```text
X → 输入 MX 量化（预量化输入跳过）
  ├─ WqA → Q RMSNorm/MX 量化 → WqB → Query RoPE
  └─ WKV → KV RMSNorm → RoPE/MX 量化 → 写入 window cache
两路索引与有效长度 → window FP8 / compressed FP4 读取、反量化
QK → online Softmax（含 sink）→ PV / partial 合并 → [T,H,512]
```

计算范围包括本次 WKV 生成、window 更新及两路 Attention；输出投影由调用方另行执行。
compressed cache 的生成与索引选择由上游完成，算子消费调用方给定的候选，不自动生成因果 mask。
compressed cache 只读，window cache 可读写。无有效 KV 或无效 Query 的输出为零。

### 接口与参数

| 入口 | 用途 |
| :--- | :--- |
| `mega_mla(**inputs, **options)` | 从输入 shape 推导几何参数的函数入口 |
| `MegaMlaOp(...).run(**inputs, **options)` | 显式配置核数、head 数和 cache 参数的对象入口 |
| `get_workspace_size(...)` | 查询稀疏入口 workspace 字节数，不分配设备内存 |
| 各入口模块的 `clear_caches()` | 清理函数入口创建的缓存；先销毁引用入口的计算图 |

`T` 为展平 Query 数；`Pw/Pc` 为两路页大小；`Kw/Kc`
为索引列容量；`Nw/Nc` 为物理页数。所有张量须位于同一 NPU；除 NZ 权重和 cache
页间 stride 外均采用连续 ND。计数参数不得为 bool。

#### 必选输入

| 参数 | shape | dtype / 布局 | 说明 |
| :--- | :--- | :--- | :--- |
| `hidden_states` | `[T,5120]` | `bfloat16`，或提供 scale 时为 `float8_e4m3fn` | 输入激活 |
| `query_norm_weight` | `[1,1280]` | `float32` | Q RMSNorm 权重 |
| `kv_norm_weight` | `[1,512]` | `float32` | KV RMSNorm 权重 |
| `query_down_proj_weight` | 逻辑 `[1280,5120]` | `float8_e4m3fn`，NZ | WqA 权重 |
| `kv_proj_weight` | 逻辑 `[512,5120]` | `float8_e4m3fn`，NZ | WKV 权重 |
| `query_up_proj_weight` | 逻辑 `[H*512,1280]` | `float8_e4m3fn`，NZ | WqB 权重 |
| `query_down_proj_scale` | `[1280,80,2]` | `float8_e8m0fnu` | WqA MX scale |
| `kv_proj_scale` | `[512,80,2]` | `float8_e8m0fnu` | WKV MX scale |
| `query_up_proj_scale` | `[H*512,20,2]` | `float8_e8m0fnu` | WqB MX scale |
| `k_cache` | `[Nw,Pw,1,544]` | `uint8`，页内连续 | 可读写的 window cache |
| `extra_k_cache` | `[Nc,Pc,1,320]` | `uint8`，页内连续 | 只读的压缩 KV cache；已验证 Pc=64/128 |
| `indices_in_kvcache` | `[>=T,Kw]` | `int32` | window 索引 |
| `extra_indices_in_kvcache` | `[>=T,Kc]` | `int32` | 压缩 KV 索引 |
| `attn_sink` | `[1,H]` | `float32` | 每个 head 的 sink 分数 |
| `rope_cos`、`rope_sin` | 各 `[>=T,32]` | `float32` | 当前 token 已选好的 32 对 RoPE 系数 |
| `window_cache_slots` | `[>=T]` | `int32` | 当前 KV 写入 window cache 的物理行号 |


三份权重在推理循环外通过 `torch_npu.npu_format_cast(weight,29)` 准备为真实 NZ 根张量。
逻辑 shape 与 E4M3 dtype 保持不变；须覆盖完整存储且 storage offset 为0。
scale 保持表中的连续 ND 布局。uint8 文件中的 scale 应使用 `.view(torch.float8_e8m0fnu)`
恢复位模式，不做数值转换。

每条 window 记录为512字节 E4M3 payload，随后为16个 BF16 scale；每条 compressed
记录为256字节打包 E2M1 payload，随后为32个 BF16 scale。
cache 页内紧密排列，页间允许 padding，支持非零 storage offset：

| Cache | shape | stride（字节） |
| :--- | :--- | :--- |
| window | `[Nw,Pw,1,544]` | `[Sw,544,544,1]`，`Sw>=Pw*544` |
| compressed | `[Nc,Pc,1,320]` | `[Sc,320,320,1]`，`Sc>=Pc*320` |

两路页大小和页 stride 独立；页不得重叠。接口直接消费原始 cache，不要求先重打包。

#### 可选参数与返回值

| 配置 | 默认值 | 约束 |
| :--- | :--- | :--- |
| `grid` | `None` | 函数默认取当前流可用的 AIC/AIV 配对核数；显式值须为正整数且不超过该上限 |
| `cmp_decode_strategy` | `"auto"` | 可选 `auto`、`predecode`、`indexed`，输入输出语义相同 |
| `dynamic_shapes` | `True` | T、B、索引容量、两路 cache 几何及页表宽度动态；`False` 保留原静态调度 |

| 参数 | shape / 类型 | 说明 |
| :--- | :--- | :--- |
| `out` | `[T,H,512]`，`bfloat16` | 可选的预分配输出；须连续且与输入同设备 |
| `workspace` | `uint8[>=W]` | 可选的调用方预分配工作区；须连续、与输入同设备、起始地址按 512 字节对齐，不得与输入或输出重叠 |
| `hidden_states_scale` | E8M0 `[T,160]` 或 `[T,80,2]` | 预量化输入的 MX scale；提供时 `hidden_states` 须为 E4M3，跳过输入量化 |
| `topk_length` | `int32[N]` | window 索引的有效前缀列数；省略时使用完整列容量 `Kw` |
| `extra_topk_length` | `int32[N]` | 压缩 KV 索引的有效前缀列数；省略时使用完整列容量 `Kc` |
| `block_table` | `int32[B,Lw]` | window 逻辑页到物理页的映射；须与 `extra_block_table` 同时提供或省略 |
| `extra_block_table` | `int32[B,Lc]` | 压缩 KV 逻辑页到物理页的映射；须与 `block_table` 同时提供或省略 |
| `cu_seqlens_qo` | `int32[B+1]` | packed Query 的请求边界，允许空请求 |
| `seqused_q` | `int32[B]` | 每个请求实际有效的 Query 前缀长度 |
| `cache_seqlens` | `int32[B]` | window 有效 KV 逻辑记录数，须配合 `block_table` |
| `extra_cache_seqlens` | `int32[B]` | 压缩 KV 有效逻辑记录数，须配合 `extra_block_table` |
| `sequence_metadata` | `AttentionSequenceMetadata` | 同一推理步内其他层导出的 Query 元数据 |
| `return_sequence_metadata` | `bool`，默认 `False` | 为真时同时返回 Query 元数据 |

默认返回 `[T,H,512]` BF16 张量，并原地更新 `k_cache`。提供 `out` 时返回该对象；
省略时分配独立输出。设置 `return_sequence_metadata=True` 时返回 `(out, metadata)`。


#### 输入与索引约束

`Kw` 同时为64和 `Pw` 的倍数，`Kc>0`、`(Kw+Kc)%128=0`；`T` 不要求整除核数。
Query 支持等长展平 `T=B*S` 或 packed 请求，允许空请求。

- 未提供页表时，两路索引分别为各自 cache 的物理行号 `page*P+offset`，P 取对应 Pw/Pc。
  负索引和有效前缀之外的列被屏蔽；其余物理索引须在对应 cache 容量内。
- 提供页表时，索引为请求内逻辑记录号，物理行号为
  `block_table[b,index//P]*P+index%P`，两路分别使用 Pw/Pc。
  两路索引独立编号；压缩侧使用压缩后的记录号，页 stride 不参与逻辑行号计算。
  负索引、越界逻辑索引和无效物理页号被屏蔽。
- `window_cache_slots` 始终为 window 物理行号。值小于 Pw 时跳过写入，其余值须小于
  `Nw*Pw`；同次调用的有效写入位置应互不冲突，写入地址采用 Sw。
- 未提供 packed 边界时，Query 按 `T=B*S` 等长展平，要求 `T%B=0`。
  `cu_seqlens_qo` 须从 0 开始、以 T 结束且非递减；`seqused_q[b]` 不得超过对应 span。
- 启用序列长度或 Query 元数据接口时，TopK 长度可以分别为 `[B]` 或 `[T]`；
  否则要求 `N>0`、`T%N=0`，两路均提供时 shape 相同，token t 使用第 `t//(T/N)` 项。
  两路长度值分别位于 `[0,Kw]` 和 `[0,Kc]`。
- `cache_seqlens` 限制可访问的 KV 记录范围，TopK 长度限制索引列数，二者含义独立。
  KV 长度不得超过对应逻辑页表容量；省略时使用该容量。
- 无效 Query 输出为零且不写 cache。算子不额外生成因果 mask，时序候选由业务索引决定。
  host 仅检查张量元数据，调用方应保证设备侧索引、长度和写入位置满足上述数值约束。


#### 预量化输入

提供 `hidden_states_scale` 时，`hidden_states` 为 E4M3 `[T,5120]`，scale 为 E8M0
`[T,160]` 或 `[T,80,2]`，跳过输入量化；省略 scale 时输入为 BF16。
两种模式使用相同输出、cache 和 workspace 契约。

```python
out = mega_mla(**{**inputs, "hidden_states": x8}, hidden_states_scale=x_scale)
```

### 环境与导入

本算子已登记到统一编包工程的 `ds41` 组，组构建命令为 `python3 packaging/native/build.py --group ds41`。
仓库源码、独立源码包和 Native wheel 的包根分别为 `samples.attention.mega_mla`、`mega_mla` 和 `ops.mega_mla`。
三种方式均需安装 CANNBotDSL。包根导出 `mega_mla` 供运行时调用，导出 `export_mega_mla` 供 Native 构建收集编译请求。
默认预编译配置和自定义 profiles 字段见
[Native 导出入口](impl/mega_mla_native.py)；通用构建流程和二进制命中模式见
[Native 编包说明](../../../packaging/README.md)。

源码与 Native wheel 应使用同一版本。部署强制二进制模式时，请同时更新源码和对应 wheel。

需要支持 Layout 资源接口的 CANNBotDSL、PyTorch 2.7 及以上、配套 torch_npu 和 CANN。
PyTorch 必须同时提供 float8_e4m3fn 和 float8_e8m0fnu；E8M0 用于三路投影 scale。
权重须为 FRACTAL_NZ 格式、零 storage_offset、稠密逻辑布局并覆盖完整存储；同形状的完整存储别名可复用。
资源使用 `Buffer/RingBuffer(mem_loc, dtype, make_layout(shape), ...)` 声明。
发行包从 [PyPI 公开发行页](https://pypi.org/project/cannbot-dsl/) 获取，安装步骤见
[环境准备](../../../docs/zh/guide/getting-started/environment.md)。
从仓库根目录加载环境并设置模块路径。升级旧环境时，请将已有的 `samples/attention/mega_mla` 条目替换为其父目录 `samples/attention`，原有的 `from mega_mla import mega_mla` 可继续使用。

```bash
source "${install_path}/ascend-toolkit/set_env.sh"
export PYTHONPATH="$PWD/samples/attention:${PYTHONPATH:-}"
```

#### Query 元数据导出与复用

```python
out, metadata = mega_mla(
    **layer0_inputs, cu_seqlens_qo=cu, seqused_q=used_q,
    return_sequence_metadata=True,
)
next_out = mega_mla(**layer1_inputs, sequence_metadata=metadata)
```

`metadata` 具有独立存储，包含本推理步公共的 Query 归属和有效性。
复用时替代 `cu_seqlens_qo/seqused_q`，不能同时提供；各层仍传入自己的 KV 长度、
索引、页表、TopK 长度和写入位置。源 Query 元数据修改后须重新导出。
下一推理步或请求重排后重新生成；跨 stream 使用须建立依赖。

### 使用方法

源码入口为 `samples.attention.mega_mla.mega_mla`；Native 安装包对应 `ops.mega_mla`。
下例的 `inputs` 只包含必选输入，`compressed_pages` 为压缩 cache 的物理页数 Nc。
函数、对象和 workspace 查询共用同一组 `options`。

```python
import torch
from ops.mega_mla import mega_mla, MegaMlaOp, get_workspace_size, clear_caches

options = dict(grid=28, cmp_decode_strategy="indexed", dynamic_shapes=True)
out = mega_mla(**inputs, **options)

op = MegaMlaOp(page_size=Pw, win_len=Kw, heads=H, **options)
same_result = op.run(**inputs)

size = get_workspace_size(
    T, H, Kw + Kc, compressed_pages,
    page_size=Pw, compressed_page_size=Pc, win_len=Kw,
    has_seqlens=False, has_topk_lengths=False, **options,
)
device = inputs["hidden_states"].device
workspace = torch.empty(size, dtype=torch.uint8, device=device)
output = torch.empty((T, H, 512), dtype=torch.bfloat16, device=device)
result = mega_mla(**inputs, **options, out=output, workspace=workspace)
assert result is output
```

对象的 `heads` 须与输入一致。默认动态模式每次从输入推导 `page_size` 和 `win_len`，
静态模式要求两者与对象配置一致。函数入口始终从输入推导这三个参数。

`get_workspace_size` 的几何参数、核数、读取策略和 `dynamic_shapes` 须与实际调用一致。
切换到静态模式时，在上例的 `options` 中设置 `dynamic_shapes=False` 并重新查询，动态模式的查询值可能偏小。
提供任意序列长度、导出或复用 Query 元数据时设置 `has_seqlens=True`。
提供任一路 TopK 长度时设置 `has_topk_lengths=True`。

workspace 须为同设备、连续、一维 UINT8，容量至少为查询值，地址按512字节对齐，
且不与输入输出重叠。输出和可写 window cache 也不得与其他张量重叠。
省略 workspace 时临时分配。调用方提供时可按多个规格中的最大需求分配。
同一 stream 可顺序复用；并发调用须使用不同 workspace 或明确建立执行依赖。
同一 `MegaMlaOp` 实例不支持跨 stream 并发。

函数只缓存编译入口，索引、长度、页表和张量内容在每次调用时重新读取。
图捕获前先预热相同规格，并保持 out/workspace 存活直到图销毁。

### AOT 预编译

`mega_mla` 导出任务同时收集原始 MLA 和连续 KV 两种入口。
先按[构建说明](../../../packaging/README.md)准备 CANN 环境及对应 Python 的 DSL wheel：

```bash
python3 packaging/native/build.py --ops mega_mla
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops-*.whl
export CANNBOTDSL_NATIVE_BINARY_MODE=require
export CANNBOTDSL_NATIVE_BINARY_REPORT=/tmp/mega_mla_native.json
```

随后调用本章入口；报告中的 `installed_hit` 表示使用包内二进制，`require` 模式在规格缺失时报错。
H、输入 dtype、权重格式、压缩解码算法和可选参数模式须与导出配置一致。
原始 MLA 的默认动态契约无需逐值枚举 T、B、KV 槽数、cache 几何、页表宽度和启动核数。
页表内容和各路有效长度每次调用重新读取；动态 shape 不改变索引有效性、mask 或写 cache 语义。

构建前可通过 `export CANNBOTDSL_DS41_PROFILES=/path/to/profiles.json` 指定导出规格。
JSON 中的 `mega_mla` 和 `mega_mla_continuous` 列表分别替换对应入口的默认配置，省略的入口沿用默认配置。
需要保留的默认规格也须列入自定义列表。原始 MLA 的字段及默认值见
[`_native_profiles`](impl/mega_mla_native.py)，连续 KV 入口的配置见第二章。

默认集合按 H=8/16/64 和 BF16/预量化输入收集常用入口。原 MLA 包含普通调用、
完整序列参数、元数据导出和复用，并分别导出 indexed/predecode 两种算法。
未启用 `require` 时，其余合法参数组合可在首次调用时 JIT 编译。
原始 MLA 默认收集 48 组配置。连续 KV 默认收集 45 组配置，均为 T=16、28 核。
连续 KV 在 T≤128 时按 `(T, grid)` 分别导出。T>128 的通用变体也需单独导出。
cache 容量无需重复编译；最终二进制去重结果以导出清单为准。

| 编译期保留 | 运行时读取 |
| :--- | :--- |
| H=8/16/64、输入 dtype、权重 ND/NZ、解码算法、可选参数及元数据模式；连续 KV 入口在 T≤128 时的 T 和核数 | B、KV 槽数、cache 页数/页大小/页间 stride、页表宽度；原始 MLA 的 T 和核数，以及连续 KV 入口在 T>128 时的 T 和核数 |

动态值仍须满足各入口的校验条件。例如原 MLA 的总 K 为 128 的倍数，window 槽数
为 64 和 window 页大小的倍数；连续 KV 入口要求 T 为正偶数。workspace 始终按本次真实 shape 分配。
显式关闭动态模式会使用保留的静态调度；需要预编译该模式时，在 JSON 中设置
`dynamic_shapes=false`（原 MLA）或 `dynamic_t=false`（连续 KV 入口）并给出目标数值规格。
例如同时为两个入口各导出一组规格：

```json
{
  "mega_mla": [{"heads":8,"dynamic_shapes":true,"cmp_decode_strategy":"indexed"}],
  "mega_mla_continuous": [{"heads":8,"dynamic_t":true,"cmp_lengths":"batch"}]
}
```

### 测试

从仓库根目录执行，分组和场景选择见[测试说明](../../../test/attention/mega_mla/README.md)。

```bash
python -m pytest test/attention/mega_mla -m 'not npu and not ascendc_toolchain' -q
python -m pytest test/attention/mega_mla -m npu -q
```

## 第二章：连续 KV（mega_mla_continuous）

### 输入输出与计算范围

支持 H=8/16/64、正偶数 T，包含 T=128。输入同样是 BF16 `[T,5120]`，或 E4M3 `[T,5120]` 加 E8M0 scale；
返回 BF16 `[T,5120]`，并原地更新 window cache。

```text
X → 输入 MX 量化（预量化输入跳过）
  ├─ WqA → Q RMSNorm/MX 量化 → WqB → Query RoPE
  └─ WKV → KV RMSNorm → RoPE/MX 量化 → 写入 window cache
window 连续区间 / 已 gather 的 compressed FP4 → 读取、反量化
QK → online Softmax（含 sink）→ PV → inverse RoPE / MX 量化
→ 分组 MM1 → BF16 舍入 / MX 量化 → MM2 → [T,5120]
```

连续 KV 入口包含完整的 Q/WKV 前处理、window 更新、MLA 和两级输出投影。本次新 window KV 仍由本核生成，
不要求调用方提前写入。compressed KV 的生成和 gather 在计算范围外，调用方传入连续 FP4 记录。

window 保留原 cache 布局和物理写入位置，用逐 Query 的连续区间替代 window indices/TopK；
compressed 不传 indices、页表或 TopK，保留 `seqused_gather_cmp_kv` 有效前缀长度。
`cmp_kv[T,Kc,1,320]` 的第一维为展平后的 Query 数，每个 Query 独立一份。等长请求满足 T=B*S。
sink 只参与 Softmax 分母。无有效 KV 或无效 Query 的输出为零。

### 公开入口

源码入口位于 `samples.attention.mega_mla.impl.mega_mla_continuous`，Native wheel 提供 `ops.mega_mla_continuous`。

| 入口 | 用途 |
| :--- | :--- |
| `mega_mla_continuous(**inputs, **options)` | 从输入推导几何参数的函数入口 |
| `MegaMlaContinuousOp(grid=28).run(**inputs, **options)` | 显式核数的对象入口 |
| `torch.ops.cannbotdsl.mega_mla_continuous` | 用于 `torch.compile` 的图入口，声明原地更新 `win_kv` |
| `get_workspace_size_continuous(tokens, heads=64)` | 查询 workspace 字节数 |
| `clear_caches()` / `op.clear_caches()` | 清理函数/对象入口的编译缓存；先销毁引用它的计算图 |

### 必选输入

所有张量位于同一 NPU，除 NZ 权重和 cache 页间 padding 外均连续 ND。
`T` 为展平 Query 数，`H∈{8,16,64}`，`G=H/8`，`Nw/Pw` 为 window 物理页数/每页记录数。

| 参数 | shape | dtype / 说明 |
| :--- | :--- | :--- |
| `hidden_states` | `[T,5120]` | 无 scale 时 BF16；提供 scale 时 E4M3 |
| `hidden_states_scale` | `[T,80,2]` 或 `[T,160]` | E8M0；BF16 输入时传 `None` |
| `query_norm_weight` | `[1,1280]` | FP32 |
| `kv_norm_weight` | `[1,512]` | FP32 |
| `query_down_proj_weight` | `[1280,5120]` | E4M3，完整 NZ 根张量 |
| `kv_proj_weight` | `[512,5120]` | E4M3，完整 NZ 根张量 |
| `query_up_proj_weight` | `[H*512,1280]` | E4M3，完整 NZ 根张量 |
| `query_down_proj_scale` | `[1280,80,2]` | E8M0 |
| `kv_proj_scale` | `[512,80,2]` | E8M0 |
| `query_up_proj_scale` | `[H*512,20,2]` | E8M0 |
| `win_kv` | `[Nw,Pw,1,544]` | UINT8，可读写；每行512B E4M3 + 16个 BF16 scale |
| `window_cache_slots` | `[T]` | INT32，本次新 KV 的物理行号 |
| `win_kv_ranges` | `[T,2]` | INT32，读取区间 `[begin,end)` |
| `cmp_kv` | `[T,Kc,1,320]` | UINT8，只读；256B 打包 E2M1 + 32个 BF16 scale；Kc 可为0 |
| `attn_sink` | `[1,H]` | FP32 |
| `rope_cos`、`rope_sin` | 各 `[T,32]` | FP32，每行32对交错 RoPE 坐标系数 |
| `woa` | `[G,4096,1024]` NZ，或 `[G,1024,4096]` ND | E4M3 |
| `descale_woa` | `[G,64,1024,2]` NZ 对应，或 `[G,1024,64,2]` ND 对应 | E8M0，始终 ND |
| `wob` | `[G*1024,5120]` NZ，或 `[5120,G*1024]` ND | E4M3 |
| `descale_wob` | `[G*16,5120,2]` NZ 对应，或 `[5120,G*16,2]` ND 对应 | E8M0，始终 ND |

三份 Q/KV 权重须在推理循环外准备为真实 NZ 根张量，storage offset 为0。
两级输出权重可以独立选择 ND/NZ。各层 BF16 舍入边界保持在投影归一化、MLA 输出和 MM1 输出处。

compressed 每条记录的前256B为512个 FP4 值，后64B为32个 BF16 数值 scale，每16个值共用一个。
记录格式与原稀疏 MLA 的 compressed cache 一致；整个 `[T,Kc,1,320]` 张量按 ND 连续存储。

window 页内紧密排列，stride 为 `[Sw,544,544,1]`，允许 `Sw>=Pw*544` 和非零 storage offset。
`window_cache_slots` 始终表示 `page*Pw+offset`；小于 Pw 时跳过写入，超出容量的写入也会被屏蔽。
同次调用的有效写入位置不得冲突。无效 Query 不写 cache。

`win_kv_ranges` 为每个 Query 指定半开区间 `[begin,end)`。没有页表时使用物理行号，容量为 `Nw*Pw`。
提供页表时使用请求内逻辑行号，容量为 `Lw*Pw`，通过 `block_table[b,row//Pw]*Pw+row%Pw` 寻址。
调用方应保证 `0<=begin<=end<=容量`，`begin=end` 表示空窗口。提供 `cache_seqlens` 时，有效区间还要与
`[0,cache_seqlens[b])` 取交集。页表中的无效物理页会被屏蔽。调用方负责限制每个 Query 的因果可见范围。

### 可选参数

| 参数 | 默认值 / shape | 说明 |
| :--- | :--- | :--- |
| `grid` | `None` | 默认当前流可用配对核数；显式正整数不得超过该上限 |
| `seqused_gather_cmp_kv` | `None`，或 INT32 `[T]` / `[B]` | FP4 cmp 的有效前缀长度，取值为 `[0,Kc]`，省略时为 Kc。`[T]` 始终按 Query 读取，仅当 B≠T 时可用 `[B]` 按请求读取 |
| `block_table` | INT32 `[B,Lw]` | window 逻辑页到物理页的映射 |
| `cu_seqlens_qo` | INT32 `[B+1]` | packed Query 边界，从0开始、以T结束，可有空请求 |
| `seqused_q` | INT32 `[B]` | 每个请求有效 Query 前缀 |
| `cache_seqlens` | INT32 `[B]` | window 有效逻辑记录数，须提供 block_table |
| `sequence_metadata` | `AttentionSequenceMetadata` | 复用同推理步的 Query 元数据，替代 cu_seqlens_qo/seqused_q |
| `return_sequence_metadata` | `False` | 为真时返回 `(out,metadata)` |
| `dynamic_t` | `True` | T≤128 按实际 T/核数匹配静态切分，B、CMP 容量、window 几何和页表宽度动态；T>128 的 T/核数也动态。`False` 使用完整静态契约 |
| `superkernel` | `False` | 设为 `True` 生成支持 SuperKernel 的入口，建议保留 `grid=None`。两种模式分别缓存编译产物 |
| `out` | BF16 `[T,5120]` | 可选预分配输出；提供时返回该对象 |
| `workspace` | 一维 UINT8 | 同设备、连续、容量不少于查询值、起始地址512B对齐 |

没有 packed 边界时按 `T=B*S` 等长展平；B 由页表或长度向量推导。逐 Query 的 cmp 长度 `[T]`
不要求额外请求划分。设备侧长度和范围在每次调用时读取，同地址修改后继续生效。
无有效 KV 或无效 Query 的输出为零。输入内容的数值约束由调用方保证，host 校验张量元数据。

当 B=T 时，需将逐请求的压缩 KV 长度展开为逐 Query 的长度。
例如 `cu_seqlens_qo=[0,0,2]` 时，两个 Query 均属于第二个请求。
若逐请求长度为 `[0,3]`，则 `seqused_gather_cmp_kv` 应传入值为 `[3,3]` 的 INT32 张量。

### 调用与 workspace

下例复用 [Gather FA](../mixed_quant_sparse_flash_mla/README.md#v2-源层-gather-fa) 返回的
`gathered` 和 `lengths`。`lengths` 是筛选后的逐 Query 有效记录数，即使 B=T 也可直接传给 `seqused_gather_cmp_kv`。
两层共用 Query 边界和有效长度。滑窗页表、有效 KV 长度及逻辑区间由复用层提供。

```python
import torch
from ops.mega_mla_continuous import mega_mla_continuous, get_workspace_size_continuous

workspace = torch.empty(get_workspace_size_continuous(T, H), dtype=torch.uint8, device=x.device)
out = torch.empty((T,5120), dtype=torch.bfloat16, device=x.device)
result = mega_mla_continuous(
    hidden_states=x, hidden_states_scale=x_scale,
    query_norm_weight=q_norm, kv_norm_weight=kv_norm,
    query_down_proj_weight=wqa, query_down_proj_scale=sqa,
    kv_proj_weight=wkv, kv_proj_scale=skv,
    query_up_proj_weight=wqb, query_up_proj_scale=sqb,
    win_kv=window_cache, window_cache_slots=write_slots,
    win_kv_ranges=window_ranges, block_table=window_table, cache_seqlens=window_lengths,
    cu_seqlens_qo=cu_q, seqused_q=used_q,
    cmp_kv=gathered, seqused_gather_cmp_kv=lengths,
    attn_sink=sink, rope_cos=cos, rope_sin=sin,
    woa=woa, descale_woa=soa, wob=wob, descale_wob=sob,
    grid=28, workspace=workspace, out=out,
)
assert result is out
```

`x_scale=None` 时 x 为 BF16。元数据导出与复用使用和原 MLA 相同的类型：

```python
out, metadata = mega_mla_continuous(**layer0_inputs, cu_seqlens_qo=cu,
    seqused_q=used, return_sequence_metadata=True)
next_out = mega_mla_continuous(**layer1_inputs, sequence_metadata=metadata)
```

源 Query 元数据修改、请求重排或进入下一推理步后须重新导出；跨 stream 使用须建立依赖。
复用元数据时，window 范围、写入位置、页表及两路长度仍由当前层提供。

对象入口与函数使用相同校验；`inputs` 为按本章输入表准备的张量：

```python
from ops.mega_mla_continuous import MegaMlaContinuousOp

op = MegaMlaContinuousOp(grid=28)
result = op.run(**inputs)
```

workspace、输出和可写 window cache 不得与其他输入重叠；workspace 与输出也不得重叠。
省略 out/workspace 时临时分配独立存储。同一 stream 可顺序复用，跨 stream 并发须使用独立
workspace 和 window 写入区域。图捕获前预热并保持相关张量存活，先销毁图再清理入口缓存：

```python
from ops.mega_mla_continuous import clear_caches
clear_caches()       # 清理函数入口创建的缓存。
op.clear_caches()   # 清理对象入口创建的缓存。
```

### SuperKernel 图融合

函数入口和 `op.run` 均接受 `superkernel=True`。算子在编译前通过 `run.setOpConfig`
启用 SuperKernel，保留 Native 二进制查找和默认同步策略。模型负责指定融合范围。
详见 [SuperKernel 与 EarlyStart](https://cannbot-dsl.gitcode.com/zh/guide/superkernel.html)。

连续 KV 算子内部使用全核同步。开启 SuperKernel 时，`grid` 必须等于当前流可用的配对核数，
并与融合任务的启动核数一致。函数和图入口保留 `grid=None` 即可自动选择。
使用 `MegaMlaContinuousOp` 时，请在构造对象时指定对应的核数。
全核同步约束详见 [Ascend C 算子适配说明](https://asc.gitcode.com/guide/programming_guide/advanced_programming/super_kernel/operator_adaptation.html)。

导入连续 KV 模块后可通过 `torch.ops.cannbotdsl.mega_mla_continuous` 入图。
图入口接受本章必选张量、长度、页表和调度配置，自行分配输出及 workspace，返回 BF16 `[T,5120]`。
需要预分配 `out`、`workspace` 或导出、复用 `sequence_metadata` 时使用 Python 函数或对象入口。
在 PyTorch 2.7 下，进入编译图前将 E8M0 scale 用 `.view(torch.uint8)` 作为原始字节传递。
图入口内部恢复 E8M0 视图，保留位模式和存储地址。直接调用 Python 入口时仍传 E8M0。
使用 `clone_input=False` 保留输入权重的 NZ 格式。图回放期间保持输入地址稳定，更新数据时用 `copy_` 原地写入。

下例将两个连续 KV 节点放在同一融合范围内。`layer0` 和 `layer1` 分别提供各自的权重、
独立的 `win_kv` 和其余输入，均不包含 `hidden_states` 或 `superkernel`。
第二层接收第一层的 BF16 输出，须设置 `layer1["hidden_states_scale"] = None`。

```python
import torch
import torch_npu
import torchair
import ops.mega_mla_continuous

def graph_inputs(layer):
    return {
        name: value.view(torch.uint8)
        if isinstance(value, torch.Tensor) and value.dtype == torch.float8_e8m0fnu
        else value
        for name, value in layer.items()
    }

def model(x, layer0, layer1):
    torch.npu.super_kernel_scope_begin("mla_pair")
    mid = torch.ops.cannbotdsl.mega_mla_continuous(hidden_states=x, **layer0, superkernel=True)
    out = torch.ops.cannbotdsl.mega_mla_continuous(hidden_states=mid, **layer1, superkernel=True)
    torch.npu.super_kernel_scope_end("mla_pair")
    return out

compiled_model = torch.compile(
    model, backend="npugraph_ex", fullgraph=True,
    options={
        "static_kernel_compile": True,
        "super_kernel_optimize": True,
        "clone_input": False,
    },
)
result = compiled_model(x, graph_inputs(layer0), graph_inputs(layer1))
```

切换配置后重新捕获图。`__sk__` 和 `SK_BIND` 可用于检查 Ascend C 入口生成情况。
是否合并成一个设备任务需查看图后端的任务记录或性能分析结果。

### AOT 预编译

连续 KV 入口与原始 MLA 共用 `mega_mla` 导出任务。DeepSeek V4.1 Decode 还需编译
[源层 Gather FA](../mixed_quant_sparse_flash_mla/README.md#v2-源层-gather-fa)。
V2 metadata 由随 wheel 分发的 PyTorch 模块生成，无需单独预编译。
连续 KV 入口的默认配置包含 BF16 输入、分页滑窗、packed Query 和逐 Query 压缩长度的组合。

默认配置的 `superkernel` 为 `false`。需要预编译 SuperKernel 时，在构建前通过
`CANNBOTDSL_DS41_PROFILES` 指定含 `"superkernel": true` 的 `mega_mla_continuous` 配置。
运行时须设置相同的开关。若普通入口和 SuperKernel 入口均需使用 `require`，请为两种模式分别列出规格。

```bash
python3 packaging/native/build.py --ops mqsmla_v2,mega_mla
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops-*.whl
export CANNBOTDSL_NATIVE_BINARY_MODE=require
export CANNBOTDSL_NATIVE_BINARY_REPORT=/tmp/mega_mla_native.json
```

报告中的 `installed_hit` 表示命中安装包二进制。缺少匹配的变体时，`require` 报错，`prefer` 可首次 JIT。
默认导出覆盖 H=8/16/64、BF16 或预量化 FP8 输入及常用序列参数组合，输出投影采用 NZ/NZ 权重。
默认配置仅包含 T=16、28 核。`dynamic_t=True` 时，按 H、输入 dtype、输出权重格式、有无 CMP
及可选参数组合分别选择变体。

- **T≤128** 时，每个实际使用的 `(tokens, grid)` 组合都需导出对应变体，切分与静态模式一致。
- **T>128** 时，每种所需配置用一个大于 128 的偶数 T（如 160）导出通用变体。
  同一配置下，其他大于 128 的偶数 T 和可用核数共享该变体。

每个变体内的 B、非零 Kc、window 页数、页大小、页间 stride 和页表宽度可在运行时变化。
核数须为正数且不超过当前流可用的配对核数。workspace 按本次实际 T 和 H 查询。

需要自定义导出时，在构建前设置 `export CANNBOTDSL_DS41_PROFILES=/path/to/profiles.json`。
下例替换连续 KV 的默认列表，保留原始 MLA 的默认配置。前两项分别导出双层图测试所需的
普通和 SuperKernel 变体，使用 T=16、H=8、BF16 输入和按请求读取的 CMP 长度。
示例假设当前流可用 32 对核，请按部署环境调整 `grid`。
最后一项适用于 H=64、T>128 的
BF16 输入、分页滑窗、packed Query 和 Gather FA 逐 Query 长度。

```json
{
  "mega_mla_continuous": [
    {"heads": 8, "grid": 32, "input_quantized": false, "cmp_lengths": "batch"},
    {"heads": 8, "grid": 32, "input_quantized": false, "cmp_lengths": "batch", "superkernel": true},
    {"heads": 16, "cmp_lengths": "query", "input_quantized": false},
    {"tokens": 96, "heads": 64, "grid": 28, "cmp_lengths": "batch"},
    {"tokens": 96, "heads": 64, "grid": 32, "cmp_lengths": "batch"},
    {
      "tokens": 160, "heads": 64, "input_quantized": false, "cmp_lengths": "query",
      "paged": true, "has_cu_q": true, "has_used_q": true, "has_used_win": true
    }
  ]
}
```

Native 配置 `cmp_lengths` 为 `none/query/batch`，分别对应省略长度、按 Query 读取和按请求读取。
运行时按实际使用的长度模式匹配二进制。
其余字段及默认值见 [`_continuous_native_profiles`](impl/mega_mla_native.py)。BF16 输入设 `input_quantized=false`；
ND 输出权重分别设 `first_nz=false`、`second_nz=false`。
页表、packed Query、有效长度及元数据模式须与调用一致，分别由 `paged`、`has_cu_q`、
`has_used_q`、`has_used_win`、`query_metadata_mode` 指定。
`cmp_capacity=0` 表示不包含 CMP 的入口。显式设置 `dynamic_t=false` 时，`tokens`、`grid`、
`batches`、`cmp_capacity`、`window_pages`、`page_size`、`window_page_stride` 和 `table_pages` 按静态规格导出。
这些配置只改变编译覆盖，不改变前文的输入校验和计算范围。

## 实现说明

| 文件 | 职责 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 导出运行时和 AOT 入口、缓存清理接口、算子类和序列元数据类型 |
| [`mega_mla.py`](mega_mla.py) | 提供原始 MLA 的 PyTorch 入口、编译缓存与 Host 启动函数 |
| [`impl/__init__.py`](impl/__init__.py) | 标记 `impl` 为内部实现包 |
| [`impl/attention_inputs.py`](impl/attention_inputs.py) | 校验业务张量并准备输出、workspace 和 kernel 的位置参数 |
| [`impl/attention_workspace.py`](impl/attention_workspace.py) | 计算 GM workspace 各区域的偏移、大小和类型视图 |
| [`impl/attention_geometry.py`](impl/attention_geometry.py) | 校验几何参数，选择 head 分块和压缩 cache 解码策略 |
| [`impl/attention_sequence_inputs.py`](impl/attention_sequence_inputs.py) | 校验序列参数，描述序列配置和可跨层复用的查询元数据 |
| [`impl/attention_sequence_filter.py`](impl/attention_sequence_filter.py) | 在设备上结合序列有效长度、页表及查询元数据，准备有效索引和写入槽位 |
| [`impl/mega_mla_kernel.py`](impl/mega_mla_kernel.py) | 定义原始 MLA 的三个设备入口，调度投影、cache 更新、gather 和 attention |
| [`impl/qkv_projection.py`](impl/qkv_projection.py) | 实现 Q/KV 投影和 split-K 累加 |
| [`impl/mxfp8_matmul.py`](impl/mxfp8_matmul.py) | 提供 MXFP8 投影使用的分块和矩阵乘原语 |
| [`impl/rotary_position_embedding.py`](impl/rotary_position_embedding.py) | 实现普通系数和紧凑系数的 RoPE |
| [`impl/paged_cache.py`](impl/paged_cache.py) | 在设备读取 cache 时将请求内页号映射为物理页号 |
| [`impl/cache_decode.py`](impl/cache_decode.py) | 反量化 window FP8 和压缩 FP4 cache 记录 |
| [`impl/attention_pipeline.py`](impl/attention_pipeline.py) | 组织小 K 的 QK、在线 Softmax、PV 和环形缓冲流水 |
| [`impl/mega_mla_native.py`](impl/mega_mla_native.py) | 收集原始 MLA 与连续 KV 入口的 Native 预编译配置 |
| [`impl/mega_mla_continuous.py`](impl/mega_mla_continuous.py) | 提供连续 KV 入口、workspace 管理与编译缓存 |
| [`impl/mega_mla_continuous_kernel.py`](impl/mega_mla_continuous_kernel.py) | 调度 Q/KV 投影、连续 KV attention 和输出投影 |
| [`impl/sparse_mla_attention.py`](impl/sparse_mla_attention.py) | 实现稀疏 MLA 与 Gather FA 共用的 attention 流水 |
| [`impl/mla_output_projection.py`](impl/mla_output_projection.py) | 实现两级输出投影与分块调度 |
| [`impl/mx_quantization.py`](impl/mx_quantization.py) | 实现 MX 量化与 FP8 数据交织 |
| [`impl/squeeze_store.py`](impl/squeeze_store.py) | 封装寄存器压缩写入操作 |

### KV 记录与 RoPE

每条记录按“量化数据 + BF16 scale”存储，K/V 共用同一记录：

| Cache | 量化数据 | scale | 总大小 |
| :--- | :--- | :--- | ---: |
| window | 512 个 E4M3 值，512 B | 每 32 个值一组，共 16 个 BF16 值 | 544 B |
| 压缩 KV | 512 个 E2M1 值，打包为 256 B | 每 16 个值一组，共 32 个 BF16 值 | 320 B |

cache scale 按 E8M0 规则选择后，以数值 BF16 存入记录尾部。FP4 的低/高半字节分别
对应相邻偶/奇元素。该 cache scale 格式与投影权重的 E8M0 dtype 不同。

RoPE 只旋转 Q/KV 的最后 64 维，前 448 维保持原值。投影结果先舍入 BF16，再以
FP32 执行 RMSNorm，epsilon 为 `1e-20`。Q 经 RoPE 后乘 `1/sqrt(512)`；
RoPE 和缩放结果分别舍入 BF16。

### 流水与内存复用

Cube 执行投影、QK 和 PV；Vector 执行归一化、RoPE、KV 编解码、索引处理及 Softmax。
投影与压缩 KV 解码在满足调度条件时重叠；小 token 按实际核数分配工作。
H64 的部分配置使用 QK/PV 共享 L1 KV 的 Cube/Vector 流水。

| `cmp_decode_strategy` | 行为 |
| :--- | :--- |
| `predecode` | 先全量解码压缩 cache，再按索引选取 KV |
| `indexed` | 只读取并解码索引选中的压缩记录 |
| `auto` | 压缩 cache 行数超过 `max(4096, T*Kc)` 时选择 `indexed`，否则选择 `predecode` |

具体条件见 [`attention_geometry.py`](impl/attention_geometry.py)。
两条路径使用相同的输入和 cache 格式。

原始 MLA 函数按线程、设备、stream、核数、head 数和解码配置缓存启动对象。
动态模式下，改变 T 或索引宽度可以复用该对象。同一线程和设备内共享编译产物，
每次调用重新绑定 workspace、索引、页表、长度和业务数据。
权重准备、首次编译和 workspace 分配应放在计时循环外，图捕获前先预热相同规格。
需要释放当前线程的函数缓存时可从同一包根导入并调用 `clear_caches()`；该函数等待相关
stream 完成。清理前应先销毁引用这些 workspace 的已捕获计算图。

### 跨层 Query 元数据

设置 `return_sequence_metadata=True` 可导出本推理步的 Query 元数据。后续层通过
`sequence_metadata=metadata` 复用，替代 `cu_seqlens_qo/seqused_q`；两种输入不能同时提供。
每层仍须传入各自的 KV 长度、索引、页表、TopK 长度及写入位置。

元数据拥有独立存储。进入下一推理步、请求重排或 Query 长度变化后，应重新生成；
跨 stream 使用时由调用方建立依赖。

## 精度验证

测试使用独立 PyTorch 参考，覆盖投影和 MX scale、cache 编解码、分页与序列长度、
无效索引、元数据复用、不同 head/token 配置以及重复调用。测试中保留 cache/gather
逐字节比对及投影尾块边界检查。

从仓库根目录执行：

```bash
python -m pytest test/attention/mega_mla -k continuous -m 'not npu and not ascendc_toolchain' -q
python -m pytest test/attention/mega_mla -k continuous_kv -m npu -q
```

覆盖和环境见[测试说明](../../../test/attention/mega_mla/README.md)。
