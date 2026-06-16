# Milvus 中 DiskANN 的深入分析

> 分析对象：本仓库 Milvus（master 分支）+ 其依赖的向量索引库 Knowhere `v3.0.3`
> 内容：①DiskANN 来源/版本 ②构建流程与参数 ③加载/查询链路与参数

---

## 一、DiskANN 的来源、分支与版本

**关键结论：Milvus 主仓库不包含任何 DiskANN 源码。** DiskANN 通过向量索引库 **Knowhere** 间接引入，构建时由 CMake `FetchContent` 拉取。

### 1.1 引入链路

| 层级 | 仓库 / 版本 | 证据 |
|---|---|---|
| Milvus | 本仓库 (master) | — |
| → Knowhere | **`v3.0.3`**，repo `https://github.com/zilliztech/knowhere.git` | `internal/core/thirdparty/knowhere/CMakeLists.txt:17-18`（`set(KNOWHERE_VERSION v3.0.3)`，`FetchContent` `GIT_TAG ${KNOWHERE_VERSION}`） |
| → DiskANN | Knowhere 内 **vendored**（直接内嵌源码，非 submodule）于 `thirdparty/DiskANN/` | `thirdparty/DiskANN` 含 `include/ src/ CMakeLists.txt ...`；该目录 `.gitmodules` 仅引 `gperftools`，DiskANN 本体非 submodule |

### 1.2 DiskANN 本体是哪个版本

- `thirdparty/DiskANN/README.md` 与 `NOTICE.txt` 表明它是 **Microsoft DiskANN 的 Zilliz 维护分叉（fork）**：
  - 对应 **NeurIPS 2019 论文**（“DiskANN / Rand-NSG”）的代码及后续改进；
  - 构建于 **NSG**（`ZJULearning/nsg`，commit `335e8e`）之上。
- 由于是 vendored 进 Knowhere 仓库直接维护，**没有独立的上游 tag/branch 指针** —— 它的“版本”就等同于 `zilliztech/knowhere@v3.0.3` 这一时刻 `thirdparty/DiskANN` 目录的内容（Zilliz 已大量改造：加入 PQ 预算比例参数、AiSAQ、`filter_threshold` 动态阈值、AIO 异步 IO 等）。
- Knowhere 侧的封装/注册层（真正对接 Milvus 的部分）：
  - `src/index/diskann/diskann.cc`（注册 `INDEX_DISKANN`）
  - `src/index/diskann/diskann_config.h`（参数定义/默认值/范围 —— 见下文）
  - 同源变体 **AiSAQ**：`diskann_aisaq.cc` / `aisaq_config.h`（Milvus 中以 `AISAQ` 索引类型暴露，见 `vecindexmgr.IsAISAQ`）。

### 1.3 编译开关
`BUILD_DISK_ANN=ON` → Knowhere 的 `WITH_DISKANN=ON`（`internal/core/thirdparty/knowhere/CMakeLists.txt:26-30`）才会编入 DiskANN。

> 小注：`internal/core/src/index/VectorDiskIndex.cpp:63-66` 里的 `kSearchListMaxValue1/2`、`kPrepareDim/kPrepareRows` 是**遗留未使用的宏**（全仓库无引用），实际 `search_list` 缺省逻辑在 Knowhere 内（见第三节）。

---

## 二、构建流程（含全部参数配置）

### 2.1 组件调用链

```
Proxy.CreateIndex              ── 校验 + 填入比例参数
  │  (gRPC indexpb.CreateIndexRequest)
DataCoord  任务编排            ── 覆盖 search_cache 比例
  │  (workerpb.CreateJobRequest)
DataNode(索引构建任务)         ── 比例×硬件 → 绝对值
  │  cgo C.CreateIndex(BuildIndexInfo proto)
C++ indexbuilder/index_c.cpp   ── proto → milvus::Config
  → IndexFactory → VecIndexCreator::Build
  → VectorDiskAnnIndex<T>::Build   (VectorDiskIndex.cpp:399)
  → knowhere index_.Build(build_config)   ── 实际建 Vamana 图 + PQ
```

### 2.2 参数三段式转换（DiskANN 参数 ratio→绝对值是核心设计）

DiskANN 的内存/线程预算不能由用户硬写，而是按“比例 × 数据量/硬件”在构建节点动态计算：

**① Proxy 端**（`internal/proxy/task_index.go:544` → `pkg/util/indexparams/index_params.go:171 FillDiskIndexParams`）
填入：`max_degree`、`search_list_size`、`pq_code_budget_gb_ratio`、`num_build_thread_ratio`、`search_cache_budget_gb_ratio`（取自 `milvus.yaml` 或 AutoIndex 配置）。

**② DataCoord 端**（`internal/datacoord/task_index.go:250` → `UpdateDiskIndexBuildParams`，index_params.go:223）
构建时**重新覆盖** `search_cache_budget_gb_ratio`（与建索引时刻配置对齐）。

**③ DataNode 构建端**（`internal/datanode/index/task_index.go:253` → `SetDiskIndexBuildParams`，index_params.go:272）
先估算 `fieldDataSize`（FloatVector = `dim×numRows×4`，FP16/BF16 ×2，Binary `dim/8×numRows`），再换算绝对值：

| 绝对参数 (key) | 计算公式 | 默认比例/来源 |
|---|---|---|
| `pq_code_budget_gb` | `fieldDataSize × pq_code_budget_gb_ratio / 2³⁰` | ratio 默认 **0.125** |
| `num_build_thread` | `CPU核数 × num_build_thread_ratio` | ratio 默认 **1.0** |
| `build_dram_budget_gb` | `空闲内存 / 2³⁰` | `hardware.GetFreeMemoryCount()` |
| `search_cache_budget_gb` | `fieldDataSize × search_cache_budget_gb_ratio / 2³⁰` | ratio 默认 **0.1** |

### 2.3 配置项（`configs/milvus.yaml`，`queryNode.DiskIndex`，行 974-981）

```yaml
queryNode:
  DiskIndex:
    MaxDegree: 56                  # Vamana 图最大出度 R
    SearchListSize: 100            # 建图时候选列表 L
    PQCodeBudgetGBRatio: 0.125     # PQ 码大小 / 原始数据
    BuildNumThreadsRatio: 1        # 建索引线程 = CPU × 该值
    SearchCacheBudgetGBRatio: 0.1  # 热点节点缓存 / 原始数据
    LoadNumThreadRatio: 8          # 加载线程比例（用于查询期）
    BeamWidthRatio: 4              # beamwidth 比例（用于查询期）
```
（另有 `knowhere.DISKANN.build/search` 默认段，行 1425-1432，语义相同。AutoIndex 开启时改由 `AutoIndexConfig.IndexParams/ExtraParams` 提供。）

### 2.4 C++/Knowhere 侧的最终处理
`VectorDiskAnnIndex::Build`（`internal/core/src/index/VectorDiskIndex.cpp:399-529`）：
- `CacheRawDataToDisk<T>()` 把原始向量落到本地盘 → `DISK_ANN_RAW_DATA_PATH`；
- `DISK_ANN_PREFIX_PATH` = 输出目录；
- 把 `num_build_thread` 复制为 Knowhere 的 `num_threads`（`DISK_ANN_THREADS_NUM`）；
- 处理 nullable / VECTOR_ARRAY(embedding list) 的特殊空数据短路；
- `index_.Build({}, build_config)` 让 Knowhere 真正建图，产物经 `DiskFileManagerImpl::AddFile` 上传对象存储。

### 2.5 Knowhere DiskANN **构建参数的官方默认值与范围**（`diskann_config.h@v3.0.3`）

| 参数 | 默认 | 范围 | 说明 |
|---|---|---|---|
| `max_degree` (R) | 48（Milvus 覆盖为 **56**） | [1, 2048] | 图出度；越大索引越大、建得越慢、召回越高 |
| `search_list_size` (L) | 建图缺省 **128**（`kDefaultSearchListSizeForBuild`，Milvus 实际传 100） | [1, INT_MAX] | 建议 > `max_degree` |
| `pq_code_budget_gb` / `_ratio` | 0 / 0 | ≥0 | `TRAIN` 时取 `max(绝对值, ratio×vec_field_size_gb)` |
| `build_dram_budget_gb` | 0 | ≥0 | 内存不足时分治建图 |
| `disk_pq_dims` | 0 | — | 0 = 不压缩、存原始向量到 SSD（可达 100% 召回） |
| `accelerate_build` | false | — | 跳过 Vamana 全两轮，建索引快约 30%、召回降约 1% |
| 支持的 metric | **L2 / IP / COSINE（仅浮点向量）** | — | 见 `internal/util/indexparamcheck/diskann_checker_test.go`：HAMMING/JACCARD/二值均不支持 |

---

## 三、加载与查询链路（含全部参数配置）

DiskANN 的特殊点：**`beamwidth`、`num_load_thread`、`search_cache_budget_gb` 都在“加载期”按 ratio×硬件 算好**，查询期只接受用户传入的 `search_list`。

### 3.1 加载链路（QueryNode）

```
QueryNode segment 加载
  segment_loader.go:295  SetDiskIndexLoadParams   ── 计算加载/查询期绝对参数
  segment_loader.go:305  AppendPrepareLoadParams  ── AutoIndex/cloud 覆盖 + KnowhereConfig.MergeIndexParams
  (segment.go:1080/1090 同样路径)
  │ cgo C.AppendIndexV2(LoadIndexInfo)
VectorDiskAnnIndex::Load          (VectorDiskIndex.cpp:307)
  → update_load_json              (VectorDiskIndex.cpp:909)
  → knowhere index_.Deserialize(load_config)   ── 从对象存储缓存到本地盘并加载（可选 mmap）
```

`SetDiskIndexLoadParams`（`pkg/util/indexparams/index_params.go:315-369`）计算：

| 加载参数 | 公式 | 上限 |
|---|---|---|
| `search_cache_budget_gb` | `rowDataSize × SearchCacheBudgetGBRatio(0.1) / 2³⁰` | — |
| `num_load_thread` | `min(CPU × LoadNumThreadRatio(8), 64)` | `MaxLoadThread=64` |
| `beamwidth` | `min(CPU × BeamWidthRatio(4), 16)` | `MaxBeamWidth=16` |

`update_load_json`（`VectorDiskIndex.cpp:909-946`）固定设置：`warm_up=false`、`use_bfs_cache=false`、`num_threads=num_load_thread`，并把 `beamwidth` 缓存到成员 `search_beamwidth_` 供查询期复用；若配置了 `mmap` 则 `enable_mmap=true`。

### 3.2 查询链路

```
Proxy task_search.go → parseSearchInfo(search_util.go)
  └ 把用户 search_params(JSON，可含 "search_list") 放入 planpb.QueryInfo.SearchParams
QueryNode services.go → tasks/search_task.go → segments/search.go → segment.go
  └ cgo C.AsyncSearch
VectorDiskAnnIndex<T>::Query      (VectorDiskIndex.cpp:677)
  ├ PrepareSearchParams(search_info)         (VectorIndex.h:169) → 写入 metric_type / topk / trace
  ├ if 用户给了 "search_list"(DISK_ANN_QUERY_LIST) → search_list_size
  ├ beamwidth = search_beamwidth_（加载期算好的值）
  ├ pq_code_budget_gb = 0.0（reset 占位）
  └ 普通: index_.Search   /  带 radius+range_filter: index_.RangeSearch
迭代器路径: VectorIterators → index_.AnnIterator   (VectorDiskIndex.cpp:820)
```

### 3.3 Knowhere DiskANN **查询参数默认值/范围**（`diskann_config.h`）

| 参数 | 默认 | 范围 | 说明 |
|---|---|---|---|
| `search_list` (= `search_list_size`, L_search) | 未给时 `max(topk, 16)`；**且必须 ≥ topk，否则报 `out_of_range`** | [16, INT_MAX] | 用户唯一常调的查询旋钮：越大召回越高、越慢 |
| `beamwidth` | **8**（`DEFAULT_DISKANN_BEAMWIDTH`）；Milvus 实际用加载期 `min(CPU×4,16)` | [1, 128] | 每轮 IO 请求数；W=1 吞吐最高，W=4/8 延迟最优 |
| `filter_threshold` | -1.0（按 topk 动态阈值） | [-1.0, 1.0] | 命中位 ≥ 阈值时切到 PQ+Refine |
| `min_k` / `max_k`（range search） | 100 / INT_MAX | ≥1 | range search 用倍增 K 模拟，起止 L |

**用户可在 search_params 里配置的 DiskANN 查询参数实际上只有 `search_list`（候选列表大小）。** `beamwidth`、`num_load_thread`、`search_cache_budget_gb` 由加载期根据比例×硬件自动决定，普通用户不直接传（仅 AutoIndex/Cloud 可经 `PrepareParams`/`LoadAdaptParams` 覆盖，`AppendPrepareLoadParams` index_params.go:371）。

---

## 四、关键文件索引（便于复核）

- 版本声明：`internal/core/thirdparty/knowhere/CMakeLists.txt:17-18`
- 参数换算：`pkg/util/indexparams/index_params.go`（Fill/Update/SetBuild/SetLoad/AppendPrepare）
- 配置默认：`configs/milvus.yaml:974-981`、`:1425-1432`
- C++ 建/查/载：`internal/core/src/index/VectorDiskIndex.cpp`、参数常量 `internal/core/src/index/Meta.h:104-121`
- 查询参数封装：`internal/core/src/index/VectorIndex.h:169`（`PrepareSearchParams`）
- 原始数据落盘：`internal/core/src/storage/DiskFileManagerImpl.cpp`（`CacheRawDataToDisk`）
- 索引类型/特性位：`internal/util/vecindexmgr/vector_index_mgr.go`
- Go 端参数校验入口：`internal/util/indexparamcheck/conf_adapter_mgr.go`（向量索引统一走 `vecIndexChecker` → 经 cgo 委托 Knowhere）
- Knowhere 侧权威配置：`zilliztech/knowhere@v3.0.3:src/index/diskann/diskann_config.h`、`thirdparty/DiskANN/include/diskann/defaults.h`
