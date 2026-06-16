# DiskANN 端到端基准（方案 A · Docker standalone · 小规模）

目标：跑通一个小数据集，观测 **每阶段耗时** 和 **数据流动量**。
环境：macOS + Docker Desktop，Milvus 镜像 `milvusdb/milvus:v3.0-beta`（对应本仓库版本）。

## 1. 启动 Milvus（已打开 DiskANN 所需的 enableDisk）

### 1a. Docker Desktop 路径
```bash
cd diskann-bench
./run_milvus.sh start          # 起容器，挂载 user.yaml(enableDisk:true)，数据落 ./volumes
# ./run_milvus.sh logs / stop / rm / purge
```

### 1c. Linux + Docker（docker compose，推荐用于数据流动观测）
官方三件套：etcd + **真实 MinIO(对象存储)** + milvus standalone，DiskANN 已用环境变量打开。
```bash
cd diskann-bench
./run_milvus_linux.sh up       # = docker compose up -d，等健康
# ./run_milvus_linux.sh logs / down / ps / purge
```
- gRPC=`127.0.0.1:19530`，metrics=`9091`，MinIO 控制台=`http://localhost:9001`（minioadmin/minioadmin）。
- 数据走真实 MinIO → **测数据流动时 `--data-dir ./volumes/minio`**（binlog 与索引产物是真实对象字节）：
  ```bash
  python bench_diskann.py --nb 10000 --nq 100 --dim 128 --topk 10 --data-dir ./volumes/minio
  ./sizes.sh ./volumes/minio
  ```

### 1b. Apple `container` 路径（macOS 26 / Apple Silicon，无 Docker）
```bash
cd diskann-bench
./run_milvus_apple.sh start    # container 语法；配置走环境变量(免单文件挂载)
./run_milvus_apple.sh ip       # 取容器 IP（若 127.0.0.1 端口连不上就用它）
# ./run_milvus_apple.sh logs / stop / rm / purge
```
要点（已在脚本里处理）：
- 镜像多架构，Apple Silicon 自动取 **arm64 原生**，无需模拟；
- `container` 不支持 `--security-opt` / `--health-cmd`，已去掉；
- DiskANN 开关用 **`-e QUERYNODE_ENABLEDISK=true`** 覆盖（formatKey 机制），不挂 user.yaml；
- 若 `127.0.0.1:19530` 因 Apple container 端口模型连不上，用 `./run_milvus_apple.sh ip` 拿到 IP，
  再 `python bench_diskann.py --host <IP> ...`。

> 默认 19530=gRPC，9091=metrics/health。

## 2. 装客户端并跑基准

```bash
pip install -U pymilvus numpy
python bench_diskann.py --nb 10000 --nq 100 --dim 128 --topk 10 \
       --data-dir ./volumes/milvus
```

输出每阶段：`groundtruth / insert / flush / build_index / load / search` 的
**墙钟时间 + 该阶段后磁盘占用 + 磁盘增量(Δ)**，最后给 `QPS` 与 `recall@topk`。

- `build_index` 这一段的时间 = 服务端 DiskANN 构建（含 `.bin` 格式转换 + Vamana 建图 + PQ）。
- `load` = QueryNode 下载索引到本地盘 + knowhere `Deserialize`。
- 想分离“转换 vs 建图”，看下一步的服务端指标，或后续走方案 C（C++ 微基准）。

## 3. 数据流动量 + 服务端逐阶段指标

```bash
./sizes.sh ./volumes/milvus
```
给出：
- 磁盘字节按 `insert_log(binlog)` / `index_files(索引产物)` / `stats_log` 拆分；
- 服务端 histogram：`datanode_*_latency`(LoadField/Decode/KnowhereBuild/Encode/Save)、
  `datacoord_segment_flush_duration`、`querynode_load_segment/sq_latency` 的 `_sum`(秒) 与 `_count`(次)；
- 流量字节指标（flushed_size / receive_bytes 等）。

把 `_sum/_count` 相除即得各阶段平均耗时——这是比客户端墙钟更细的服务端拆分。

## 4. 想要完整链路 trace（可选，更细的时间瀑布）

编辑 `user.yaml` 打开 `trace.exporter: otlp` + 起一个 Jaeger：
```bash
docker run -d --name jaeger -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one:latest
./run_milvus.sh stop && ./run_milvus.sh start    # 重启生效
```
然后在 http://localhost:16686 查 span：`SegCoreReadDiskIndexFile`、
`SegCoreEngineLoadDiskIndex`、`SegCoreSearch` 等。

## 调参快速实验
- 召回 vs 延迟：`--search-list 64/128/256`（必须 ≥ topk）。
- 规模影响：`--nb 100000`、`--dim 768` 模拟更接近 VectorDBBench 的体量。
- 注：当前用随机向量 + 自算精确 groundtruth，召回口径自洽；换真实 SIFT/Cohere 只需替换 `base/query` 加载部分。
