#!/usr/bin/env python3
"""
端到端 DiskANN 基准：逐阶段计时 + 召回 + 磁盘数据增量。
依赖: pip install -U pymilvus numpy

阶段: 建表 -> 插入 -> flush -> 建 DiskANN 索引(含服务端构建) -> 加载 -> 搜索
每阶段打印墙钟时间、吞吐；可选打印 ./volumes 磁盘增量(数据流动量)；最后给召回@topk。

用法示例:
  python bench_diskann.py --nb 10000 --nq 100 --dim 128 --topk 10 \
      --data-dir ./volumes/milvus
"""
import argparse
import os
import subprocess
import time

import numpy as np
from pymilvus import (Collection, CollectionSchema, DataType, FieldSchema,
                      connections, utility)


def du_bytes(path):
    if not path or not os.path.isdir(path):
        return None
    try:
        out = subprocess.run(["du", "-sk", path], capture_output=True, text=True, timeout=30)
        return int(out.stdout.split()[0]) * 1024
    except Exception:
        return None


def human(n):
    if n is None:
        return "n/a"
    for unit in ["B", "KB", "MB", "GB"]:
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


class Phase:
    rows = []

    def __init__(self, name, data_dir=None, prev_size=None):
        self.name, self.data_dir, self.prev_size = name, data_dir, prev_size

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        dt = time.perf_counter() - self.t
        size = du_bytes(self.data_dir)
        delta = (size - self.prev_size) if (size is not None and self.prev_size is not None) else None
        Phase.rows.append((self.name, dt, size, delta))
        print(f"  [{self.name:<14}] {dt:8.3f}s   disk={human(size):>9}  Δ={human(delta):>9}")
        Phase.last_size = size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="19530")
    ap.add_argument("--nb", type=int, default=10000, help="base 向量数 (SIFT-small 量级)")
    ap.add_argument("--nq", type=int, default=100, help="查询向量数")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--search-list", type=int, default=0, help="DiskANN search_list, 0=auto(max(topk,100))")
    ap.add_argument("--metric", default="L2", choices=["L2", "IP", "COSINE"])
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--data-dir", default="", help="volumes/milvus 路径，给了就统计每阶段磁盘增量")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    coll_name = "diskann_bench"

    print(f"== 数据准备 nb={args.nb} nq={args.nq} dim={args.dim} metric={args.metric} ==")
    rng = np.random.default_rng(args.seed)
    base = rng.random((args.nb, args.dim), dtype=np.float32)
    query = rng.random((args.nq, args.dim), dtype=np.float32)
    raw_bytes = base.nbytes
    print(f"  原始向量数据量 = {human(raw_bytes)}  (= nb*dim*4)")

    # 精确 groundtruth（暴力 L2，nb 较小时很快）
    with Phase("groundtruth"):
        d2 = (np.einsum("ij,ij->i", base, base)[None, :]
              - 2 * query @ base.T
              + np.einsum("ij,ij->i", query, query)[:, None])
        gt = np.argpartition(d2, args.topk, axis=1)[:, :args.topk]

    connections.connect(host=args.host, port=args.port)
    if utility.has_collection(coll_name):
        utility.drop_collection(coll_name)

    fields = [
        FieldSchema("id", DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema("vec", DataType.FLOAT_VECTOR, dim=args.dim),
    ]
    coll = Collection(coll_name, CollectionSchema(fields))

    dd = args.data_dir or None
    base_size = du_bytes(dd)
    Phase.last_size = base_size

    # 插入
    with Phase("insert", dd, Phase.last_size):
        for s in range(0, args.nb, args.batch):
            e = min(s + args.batch, args.nb)
            coll.insert([list(range(s, e)), base[s:e]])
    # flush(seal + 落 binlog)
    with Phase("flush", dd, Phase.last_size):
        coll.flush()
    print(f"  num_entities = {coll.num_entities}")

    # 建 DiskANN 索引（含服务端构建：CacheRawDataToDisk 转换 + Vamana 建图 + PQ）
    with Phase("build_index", dd, Phase.last_size):
        coll.create_index("vec", {"index_type": "DISKANN", "metric_type": args.metric, "params": {}})
        utility.wait_for_index_building_complete(coll_name)

    # 加载（下载索引到本地盘 + knowhere Deserialize）
    with Phase("load", dd, Phase.last_size):
        coll.load()

    # 搜索
    sl = args.search_list or max(args.topk, 100)
    sp = {"metric_type": args.metric, "params": {"search_list": sl}}
    with Phase("search", dd, Phase.last_size):
        res = coll.search(query, "vec", sp, limit=args.topk)

    # 召回
    hit = 0
    for i in range(args.nq):
        got = set(int(h.id) for h in res[i])
        hit += len(got & set(int(x) for x in gt[i]))
    recall = hit / (args.nq * args.topk)

    print("\n== 汇总 ==")
    print(f"{'phase':<16}{'time(s)':>10}{'disk_after':>12}{'disk_delta':>12}")
    for name, dt, size, delta in Phase.rows:
        print(f"{name:<16}{dt:>10.3f}{human(size):>12}{human(delta):>12}")
    qps = args.nq / next(dt for n, dt, *_ in Phase.rows if n == "search")
    print(f"\nsearch_list={sl}  QPS={qps:.1f}  recall@{args.topk}={recall:.4f}")
    print("提示: 服务端逐阶段(LoadField/Decode/KnowhereBuild/Encode/Save)见 :9091/metrics;"
          " sizes.sh 看 binlog vs index 字节占比。")


if __name__ == "__main__":
    main()
