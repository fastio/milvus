#!/usr/bin/env bash
# 数据流动量 + 服务端逐阶段指标快照。
set -uo pipefail
cd "$(dirname "$0")"
VOL="${1:-./volumes/milvus}"
METRICS="${2:-http://127.0.0.1:9091/metrics}"

echo "===== 磁盘字节分布 ($VOL) ====="
if [ -d "$VOL" ]; then
  du -sh "$VOL" 2>/dev/null
  echo "--- 按类型 (binlog / index / stats / delta) ---"
  for kind in insert_log index_files stats_log delta_log; do
    paths=$(find "$VOL" -type d -name "$kind" 2>/dev/null)
    if [ -n "$paths" ]; then
      total=$(echo "$paths" | xargs du -sk 2>/dev/null | awk '{s+=$1} END{print s}')
      printf "  %-12s %8s MB\n" "$kind" "$(awk "BEGIN{printf \"%.1f\", ${total:-0}/1024}")"
    fi
  done
else
  echo "  (目录不存在，确认 run_milvus.sh 的 volumes 路径)"
fi

echo
echo "===== 服务端逐阶段指标 (histogram _sum 秒 / _count 次) ====="
curl -s "$METRICS" 2>/dev/null | grep -E \
  'milvus_(datanode_(load_field|decode_field|build_index|encode_index|save_index|knowhere_build_index)_latency|datacoord_segment_flush_duration|querynode_(load_segment|sq)_latency)_(sum|count)\{' \
  | grep -vE '#' | sort || echo "  (拿不到指标，确认 9091 端口可达)"

echo
echo "===== 数据流动量指标 (bytes) ====="
curl -s "$METRICS" 2>/dev/null | grep -E 'milvus_(datacoord_.*flushed_size|.*receive_bytes|.*read_req_send_bytes)' \
  | grep -vE '#|0$' | head -20 || true
