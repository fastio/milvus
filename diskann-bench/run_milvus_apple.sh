#!/usr/bin/env bash
# 用 Apple `container`(macOS 26 / Apple Silicon)启动 Milvus standalone。
# 与 Docker 版差异:命令为 container；不支持 --security-opt/--health-cmd;
# 配置改用环境变量覆盖(免单文件挂载);embedEtcd 用目录挂载;数据用目录挂载。
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="docker.io/milvusdb/milvus:v3.0-beta"   # 多架构, Apple Silicon 自动取 arm64
NAME="milvus-diskann-bench"
MEM="${MEM:-8G}"
CPUS="${CPUS:-4}"

prep() {
  mkdir -p cfg volumes/milvus
  cat > cfg/embedEtcd.yaml <<'EOF'
listen-client-urls: http://0.0.0.0:2379
advertise-client-urls: http://0.0.0.0:2379
quota-backend-bytes: 4294967296
auto-compaction-mode: revision
auto-compaction-retention: '1000'
EOF
}

start() {
  if container ls 2>/dev/null | grep -q "$NAME"; then echo "already running"; show; exit 0; fi
  container rm "$NAME" 2>/dev/null || true
  prep
  echo "starting (arm64 native, mem=$MEM cpus=$CPUS) ..."
  container run -d --name "$NAME" \
    -m "$MEM" -c "$CPUS" \
    -e ETCD_USE_EMBED=true \
    -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
    -e ETCD_CONFIG_PATH=/cfg/embedEtcd.yaml \
    -e COMMON_STORAGETYPE=local \
    -e DEPLOY_MODE=STANDALONE \
    -e QUERYNODE_ENABLEDISK=true \
    -e DATACOORD_SEGMENT_SEALPROPORTION=0.01 \
    -v "$(pwd)/cfg:/cfg" \
    -v "$(pwd)/volumes/milvus:/var/lib/milvus" \
    -p 19530:19530 -p 9091:9091 \
    "$IMAGE" milvus run standalone
  echo -n "waiting for healthy"
  IP=""
  for _ in $(seq 1 60); do
    IP=$(container inspect "$NAME" 2>/dev/null | grep -oE '"(address|ipv4|ip)"[: ]+"[0-9.]+"' | grep -oE '[0-9.]+' | head -1 || true)
    # localhost 优先, 不通再试容器 IP
    if curl -sf http://127.0.0.1:9091/healthz >/dev/null 2>&1; then echo " ... up via 127.0.0.1"; show; exit 0; fi
    if [ -n "$IP" ] && curl -sf "http://$IP:9091/healthz" >/dev/null 2>&1; then echo " ... up via $IP"; show; exit 0; fi
    echo -n "."; sleep 3
  done
  echo; echo "未就绪,看日志: container logs $NAME"; exit 1
}

show() {
  echo "----"; container ls 2>/dev/null | grep -E "ID|$NAME" || true
  IP=$(container inspect "$NAME" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
  echo "如果 127.0.0.1:19530 连不上(Apple container 端口模型差异),改用容器 IP: ${IP:-未取到}"
  echo "  python bench_diskann.py --host ${IP:-127.0.0.1} --data-dir ./volumes/milvus"
}

case "${1:-start}" in
  start) start ;;
  stop)  container stop "$NAME" ;;
  logs)  container logs -f "$NAME" ;;
  ip)    container inspect "$NAME" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | head -1 ;;
  rm)    container rm -f "$NAME" 2>/dev/null || true; echo "removed (data kept in ./volumes)";;
  purge) container rm -f "$NAME" 2>/dev/null || true; rm -rf volumes cfg; echo "removed + data";;
  *) echo "usage: $0 {start|stop|logs|ip|rm|purge}"; exit 1;;
esac
