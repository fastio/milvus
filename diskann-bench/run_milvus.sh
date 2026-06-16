#!/usr/bin/env bash
# 启动/停止 Milvus standalone（Docker Desktop, macOS），挂载本目录的 user.yaml 以打开 DiskANN。
# 数据与对象存储落在 ./volumes/milvus（本地文件存储）。
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="milvusdb/milvus:v3.0-beta"
NAME="milvus-diskann-bench"

cat > embedEtcd.yaml <<'EOF'
listen-client-urls: http://0.0.0.0:2379
advertise-client-urls: http://0.0.0.0:2379
quota-backend-bytes: 4294967296
auto-compaction-mode: revision
auto-compaction-retention: '1000'
EOF

start() {
  if [ "$(docker ps -q -f name=^/${NAME}$)" ]; then echo "already running"; exit 0; fi
  if [ "$(docker ps -aq -f name=^/${NAME}$)" ]; then docker start "${NAME}"; echo "restarted"; exit 0; fi
  mkdir -p volumes/milvus
  docker run -d --name "${NAME}" \
    --security-opt seccomp:unconfined \
    -e ETCD_USE_EMBED=true \
    -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
    -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml \
    -e COMMON_STORAGETYPE=local \
    -e DEPLOY_MODE=STANDALONE \
    -v "$(pwd)/volumes/milvus:/var/lib/milvus" \
    -v "$(pwd)/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml" \
    -v "$(pwd)/user.yaml:/milvus/configs/user.yaml" \
    -p 19530:19530 -p 9091:9091 -p 2379:2379 \
    --health-cmd="curl -f http://localhost:9091/healthz" \
    --health-interval=5s --health-start-period=90s --health-timeout=20s --health-retries=20 \
    "${IMAGE}" milvus run standalone
  echo -n "waiting for healthy"
  for _ in $(seq 1 60); do
    if docker ps -f name=^/${NAME}$ | grep -q healthy; then echo " ... up (19530 grpc, 9091 metrics)"; exit 0; fi
    echo -n "."; sleep 3
  done
  echo; echo "did not become healthy; check: docker logs ${NAME}"; exit 1
}

case "${1:-start}" in
  start) start ;;
  stop)  docker stop "${NAME}" ;;
  logs)  docker logs -f "${NAME}" ;;
  rm)    docker rm -f "${NAME}" 2>/dev/null || true; echo "removed container (data kept in ./volumes)";;
  purge) docker rm -f "${NAME}" 2>/dev/null || true; rm -rf volumes; echo "removed container + data";;
  *) echo "usage: $0 {start|stop|logs|rm|purge}"; exit 1;;
esac
