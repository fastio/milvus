#!/usr/bin/env bash
# Linux + Docker(docker compose)启停 Milvus standalone(etcd + 真实 MinIO + standalone)。
# 数据落在 ./volumes/{etcd,minio,milvus}。MinIO 控制台: http://localhost:9001 (minioadmin/minioadmin)
set -euo pipefail
cd "$(dirname "$0")"
export DOCKER_VOLUME_DIRECTORY="$(pwd)"

# 兼容新旧 compose 写法
if docker compose version >/dev/null 2>&1; then DC="docker compose"; else DC="docker-compose"; fi

wait_healthy() {
  echo -n "waiting for milvus healthy"
  for _ in $(seq 1 80); do
    if curl -sf http://127.0.0.1:9091/healthz >/dev/null 2>&1; then echo " ... up"; return 0; fi
    echo -n "."; sleep 3
  done
  echo; echo "未就绪, 看日志: $DC logs standalone"; return 1
}

case "${1:-up}" in
  up|start)
    $DC up -d
    wait_healthy
    echo "gRPC=127.0.0.1:19530  metrics=127.0.0.1:9091  minio_console=127.0.0.1:9001"
    echo "下一步: python bench_diskann.py --data-dir ./volumes/minio"
    ;;
  down|stop) $DC down ;;
  logs)      $DC logs -f "${2:-standalone}" ;;
  ps)        $DC ps ;;
  purge)     $DC down -v 2>/dev/null || true; rm -rf volumes; echo "removed containers + data" ;;
  *) echo "usage: $0 {up|down|logs [svc]|ps|purge}"; exit 1;;
esac
