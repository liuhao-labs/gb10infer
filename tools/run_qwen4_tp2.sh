#!/usr/bin/env bash
set -euo pipefail

# Two-node NVIDIA DGX Spark (GB10) Qwen4-35B-A3B-W4A16-FP8PLE hybrid TP=2 +
# zero-copy dual-rail RDMA launcher.
#
# Usage:
#   On node 0 (rank 0):
#     MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0
#   On node 1 (rank 1):
#     MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank1
#   Stop local rank:
#     ./tools/run_qwen4_tp2.sh stop [rank0|rank1]

ROLE="${1:-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
IMAGE="${IMAGE:-local/vllm-qwen35:26.07-xgrammar-0.2.4}"
MODEL_ROOT="${MODEL_ROOT:-${HOME}/models/qwen4-35b-a3b-w4a16-fp8ple}"
MODEL_SNAP="${MODEL_SNAP:-ee8dacf40c7a45f43a4ede1843499e99cbfb09b1}"
RDMA_DIR="${RDMA_DIR:-${HOME}/.cache/gb10infer/rdma}"
CACHE_VOL="${CACHE_VOL:-gb10infer-qwen4-cache}"

MASTER_ADDR="${MASTER_ADDR:-10.0.1.2}"
MASTER_PORT="${MASTER_PORT:-29647}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18247}"

GB10_EP_MODE="${GB10_EP_MODE:-tp2}"
GB10_HC_TP2="${GB10_HC_TP2:-1}"
GB10_PLE_RANK1_ONLY="${GB10_PLE_RANK1_ONLY:-1}"
GB10_MOE_WIRE_DTYPE="${GB10_MOE_WIRE_DTYPE:-bf16}"
GB10_QWEN4_LINEAR_W4A16="${GB10_QWEN4_LINEAR_W4A16:-off}"
GB10_RDMA_QPS_PER_RAIL="${GB10_RDMA_QPS_PER_RAIL:-2}"
GB10_RDMA_GID_INDEX="${GB10_RDMA_GID_INDEX:-3}"
GB10_RDMA_HUGEPAGE="${GB10_RDMA_HUGEPAGE:-0}"
GB10_MOE_DUAL_STREAM="${GB10_MOE_DUAL_STREAM:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-512}"
GB10_PROFILE_STEPS="${GB10_PROFILE_STEPS:-0}"
SLEEP_ON_READBACK="${SLEEP_ON_READBACK:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ "$ROLE" == "stop" ]]; then
  TARGET="${2:-all}"
  if [[ "$TARGET" == "rank0" || "$TARGET" == "all" ]]; then
    docker rm -f gb10-tp2-r0 >/dev/null 2>&1 || true
  fi
  if [[ "$TARGET" == "rank1" || "$TARGET" == "all" ]]; then
    docker rm -f gb10-tp2-r1 >/dev/null 2>&1 || true
  fi
  exit 0
fi

if [[ "$ROLE" == "rank0" ]]; then
  NODE_RANK=0
  NAME="gb10-tp2-r0"
  RDMA_HCAS="${GB10_RDMA_HCAS:-rocep1s0f0,roceP2p1s0f0}"
  NCCL_HCA="${NCCL_IB_HCA:-=rocep1s0f0:1,roceP2p1s0f0:1}"
  IFNAME="${NCCL_SOCKET_IFNAME:-=enp1s0f0np0}"
elif [[ "$ROLE" == "rank1" ]]; then
  NODE_RANK=1
  NAME="gb10-tp2-r1"
  RDMA_HCAS="${GB10_RDMA_HCAS:-rocep1s0f1,roceP2p1s0f1}"
  NCCL_HCA="${NCCL_IB_HCA:-=rocep1s0f1:1,roceP2p1s0f1:1}"
  IFNAME="${NCCL_SOCKET_IFNAME:-=enp1s0f1np1}"
else
  echo "Usage: MASTER_ADDR=<rank0-ip> $0 {rank0|rank1|stop}" >&2
  exit 2
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true

CLI_ARGS=(
  --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK"
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT"
  -m gb10infer serve --expert-parallel
  --model "/weights/${MODEL_SNAP}"
  --host "$HOST" --port "$PORT"
  --mtp-depth 4 --mtp-w4a16
  --max-model-len 47648 --cache-pages 2978
  --max-seqs 8 --token-budget 512 --chunk-size "$CHUNK_SIZE"
)
if [[ "$SLEEP_ON_READBACK" == "1" ]]; then
  CLI_ARGS+=(--sleep-on-readback)
fi
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  CLI_ARGS+=($EXTRA_ARGS)
fi

docker run -d --name "$NAME" \
  --gpus all --network host --ipc private \
  --device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK \
  -v "${REPO_DIR}:/project:ro" \
  -v "${MODEL_ROOT}:/weights:ro" \
  -v "${RDMA_DIR}:/rdma:ro" \
  -v "${CACHE_VOL}:/work" \
  -e PYTHONPATH=/project/src \
  -e HF_HUB_OFFLINE=1 \
  -e OMP_NUM_THREADS=2 \
  -e TRITON_CACHE_DIR=/work/triton \
  -e FLASHINFER_WORKSPACE_BASE=/work \
  -e XDG_CACHE_HOME=/work/.cache \
  -e CUDA_CACHE_PATH=/work/.nv/ComputeCache \
  -e NCCL_CROSS_NIC=1 \
  -e NCCL_IB_GID_INDEX="$GB10_RDMA_GID_INDEX" \
  -e NCCL_IB_HCA="$NCCL_HCA" \
  -e NCCL_SOCKET_IFNAME="$IFNAME" \
  -e GB10_RDMA_SO=/rdma/gb10_rdma.so \
  -e GB10_RDMA_HCAS="$RDMA_HCAS" \
  -e GB10_RDMA_GID_INDEX="$GB10_RDMA_GID_INDEX" \
  -e GB10_RDMA_QPS_PER_RAIL="$GB10_RDMA_QPS_PER_RAIL" \
  -e GB10_RDMA_HUGEPAGE="$GB10_RDMA_HUGEPAGE" \
  -e GB10_MOE_DUAL_STREAM="$GB10_MOE_DUAL_STREAM" \
  -e GB10_EP_MODE="$GB10_EP_MODE" \
  -e GB10_HC_TP2="$GB10_HC_TP2" \
  -e GB10_PLE_RANK1_ONLY="$GB10_PLE_RANK1_ONLY" \
  -e GB10_MOE_WIRE_DTYPE="$GB10_MOE_WIRE_DTYPE" \
  -e GB10_QWEN4_LINEAR_W4A16="$GB10_QWEN4_LINEAR_W4A16" \
  -e GB10_PROFILE_STEPS="$GB10_PROFILE_STEPS" \
  --entrypoint torchrun \
  "$IMAGE" \
  "${CLI_ARGS[@]}"