#!/usr/bin/env bash
# Launch N headless CARLA 0.9.16 servers across specified GPUs, verifying each one finishes booting
# cleanly before starting the next (prevents the occasional UE4 Vulkan startup RenderThread stall).
#   scripts/carla_servers.sh <port_base> <port_stride> <gpu_list_csv> [quality=Epic|Low]
set -euo pipefail
PORT_BASE=${1:-2000}
PORT_STRIDE=${2:-10}
GPUS_CSV=${3:-0}
QUALITY=${4:-Epic}
CARLA=${CARLA_DIR:-/tmp/absheikh_carla}
PY=/home/AMD/absheikh/carla-worldmodel/.venv/bin/python
LOG_DIR=$CARLA/logs
mkdir -p "$LOG_DIR"

IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    pkill -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

probe_port() {
  local port=$1
  "$PY" - "$port" <<'PY' >/dev/null 2>&1
import carla, sys, os
c = carla.Client('127.0.0.1', int(sys.argv[1]))
c.set_timeout(8.0)
_ = c.get_world().get_map().name
os._exit(0)
PY
}

for i in "${!GPUS[@]}"; do
  P=$((PORT_BASE + i * PORT_STRIDE))
  G=${GPUS[$i]}
  PDIR="$CARLA/inst_${P}"
  mkdir -p "$PDIR/cache" "$PDIR/config"
  ok=0
  for attempt in 1 2 3; do
    echo "launching CARLA #$i port=$P gpu=$G quality=$QUALITY (attempt $attempt)"
    HOME="$PDIR" XDG_CACHE_HOME="$PDIR/cache" XDG_CONFIG_HOME="$PDIR/config" \
      __GL_SHADER_DISK_CACHE_PATH="$PDIR/cache" \
      "$CARLA/CarlaUE4.sh" \
      -RenderOffScreen -nosound -quality-level="$QUALITY" -carla-rpc-port="$P" \
      -graphicsadapter="$G" > "$LOG_DIR/carla_${P}.log" 2>&1 &
    pid=$!
    # Wait up to 45 s for RPC readiness and verify the server stays alive after first get_world().
    for t in $(seq 1 15); do
      sleep 3
      if ! kill -0 "$pid" 2>/dev/null; then break; fi
      if probe_port "$P"; then
        sleep 2
        if kill -0 "$pid" 2>/dev/null && probe_port "$P"; then
          ok=1
          break
        fi
      fi
    done
    if [ "$ok" = "1" ]; then
      echo "  ready: port=$P gpu=$G pid=$pid"
      PIDS+=($pid)
      break
    fi
    echo "  startup stall on port=$P gpu=$G, retrying..."
    pkill -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    sleep 3
  done
  if [ "$ok" != "1" ]; then
    echo "FAILED to start CARLA on port=$P gpu=$G after 3 attempts" >&2
    exit 1
  fi
done
echo "ALL_CARLA_SERVERS_READY (${#PIDS[@]})"
wait
