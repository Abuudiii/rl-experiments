#!/usr/bin/env bash
# Runs Stage 2b training (auto-resuming runs/carla_s2b to 500k steps), 4 deterministic HD evals,
# report + per-episode audit summary, then cleans up CARLA servers and returns to the shell
# WITHOUT releasing the Slurm GPU reservation.
set -euo pipefail

ROOT=/home/AMD/absheikh/carla-worldmodel
CARLA=/tmp/absheikh_carla
export CARLA_DIR="$CARLA"
cd "$ROOT"
mkdir -p runs runs/eval_s2b runs/report_s2b

LOG="$ROOT/runs/herdr_s2b_${SLURM_JOB_ID:-manual}.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== [$(date)] herdr Stage 2b pipeline starting (job=${SLURM_JOB_ID:-none} host=$(hostname)) ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader

# 1. Ensure CARLA 0.9.16 is unpacked locally in /tmp.
if [ ! -x "$CARLA/CarlaUE4.sh" ]; then
  echo "=== [$(date)] downloading & extracting CARLA 0.9.16 ==="
  mkdir -p "$CARLA"
  curl -fSL -o "$CARLA/CARLA_0.9.16.tar.gz.part" https://downloads.carlasim.com/Linux/CARLA_0.9.16.tar.gz
  mv "$CARLA/CARLA_0.9.16.tar.gz.part" "$CARLA/CARLA_0.9.16.tar.gz"
  tar -xzf "$CARLA/CARLA_0.9.16.tar.gz" -C "$CARLA"
  rm -f "$CARLA/CARLA_0.9.16.tar.gz"
fi

# 2. Boot 6 Epic CARLA servers on GPUs 0-5 (clean teardown when this script exits).
SRV_LOG="$CARLA/herdr_srvs_${SLURM_JOB_ID:-manual}.log"
SRV_PID=""
cleanup() {
  echo "=== [$(date)] cleaning up CARLA servers (GPU reservation stays alive) ==="
  if [ -n "$SRV_PID" ]; then
    pkill -P "$SRV_PID" 2>/dev/null || true
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  pkill -u "$USER" -f "[C]arlaUE4" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

bash scripts/carla_servers.sh 2000 10 0,1,2,3,4,5 Epic > "$SRV_LOG" 2>&1 &
SRV_PID=$!
for i in $(seq 1 180); do
  if grep -q "ALL_CARLA_SERVERS_READY (6)" "$SRV_LOG" 2>/dev/null; then
    echo "=== [$(date)] 6 CARLA servers ready (${i}x3s) ==="
    break
  fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "CARLA_SERVERS_EXITED_EARLY"
    cat "$SRV_LOG"
    exit 1
  fi
  sleep 3
done
grep -q "ALL_CARLA_SERVERS_READY (6)" "$SRV_LOG" || { cat "$SRV_LOG"; exit 1; }

# 3. Wait for live handover lock to clear (prevents dual writes during job switch).
if [ -f runs/carla_s2b/.wait_handover ]; then
  echo "READY_FOR_HANDOVER"
  while [ -f runs/carla_s2b/.wait_handover ]; do
    sleep 2
  done
  echo "=== [$(date)] handover released, resuming runs/carla_s2b ==="
fi

# 4. Train / auto-resume DreamerV3 Stage 2b to 500,000 steps on GPU 6.
echo "=== [$(date)] starting DreamerV3 carla_s2b training (target 500k steps) ==="
(
  export CUDA_VISIBLE_DEVICES=6
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  cd dreamerv3
  ../.venv/bin/python dreamerv3/main.py \
    --configs carla carla128 size25m \
    --script parallel \
    --task carla_Town01 \
    --logdir ../runs/carla_s2b \
    --run.envs 6 \
    --run.eval_envs 0 \
    --run.steps 500000 \
    --run.train_ratio 64 \
    --env.carla.towns Town01,Town02,Town03,Town04,Town05,Town04 \
    --env.carla.traffic 35 \
    --env.carla.weather_rand True \
    --env.carla.stall_steps 150 \
    --env.carla.steer_smooth 0.35 \
    --env.carla.steer_rate 0.22 \
    --env.carla.smooth_cost 0.15
)
echo "=== [$(date)] training finished ==="

# 5. Deterministic evaluation + multi-camera HD recording (4 parallel evals).
CKPT=$(cat runs/carla_s2b/ckpt/agent/latest)
CKPT_PATH="../runs/carla_s2b/ckpt/agent/$CKPT"
echo "=== [$(date)] running 4 deterministic evals from $CKPT_PATH ==="
rm -rf runs/eval_s2b
mkdir -p runs/eval_s2b

run_eval() {
  local name=$1 gpu=$2 port=$3 tm=$4 town=$5 traffic=$6 weather=$7 wrand=$8
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    cd dreamerv3
    ../.venv/bin/python dreamerv3/main.py \
      --configs carla carla128 size25m \
      --script eval_only \
      --task "carla_${town}" \
      --logdir "../runs/eval_s2b/${name}" \
      --run.from_checkpoint "$CKPT_PATH" \
      --run.envs 1 \
      --run.steps 2500 \
      --run.log_every 30 \
      --env.carla.port_base "$port" \
      --env.carla.tm_port_base "$tm" \
      --env.carla.towns "$town" \
      --env.carla.traffic "$traffic" \
      --env.carla.weather "$weather" \
      --env.carla.weather_rand "$wrand" \
      --env.carla.stall_steps 150 \
      --env.carla.steer_smooth 0.35 \
      --env.carla.steer_rate 0.22 \
      --env.carla.smooth_cost 0.15 \
      --env.carla.record "../runs/eval_s2b/${name}/rec"
  ) > "runs/eval_s2b/${name}.log" 2>&1
}

run_eval zeroshot_t10   6 2000 8100 Town10HD 30 ClearSunset False &
P1=$!
run_eval zeroshot_t10_w 6 2010 8110 Town10HD 30 ClearSunset True  &
P2=$!
run_eval town04_hw      7 2020 8120 Town04   35 ClearSunset False &
P3=$!
run_eval town03_w       7 2030 8130 Town03   35 ClearSunset True  &
P4=$!

wait "$P1" "$P2" "$P3" "$P4"
echo "=== [$(date)] all 4 evals finished ==="

# 6. Build learning curve, copy dream video, and write full per-episode audit summary.
.venv/bin/python scripts/report.py runs/carla_s2b runs/report_s2b \
  --eval runs/eval_s2b/zeroshot_t10 runs/eval_s2b/zeroshot_t10_w runs/eval_s2b/town04_hw runs/eval_s2b/town03_w \
  > runs/eval_s2b/report_stdout.txt 2>&1

.venv/bin/python - <<'PY' | tee runs/eval_s2b/audit_summary.txt
import json, pathlib, statistics

for name in ('zeroshot_t10', 'zeroshot_t10_w', 'town04_hw', 'town03_w'):
  p = pathlib.Path('runs/eval_s2b') / name / 'rec' / 'steps.jsonl'
  if not p.exists():
    print(f'=== {name}: MISSING ===')
    continue
  rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
  eps, cur = [], []
  for r in rows:
    if r.get('first') and cur:
      eps.append(cur); cur = []
    cur.append(r)
    if r.get('last'):
      eps.append(cur); cur = []
  if cur:
    eps.append(cur)
  print(f'\n=== {name} ({len(eps)} eps) ===')
  dists = [ep[-1]['route_dist'] for ep in eps]
  cols = sum(1 for ep in eps if ep[-1]['collided'])
  all_lat = [r['lat_err'] for ep in eps for r in ep]
  print(f"summary: max_dist={max(dists):.1f}m med_dist={statistics.median(dists):.1f}m "
        f"cols={cols}/{len(eps)} med_lat={statistics.median(all_lat):.2f}m "
        f"frac_lat>0.8={sum(x>0.8 for x in all_lat)/len(all_lat)*100:.1f}%")
  for i, ep in enumerate(eps):
    lats = [r['lat_err'] for r in ep]
    st = [r['steer'] for r in ep]
    ds = [abs(st[j]-st[j-1]) for j in range(1, len(st))]
    flips = sum(1 for j in range(2, len(st))
                if (st[j]-st[j-1])*(st[j-1]-st[j-2]) < 0
                and abs(st[j]-st[j-1]) > 0.02 and abs(st[j-1]-st[j-2]) > 0.02)
    sol = sum(1 for r in ep if r.get('solid_hit'))
    tir = sum(1 for r in ep if r.get('tire_off'))
    end = 'COL' if ep[-1]['collided'] else ('OFF' if ep[-1]['offroad'] else 'TIME')
    print(f"  ep{i:02d}: n={len(ep):4d} ({len(ep)/10:4.1f}s) dist={ep[-1]['route_dist']:5.1f}m "
          f"sp={statistics.mean(r['speed'] for r in ep):4.1f}m/s "
          f"lat(med/max)={statistics.median(lats):.2f}/{max(lats):.2f}m >0.8={sum(x>0.8 for x in lats)/len(lats)*100:4.1f}% "
          f"sol={sol:2d} tire={tir:3d} ds={statistics.mean(ds) if ds else 0:.3f} "
          f"flips/s={flips/(len(ep)/10):.1f} end={end}")
PY

echo "=== [$(date)] HERDR_S2B_PIPELINE_DONE (GPUs still reserved!) ==="
