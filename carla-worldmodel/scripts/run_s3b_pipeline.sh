#!/usr/bin/env bash
# End-to-end Stage 3b (lane-locked offline-to-online DreamerV3) pipeline for a detached Herdr shell.
# Phases:
#   1. Collect ~105k lane-locked expert + recovery steps across Town01-05 + 210 AI cars + 8 weathers
#   2. Offline pretrain DreamerV3 size25m (6,000 updates) + quick offline-only baseline eval
#   3. Online DreamerV3 RL fine-tuning to TARGET_STEPS (default 300k), auto-stopping parallel.py cleanly
#   4. 4-way deterministic 2,500-step HD multi-camera eval + report + per-episode audit summary
#   5. Cleanly stop CARLA servers and return to the interactive Herdr shell (GPUs stay reserved!)
set -euo pipefail

ROOT=/home/AMD/absheikh/carla-worldmodel
CARLA=/tmp/absheikh_carla
TARGET_STEPS="${TARGET_STEPS:-300000}"
export CARLA_DIR="$CARLA"
cd "$ROOT"
mkdir -p runs runs/expert_s3b runs/carla_s3b_offline runs/carla_s3b runs/eval_s3b_offline runs/eval_s3b runs/report_s3b

LOG="$ROOT/runs/herdr_s3b_${SLURM_JOB_ID:-manual}.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== [$(date)] herdr Stage 3b pipeline starting (job=${SLURM_JOB_ID:-none} host=$(hostname) target=${TARGET_STEPS}) ==="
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

# 2. Re-apply dreamerv3.patch cleanly if needed (idempotent check).
(
  cd dreamerv3
  if ! grep -q "steer_smooth: 0.65" dreamerv3/configs.yaml; then
    git checkout -- dreamerv3/agent.py dreamerv3/configs.yaml dreamerv3/main.py embodied/jax/agent.py embodied/jax/internal.py embodied/jax/transform.py
    git apply ../patches/dreamerv3.patch
  fi
  cp -f ../envs/carla.py embodied/envs/carla.py
)

# 3. Boot 6 Epic CARLA servers on GPUs 0-5 (clean teardown when this script exits).
SRV_LOG="$CARLA/herdr_s3b_srvs_${SLURM_JOB_ID:-manual}.log"
SRV_PID=""
TRAIN_PID=""
WATCH_PID=""
cleanup() {
  echo "=== [$(date)] cleaning up Stage 3b helpers (GPU reservation stays alive) ==="
  for p in "$WATCH_PID" "$TRAIN_PID" "$SRV_PID"; do
    if [ -n "$p" ]; then
      pkill -P "$p" 2>/dev/null || true
      kill "$p" 2>/dev/null || true
    fi
  done
  pkill -9 -u "$USER" -f "[C]arlaUE4-Linux-Shipping" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

pkill -9 -u "$USER" -f "[C]arlaUE4-Linux-Shipping" 2>/dev/null || true
sleep 2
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

# 4. Phase 1: Collect ~105k clean lane-locked expert + recovery steps (skip if already done).
if [ ! -f runs/expert_s3b/expert_summary.json ]; then
  echo "=== [$(date)] Phase 1: collecting 105k lane-locked expert steps across Town01-05 ==="
  rm -rf runs/expert_s3b/replay
  .venv/bin/python scripts/collect_expert.py \
    --out_dir runs/expert_s3b/replay \
    --envs 6 \
    --steps_per_worker 17500 \
    --towns Town01,Town02,Town03,Town04,Town05,Town04 \
    --traffic 35 \
    --weather_rand \
    --size 128 \
    --length 1000 \
    --stall_steps 150 \
    --target_speed 10.5 \
    --spawn_jitter 0.75 \
    --port_base 2000 \
    --port_stride 10 \
    --tm_port_base 8000 \
    --seed 42
fi

# 5. Phase 2: Offline pretraining (6,000 updates on GPU 6) + quick offline baseline eval.
if [ ! -f runs/carla_s3b_offline/ckpt/agent/latest ]; then
  echo "=== [$(date)] Phase 2: offline world-model + critic + BC pretraining (6,000 updates) ==="
  rm -rf runs/carla_s3b_offline runs/carla_s3b
  mkdir -p runs/carla_s3b_offline runs/carla_s3b
  CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    .venv/bin/python scripts/offline_pretrain.py \
      --src_replay runs/expert_s3b/replay \
      --offline_dir runs/carla_s3b_offline \
      --online_dir runs/carla_s3b \
      --updates 6000 \
      --log_every 200 \
      --save_every 1500 \
      --bc_scale 1.0 \
      --value_scale 0.5 \
      --repval_scale 0.3 \
      --train_ratio 64.0 \
      --seed 0
elif [ ! -f runs/carla_s3b/ckpt/replay/latest ]; then
  echo "=== [$(date)] Phase 2 (resume): seeding runs/carla_s3b/ckpt/replay from existing offline ckpt ==="
  CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    .venv/bin/python scripts/offline_pretrain.py \
      --src_replay runs/expert_s3b/replay \
      --offline_dir runs/carla_s3b_offline \
      --online_dir runs/carla_s3b \
      --train_ratio 64.0 \
      --seed 0 \
      --seed_replay_only
fi

OFF_CKPT="runs/carla_s3b_offline/ckpt/agent/$(cat runs/carla_s3b_offline/ckpt/agent/latest)"
if [ ! -f runs/eval_s3b_offline/town04_hw/summary.json ]; then
  echo "=== [$(date)] Phase 2b: offline-only baseline eval (Town04 & unseen Town10HD, 1000 steps each) ==="
  CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    .venv/bin/python scripts/eval_carla.py \
      --ckpt "$OFF_CKPT" --out_dir runs/eval_s3b_offline/town04_hw \
      --town Town04 --port 2000 --tm_port 8100 --traffic 35 --steps 1000 --no_record &
  E1=$!
  CUDA_VISIBLE_DEVICES=7 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    .venv/bin/python scripts/eval_carla.py \
      --ckpt "$OFF_CKPT" --out_dir runs/eval_s3b_offline/zeroshot_t10_w \
      --town Town10HD --port 2010 --tm_port 8110 --traffic 30 --weather_rand --steps 1000 --no_record &
  E2=$!
  wait "$E1" "$E2"
fi

# 6. Phase 3: Online DreamerV3 RL fine-tuning with clean auto-stop at TARGET_STEPS.
CUR_STEP=$(.venv/bin/python - <<'PY'
import json, pathlib
p = pathlib.Path('runs/carla_s3b/metrics.jsonl')
if not p.exists():
  print(0)
else:
  last = [l for l in p.read_text().splitlines() if l.strip()]
  print(int(json.loads(last[-1]).get('step', 0)) if last else 0)
PY
)

if [ "$CUR_STEP" -lt "$TARGET_STEPS" ]; then
  echo "=== [$(date)] Phase 3: online DreamerV3 RL fine-tuning (cur=${CUR_STEP} -> target=${TARGET_STEPS}) ==="
  (
    export CUDA_VISIBLE_DEVICES=6
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    cd dreamerv3
    exec ../.venv/bin/python dreamerv3/main.py \
      --configs carla carla128 size25m \
      --script parallel \
      --task carla_Town01 \
      --logdir ../runs/carla_s3b \
      --run.from_checkpoint "../${OFF_CKPT}" \
      --run.envs 6 \
      --run.eval_envs 0 \
      --run.steps "$TARGET_STEPS" \
      --run.train_ratio 64 \
      --run.save_every 300 \
      --agent.loss_scales.bc 0.0 \
      --agent.loss_scales.policy 1.0 \
      --env.carla.towns Town01,Town02,Town03,Town04,Town05,Town04 \
      --env.carla.traffic 35 \
      --env.carla.weather_rand True \
      --env.carla.max_dist 3.2 \
      --env.carla.stall_steps 150 \
      --env.carla.steer_smooth 0.65 \
      --env.carla.steer_rate 0.16 \
      --env.carla.smooth_cost 0.10
  ) > runs/carla_s3b/train_stdout.log 2>&1 &
  TRAIN_PID=$!

  # Background step watcher: parallel.py never auto-exits on --run.steps, so watch metrics.jsonl.
  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 20
    S=$(.venv/bin/python - <<'PY'
import json, pathlib
p = pathlib.Path('runs/carla_s3b/metrics.jsonl')
if not p.exists():
  print(0)
else:
  last = [l for l in p.read_text().splitlines() if l.strip()]
  print(int(json.loads(last[-1]).get('step', 0)) if last else 0)
PY
)
    echo "[s3b-watch $(date +%H:%M:%S)] step=${S}/${TARGET_STEPS}"
    if [ "$S" -ge "$TARGET_STEPS" ]; then
      echo "=== [$(date)] reached target step ${S} >= ${TARGET_STEPS}; waiting for latest checkpoint to flush ==="
      # Wait up to 340s for a fresh checkpoint save past TARGET_STEPS (save_every=300s), then cleanly stop.
      BEFORE=$(cat runs/carla_s3b/ckpt/agent/latest 2>/dev/null || echo none)
      for _ in $(seq 1 35); do
        sleep 10
        NOW=$(cat runs/carla_s3b/ckpt/agent/latest 2>/dev/null || echo none)
        if [ "$NOW" != "$BEFORE" ] && [ "$NOW" != "none" ]; then
          sleep 5
          break
        fi
      done
      echo "=== [$(date)] stopping parallel.py cleanly at checkpoint $(cat runs/carla_s3b/ckpt/agent/latest 2>/dev/null) ==="
      pkill -TERM -P "$TRAIN_PID" 2>/dev/null || true
      kill -TERM "$TRAIN_PID" 2>/dev/null || true
      sleep 5
      pkill -KILL -P "$TRAIN_PID" 2>/dev/null || true
      kill -KILL "$TRAIN_PID" 2>/dev/null || true
      break
    fi
  done
  wait "$TRAIN_PID" 2>/dev/null || true
  TRAIN_PID=""
fi

# 7. Phase 4: 4-way deterministic 2,500-step HD multi-camera evaluation.
CKPT="runs/carla_s3b/ckpt/agent/$(cat runs/carla_s3b/ckpt/agent/latest)"
echo "=== [$(date)] Phase 4: 4-way deterministic HD eval from $CKPT ==="
rm -rf runs/eval_s3b
mkdir -p runs/eval_s3b

CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python scripts/eval_carla.py \
    --ckpt "$CKPT" --out_dir runs/eval_s3b/zeroshot_t10 \
    --town Town10HD --port 2000 --tm_port 8100 --traffic 30 --weather ClearSunset --steps 2500 \
    > runs/eval_s3b/zeroshot_t10.log 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python scripts/eval_carla.py \
    --ckpt "$CKPT" --out_dir runs/eval_s3b/zeroshot_t10_w \
    --town Town10HD --port 2010 --tm_port 8110 --traffic 30 --weather_rand --steps 2500 \
    > runs/eval_s3b/zeroshot_t10_w.log 2>&1 &
P2=$!

CUDA_VISIBLE_DEVICES=7 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python scripts/eval_carla.py \
    --ckpt "$CKPT" --out_dir runs/eval_s3b/town04_hw \
    --town Town04 --port 2020 --tm_port 8120 --traffic 35 --weather ClearSunset --steps 2500 \
    > runs/eval_s3b/town04_hw.log 2>&1 &
P3=$!

CUDA_VISIBLE_DEVICES=7 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python scripts/eval_carla.py \
    --ckpt "$CKPT" --out_dir runs/eval_s3b/town03_w \
    --town Town03 --port 2030 --tm_port 8130 --traffic 35 --weather_rand --steps 2500 \
    > runs/eval_s3b/town03_w.log 2>&1 &
P4=$!

wait "$P1" "$P2" "$P3" "$P4"
echo "=== [$(date)] all 4 deterministic evals finished ==="

# 8. Build learning curve, dream video, and per-episode lane/smoothness audit summary.
.venv/bin/python scripts/report.py runs/carla_s3b runs/report_s3b > runs/eval_s3b/report_stdout.txt 2>&1 || true

.venv/bin/python - <<'PY' | tee runs/eval_s3b/audit_summary.txt
import json, pathlib, statistics

for name in ('zeroshot_t10', 'zeroshot_t10_w', 'town04_hw', 'town03_w'):
  p = pathlib.Path('runs/eval_s3b') / name / 'rec' / 'steps.jsonl'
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
        f">0.4={sum(x>0.4 for x in all_lat)/len(all_lat)*100:.1f}% "
        f">0.6={sum(x>0.6 for x in all_lat)/len(all_lat)*100:.1f}% "
        f">0.9={sum(x>0.9 for x in all_lat)/len(all_lat)*100:.1f}%")
  for i, ep in enumerate(eps):
    lats = [r['lat_err'] for r in ep]
    st = [r['steer'] for r in ep]
    ds = [abs(st[j]-st[j-1]) for j in range(1, len(st))]
    flips = sum(1 for j in range(2, len(st))
                if (st[j]-st[j-1])*(st[j-1]-st[j-2]) < 0
                and abs(st[j]-st[j-1]) > 0.012 and abs(st[j-1]-st[j-2]) > 0.012)
    sol = sum(1 for r in ep if r.get('solid_hit'))
    dsh = sum(1 for r in ep if r.get('dashed_hit'))
    tir = sum(1 for r in ep if r.get('tire_off'))
    end = 'COL' if ep[-1]['collided'] else ('OFF' if ep[-1]['offroad'] else ('TIME' if ep[-1]['last'] else 'CUT'))
    print(f"  ep{i:02d}: n={len(ep):4d} ({len(ep)/10:4.1f}s) dist={ep[-1]['route_dist']:5.1f}m "
          f"sp={statistics.mean(r['speed'] for r in ep)*3.6:4.1f}km/h "
          f"lat(med/max)={statistics.median(lats):.2f}/{max(lats):.2f}m "
          f">0.6={sum(x>0.6 for x in lats)/len(lats)*100:4.1f}% "
          f"sol={sol:2d} dsh={dsh:2d} ds={statistics.mean(ds) if ds else 0:.3f} "
          f"flips/s={flips/max(0.1,len(ep)/10):.1f} end={end}")
PY

echo "=== [$(date)] HERDR_S3B_PIPELINE_DONE (GPUs still reserved!) ==="
