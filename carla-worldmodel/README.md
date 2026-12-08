# DreamerV3 in CARLA 0.9.16 (Multi-Town, Live AI Traffic & Zero-Shot Generalization)

A single DreamerV3 world-model agent (`size25m`, `128×128` front RGB camera + 7-dim speed/control/GPS direction vector) trained across **five CARLA towns** (`Town01`–`Town05`) with **live AI traffic** (35 NPC vehicles per town) and **8 randomized weather/lighting presets**, then evaluated **zero-shot on held-out downtown `Town10HD`** with live traffic.

Trained on 2026-12-08 on an 8× NVIDIA H100 80GB node: 6 headless `Epic`-quality CARLA 0.9.16 servers on GPUs 0–5 (synchronous lock-step mode, `dt = 0.1 s`) + DreamerV3 (JAX 0.12, CUDA 13) on GPU 6.

![Zero-shot Town10HD with live AI traffic](figures/demo_zeroshot.gif)

*Zero-shot evaluation in unseen downtown `Town10HD` with 30 live AI vehicles (first 10 s of a 37 s / 189 m drive, `0.0` steering reversals/s). Top: pilot camera with the exact `128×128` agent input inset, and chase camera. Bottom: overhead hawkeye camera, live GPS route map, and telemetry.*

![Town04 highway with live AI traffic](figures/demo_highway.gif)

*Seen `Town04` highway with 35 live AI vehicles (`0.0` steering reversals/s).*

![World-model open-loop dreams](figures/dream_s2.gif)

*128×128 world-model predictions across towns, weather, and traffic. Each column is a 3.2 s stretch (32 steps at 10 Hz): real frames (top), model output (middle), and per-pixel error (bottom; flat grey = exact match). Green border = rebuilding from real frames; red border = pure 1.6-second imagination from actions alone.*

---

## Results

### Stage 2 — Multi-town + live traffic + weather (`carla_s2`, 353k steps, ~110 min wall time)

Trained simultaneously on `Town01, Town02, Town03, Town04, Town05, Town03` (35 live AI vehicles per town, 8 randomized weather/lighting presets on reset). **`Town10HD` was held out strictly unseen.**

Deterministic evaluation (`pred()` mean action, 57 episodes total across 4 environments):

| Evaluation setting | Episodes | Collisions | Best continuous drive | Avg wheel move / step | Reversals / s |
|---|---:|---:|---|---:|---:|
| **Zero-shot unseen `Town10HD` + 30 AI cars (sunset)** | 15 | 2 | **189 m (37.0 s)**, score 130.6 | **0.008–0.015** | **0.0–0.2** |
| **Zero-shot unseen `Town10HD` + 30 AI cars (random weather)** | 20 | **0** | **202 m (47.0 s)**, score 196.9 | — | — |
| **Seen `Town04` highway + 35 AI cars (sunset)** | 8 | **0** | **366 m (36.7 s, 36 km/h)** / **329 m (53.5 s)** | **0.008–0.014** | **0.0–0.5** |
| **Seen `Town03` city + 35 AI cars (random weather)** | 14 | **0** | **238 m (38.8 s)**, score 174.9 | **0.007–0.019** | **0.0–0.3** *(3 short eps up to 1.3)* |

- **96.5% collision-free (55 / 57 episodes)** in live AI traffic, including **0 / 20 collisions** zero-shot in unseen `Town10HD` under random rain/wet/sunset/noon weather.
- **30× smoother steering than Stage 1:** mean wheel movement dropped from `0.280`/step (`6.5–7.5` reversals/s) to `0.008–0.015`/step (`0.0–0.2` reversals/s).

![Stage 2 learning curve](figures/curve_s2.png)

### Stage 1 — Single empty town baseline (`carla_s1`, `Town10HD` sunset, 352k steps)

Empty downtown `Town10HD` with weaker steering filter (`steer_smooth=0.4, steer_rate=0.3, smooth_cost=0.3`) and default unweighted `vector` reconstruction loss (`rec_vec=1.0`):

- **0 collisions across 44 evaluation episodes**; longest continuous drives **483 m (51.4 s)** in `eval0` and **score 551.0 (80.9 s)** in `eval1` at ~30–34 km/h.
- Exposed two clear issues fixed in Stage 2:
  1. **Steering thrashing** (`0.280`/step, `6.5–7.5` reversals/s) — solved by tightening the filter (`steer_smooth=0.25, steer_rate=0.12`), raising `smooth_cost` to `1.5` + quadratic jerk (`4.0 × Δsteer²`), and adding 50% throttle/brake smoothing.
  2. **Missed 90° intersection turns** (6 of 10 recorded episodes) — `128×128×3` image MSE (~201) overwhelmed the 7-element GPS/telemetry vector MSE (~0.044) by ~4,500×. Setting `agent.loss_scales.rec_vec: 50.0` cut vector loss to `0.018`.

---

## Setup & architecture

- **Observations:**
  - `image`: `128×128×3` front RGB windshield camera (`fov=100`, `x=2.0, z=1.45`, `exposure_compensation=-0.3`, `Epic` quality).
  - `vector` (7 floats): `[speed / target_speed, steer, accel, gps_fwd_10m / 15, gps_right_10m / 15, gps_fwd_24m / 30, gps_right_24m / 30]` — coarse forward GPS direction cues (no lane-error or obstacle coordinates).
- **Actions:** `[steer, throttle_or_brake]` in `[-1, 1]²`, with low-pass steering filter + rate limit and deterministic `pred()` action at evaluation.
- **Reward:** continuous forward route projection (`+ds`, ~`+1.0`/step at 10 m/s target speed), minus overspeed (`0.2 × max(0, v - 10)`), lane centering (`0.15 × max(0, lat - 0.3)`), heading error (`0.1 × |Δθ|`), and steering jerk (`1.5|Δs| + 4.0(Δs)²`). Collision = `-20` terminal; off-road / oncoming lane / missed route = `-10` terminal (up to 8 m route margin allowed on same-direction legal lanes in traffic mode for overtaking).
- **Stack:** CARLA `0.9.16` (UE4.26, native Python 3.12 wheel + NumPy 2), `danijar/dreamerv3` (`e01491f`) + `patches/dreamerv3.patch` (JAX 0.12 keyword `jax.jit`, `mode == 'eval'` mean action, `loss_scales.rec_vec`, `carla` / `carla128` configs).

---

## Reproduce

```bash
export LOGIN=a4 JOB=<slurm job> NODE_DIR=/home/AMD/absheikh/carla-worldmodel
bash scripts/sync_node.sh
ssh "$LOGIN" "srun --jobid=$JOB --overlap -n1 --chdir=$NODE_DIR bash scripts/setup_node.sh"

# Launch 6 boot-verified Epic CARLA servers on GPUs 0-5 (isolated local /tmp Vulkan caches)
bash ../fpv-racing/scripts/node_step.sh carla_epic6 128 <<'EOF'
exec bash scripts/carla_servers.sh 2000 10 0,1,2,3,4,5 Epic
EOF

# Train Stage 2 (5 towns + 35 live AI cars each + random weather; GPU 6)
bash ../fpv-racing/scripts/node_step.sh train_s2 128 <<'EOF'
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=6
export JAX_COMPILATION_CACHE_DIR=/tmp/absheikh_carla/cache/jax
mkdir -p "$JAX_COMPILATION_CACHE_DIR" && cd dreamerv3
exec ../.venv/bin/python dreamerv3/main.py \
  --logdir ../runs/carla_s2 --configs carla carla128 size25m \
  --task carla_Town01 --seed 0 \
  --env.carla.towns Town01,Town02,Town03,Town04,Town05,Town03 \
  --env.carla.traffic 35 --env.carla.weather_rand True \
  --env.carla.max_dist 4.5 --env.carla.target_speed 10.0 --env.carla.stall_steps 150 \
  --env.carla.steer_smooth 0.25 --env.carla.steer_rate 0.12 --env.carla.smooth_cost 1.5 \
  --script parallel --run.actor_batch 1 --run.eval_envs 0 --run.steps 360000
EOF
```

Evaluate and record native 4-panel HD video (pilot 640×360 + exact agent 128×128 inset + chase + overhead hawkeye, all ticked in lock-step):

```bash
# On the node: run eval_only with --env.carla.record <dir> and distinct --env.carla.tm_port_base per process
# Locally: compose the 1280x720 HD video
uv run --with pillow python scripts/make_carla_video.py runs/video_s2_zeroshot demo.mp4 --episode -1
```

## Notes & limitations

- **Startup RenderThread stalls:** launching multiple Unreal servers concurrently with shared NFS shader caches occasionally stalls a server's `RenderThread` during boot (`GameThread timed out waiting for RenderThread after 60.00 secs`). `scripts/carla_servers.sh` gives each instance its own local `/tmp` cache and verifies RPC readiness sequentially before starting the next.
- **Off-road endings still dominate over collisions:** most eval episodes end by drifting across a curb or taking a 90° intersection slightly wide (`off`), rather than colliding with traffic (only 2 collisions in 57 episodes). Longer training (>500k steps) or a slightly wider curb margin at tight city junctions would push episode lengths further.
- **No traffic-light penalty yet:** ego learns to brake behind stopped NPCs at red lights, but is not explicitly penalized for running a red light when no car is ahead.
- One seed, no model-free PPO baseline in CARLA.
