# DreamerV3 in CARLA 0.9.16 (Multi-Town, Live AI Traffic & Zero-Shot Generalization)

A single DreamerV3 world-model agent (`size25m`, `128×128` front RGB camera + 7-dim speed/control/GPS direction vector) trained across **five CARLA towns** (`Town01`–`Town05`) with **live AI traffic** (35 NPC vehicles per town) and **8 randomized weather/lighting presets**, then evaluated **zero-shot on held-out downtown `Town10HD`** with live traffic.

Trained on an 8× NVIDIA H100 80GB node: 6 headless `Epic`-quality CARLA 0.9.16 servers on GPUs 0–5 (synchronous lock-step mode, `dt = 0.1 s`) + DreamerV3 (JAX 0.12, CUDA 13) on GPU 6.

![Zero-shot Town10HD 90-degree turn with live AI traffic](figures/demo_zeroshot.gif)

*Stage 2b zero-shot evaluation in unseen downtown `Town10HD` (wet sunset, 30 live AI vehicles): slowing smoothly and executing a 90° left turn through a yellow-box intersection (first 15 s of a 43.3 s / 171 m two-turn drive). Top: pilot camera with the exact `128×128` agent input inset, and chase camera. Bottom: overhead hawkeye camera, live GPS route map, and telemetry.*

![Town04 highway sweeping curve lane-keeping](figures/demo_highway.gif)

*Stage 2b seen `Town04` highway with 35 live AI vehicles: holding lane center (`0.05–0.34 m` offset, `0` solid-line hits, `0` front-tire off-road, `0.0` reversals/s) through a sweeping left mountain curve with sunset camera bloom removed.*

![World-model open-loop dreams](figures/dream_s2b.gif)

*Stage 2b `128×128` world-model predictions at 693k steps (`image` loss `127–148`, `vector` loss `0.007`). Each column is a 3.2 s stretch (32 steps at 10 Hz): real frames (top), model output (middle), and per-pixel error (bottom; flat grey = exact match). Green border = rebuilding from real frames; red border = pure 1.6-second imagination from actions alone.*

---

## Results

### Stage 2b — Multiplicative lane-centering + responsive steering + no-bloom camera (`carla_s2b`, 693k steps, 2026-12-13/14)

Trained simultaneously on `Town01, Town02, Town03, Town04, Town05, Town04` (2× highway weight, 35 live AI vehicles per town = 210 AI cars, 8 randomized weather/lighting presets). **`Town10HD` remained strictly unseen.**

Changes over Stage 2 after frame-by-frame video audit of Stage 2 (which revealed dashed-line straddling on `Town04`, guardrail drift under sunset bloom, and T-junction understeer in `Town10HD`):

- **Multiplicative lane-centering & heading reward** (`progress × center_mult × heading_mult`, where `center_mult` drops from `1.0` at center to `0.05` past `1.32 m`), plus a one-shot `-0.5` solid-line penalty via CARLA's `sensor.other.lane_invasion`. *(An initial additive penalty stack `-2.0 tire_off - 1.5 solid - 0.55·lat²` caused an early-exit local minimum at ~26 steps; multiplicative shaping avoids negative on-road survival rewards.)*
- **More responsive steering without sawing:** `steer_smooth=0.35`, `steer_rate=0.22`, `smooth_cost=0.15`, `-0.6·Δsteer²`, and `-0.15` specifically on sign reversals.
- **Agent camera bloom & lens flare disabled** (`bloom_intensity=0.0`, `lens_flare_intensity=0.0`).

Deterministic evaluation (`pred()` mean action, 54 episodes total across 4 environments):

| Evaluation setting | Episodes | Collisions | Best continuous drive | Median lane offset | Avg wheel move / step | Reversals / s |
|---|---:|---:|---|---:|---:|---:|
| **Zero-shot unseen `Town10HD` + 30 AI cars (sunset)** | 11 | 1 | **123 m (63.4 s)** / `93.5 m` at `0.18 m` med lat | **0.36 m** | **0.006–0.016** | **0.0–0.4** |
| **Zero-shot unseen `Town10HD` + 30 AI cars (random weather)** | 16 | 2 | **171 m (43.3 s)** *(two 90° left turns)* | 0.59 m | **0.007–0.035** | **0.0–0.7** |
| **Seen `Town04` highway + 35 AI cars (sunset)** | 17 | **0** | **202 m (40.9 s)** / `154 m` at **`0.34 m` med lat** (`0` solid/tire) | **0.63 m** *(down from 1.0 m)* | **0.007–0.034** | **0.0–0.6** |
| **Seen `Town03` city + 35 AI cars (random weather)** | 10 | **0** | **217 m (43.3 s, survived to cutoff)**, `0` solid/tire | **0.50 m** | **0.010–0.040** | **0.0–0.9** |

- **94.4% collision-free (51 / 54 episodes)** in live traffic, including **0 / 27 collisions** on `Town04` + `Town03`.
- **Directly fixed the Stage 2 audit failures:** tracks sweeping `Town04` highway curves centered in-lane with zero glare, executes full 90° downtown intersection turns zero-shot in `Town10HD` (including the museum T-junction Stage 2 overshot), and yields smoothly (`19.7 → 11.9 km/h`) for crossing traffic in wet `Town03`.
- **Tradeoff:** cautious cruising speed (`14–20 km/h` vs. Stage 2's `30–36 km/h`) because multiplicative centering makes slower cornering much safer.

![Stage 2b learning curve](figures/curve_s2b.png)

### Earlier stages

- **Stage 2 (`carla_s2`, 353k steps):** `55 / 57` collision-free, faster cruising (`30–36 km/h`, up to `366 m` on `Town04` and `202 m` zero-shot on `Town10HD`), `0.008–0.019` `dsteer`. Video audit showed 18 s white-line straddling + guardrail drift under sunset bloom on `Town04` and understeer across a 90° T-junction in `Town10HD`.
- **Stage 1 (`carla_s1`, 352k steps, empty `Town10HD`):** `0 / 44` collisions, up to `483 m (51.4 s)` and score `551 (80.9 s)`. Exposed steering thrashing (`dsteer=0.280`, `6.5–7.5` reversals/s) and missed 90° turns from unweighted vector loss (`rec_vec: 1 → 50` cut vector loss from `0.044` to `0.018`, then `0.007` in Stage 2b).
---

## Setup & architecture

- **Observations:**
  - `image`: `128×128×3` front RGB windshield camera (`fov=100`, `x=2.0, z=1.45`, `exposure_compensation=-0.3`, `Epic` quality).
  - `vector` (7 floats): `[speed / target_speed, steer, accel, gps_fwd_10m / 15, gps_right_10m / 15, gps_fwd_24m / 30, gps_right_24m / 30]` — coarse forward GPS direction cues (no lane-error or obstacle coordinates).
- **Actions:** `[steer, throttle_or_brake]` in `[-1, 1]²`, with low-pass steering filter + rate limit and deterministic `pred()` action at evaluation.
- **Reward (Stage 2b):** multiplicative forward progress (`max(0, ds) × center_mult × heading_mult`, where `center_mult = max(0.05, 1 − (min(lat, 1.5)/1.35)²)`), minus overspeed (`0.15 × max(0, v − 10)`), one-shot solid-line invasion (`-0.5`), and steering smoothness (`0.15|Δs| + 0.6(Δs)² + 0.15·reversal`). Collision = `-20` terminal; off-road / oncoming / route stray (>6.0 m in traffic) = `-10` terminal.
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
- **Off-road endings & exit-ramp forks:** most eval episodes still end on `offroad` rather than collisions (`3 / 54` collisions). On `Town04`, several episodes ended while centered in a main highway lane (`lat = 0.10–0.48 m`) because `GlobalRoutePlanner` routed onto an off-ramp fork (`route_err > 6.0 m`), and a few city episodes clip the outer curb exiting tight turns (`lat = 1.73–1.78 m`).
- **DreamerV3 `parallel` step cap:** `--script parallel` does not auto-exit at `--run.steps`; `carla_s2b` ran until the 12-hour Slurm wall-clock (693k steps) and was evaluated from the latest checkpoint afterward.
- **No traffic-light penalty yet:** ego learns to brake behind stopped NPCs at red lights, but is not explicitly penalized for running a red light when no car is ahead.
- One seed, no model-free PPO baseline in CARLA.
