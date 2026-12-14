# DreamerV3 in CARLA 0.9.16 (Multi-Town, Live AI Traffic & Zero-Shot Generalization)

A single DreamerV3 world-model agent (`size25m`, `128×128` front RGB camera + 7-dim speed/control/GPS direction vector) trained across **five CARLA towns** (`Town01`–`Town05`) with **live AI traffic** (35 NPC vehicles per town) and **8 randomized weather/lighting presets**, then evaluated **zero-shot on held-out downtown `Town10HD`** with live traffic.

Trained on an 8× NVIDIA H100 80GB node: 6 headless `Epic`-quality CARLA 0.9.16 servers on GPUs 0–5 (synchronous lock-step mode, `dt = 0.1 s`) + DreamerV3 (JAX 0.12, CUDA 13) on GPU 6.

![Zero-shot Town10HD 90-degree turn and waterfront curve with live AI traffic](figures/demo_zeroshot.gif)

*Stage 3 (offline-to-online) zero-shot evaluation in unseen downtown `Town10HD` (random weather, 30 live AI vehicles): executing a 90° left intersection turn onto the waterfront curve at 25–33 km/h (`16–34 s` of a `57.5 s / 382 m` collision-free city loop). Top: pilot camera with the exact `128×128` agent input inset, and chase camera. Bottom: overhead hawkeye camera, live GPS route map, and telemetry.*

![Town04 mountain highway 644m curve lane-keeping](figures/demo_highway.gif)

*Stage 3 seen `Town04` mountain highway with 35 live AI vehicles: cruising at `30–36 km/h` (`0.43 m` median lane offset, `0.004` avg wheel move/step, `0.1` reversals/s, `0` collisions) across a `77.0 s / 644 m` uninterrupted S-curve loop.*

![World-model open-loop dreams](figures/dream_s3.gif)

*Stage 3 `128×128` world-model predictions at 247k online steps (`image` loss `145`, `vector` loss `0.0074`). Each column is a 3.2 s stretch (32 steps at 10 Hz): real frames (top), model output (middle), and per-pixel error (bottom; flat grey = exact match). Green border = rebuilding from real frames; red border = pure 1.6-second imagination from actions alone (note moving cars ahead in columns 1–2).*

---

## Results

### Stage 3 — Autopilot-seeded offline-to-online DreamerV3 (`carla_s3`, 263k online steps, 2026-12-14)

Instead of spending ~350k online steps crashing randomly from scratch (as in Stage 2b), Stage 3 uses a three-phase offline-to-online pipeline on the same 5 training towns (`Town01`–`Town05`, 210 AI cars, 8 random weathers; **`Town10HD` strictly held out**):

1. **Expert + recovery buffer (`scripts/collect_expert.py`, 14 min on 6 GPUs):** collected **102,626 steps** (162 episodes, `0.0%` collisions, `0.002 m` median lane offset, `426 m` avg / `1,010 m` max drive) using a pure-pursuit + 2-second traffic-yield controller inside `CarlaEnv`, with 35% of episodes spawned slightly off-center/angled (`±0.55 m`, `±9°`) so 100% of recorded recovery actions are clean.
2. **Offline world-model + BC pretraining (`scripts/offline_pretrain.py`, 19 min on 1 H100):** 6,000 gradient updates (`6.14M` replayed steps, `loss_scales.bc = 1.0, policy = 0.0`) on the 102k buffer; `128×128` image loss dropped `1901 → 191`, GPS vector loss `0.906 → 0.011`, action MSE `0.119 → 0.047`.
3. **Online DreamerV3 RL fine-tuning (`runs/carla_s3`, ~80 min for 263k online steps):** loaded the pretrained checkpoint and 102k replay buffer with `bc = 0.0, policy = 1.0` so pure DreamerV3 imagination fixes offline imitation drift and optimizes closed-loop survival.

#### Progression: Offline-Only BC vs. From-Scratch RL (Stage 2b) vs. Offline-to-Online (Stage 3)

| Pipeline | Online RL steps | `Town04` best / med dist | `Town04` speed & med lat | Unseen `Town10HD` best (weather) | Training median return |
|---|---:|---|---|---|---:|
| **Offline-only BC** *(Phase 2 baseline)* | 0 | 196 m / 33 m *(0/25 col)* | 26 km/h, 0.34 m | 92 m *(sunset, 3/26 col)* | — |
| **Stage 2b** *(from-scratch DreamerV3)* | 693k | 202 m *(0/17 col)* | 14–18 km/h, 0.63 m | 171 m *(43.3 s, 2/16 col)* | 20.2 *(max 368.8)* |
| **Stage 3** *(offline-to-online DreamerV3)* | **263k** *(~2.6× fewer)* | **644 m / 130 m** *(0/11 col)* | **30 km/h, 0.43 m** | **382 m** *(57.5 s, 1/11 col)* | **40.7** *(max 644.1)* |

#### Stage 3 deterministic evaluation (`pred()` mean action, 52 episodes across 4 environments)

| Evaluation setting | Episodes | Collisions | Best continuous drive | Median drive | Median lane offset | Median speed | Avg wheel move / step | Reversals / s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Zero-shot unseen `Town10HD` + 30 AI cars (random weather)** | 11 | 1 | **382 m (57.5 s)** *(90° turn, waterfront curve, overpass, traffic braking)* | **61.9 m** | 0.64 m | 12.6 km/h *(best 24.0)* | **0.011–0.022** | **0.9–1.8** |
| **Zero-shot unseen `Town10HD` + 30 AI cars (fixed sunset)** | 14 | 6 | 65 m (8.9 s) / 64 m (28.0 s) | 13.9 m | 0.32 m | 2.1 km/h | 0.011–0.052 | 0.6–3.8 |
| **Seen `Town04` highway + 35 AI cars (sunset)** | 11 | **0** | **644 m (77.0 s, survived cutoff)** *(0 col, 2 tire-off / 770 steps)* | **129.5 m** | **0.43 m** | **22.5 km/h** *(best 30.3, max 36.1)* | **0.004–0.012** | **0.0–0.5** |
| **Seen `Town03` city + 35 AI cars (random weather)** | 16 | 3 | **251 m (39.2 s)** *(surface → dark tunnel curve, 0 solid hits)* | **76.8 m** | **0.51 m** | **22.2 km/h** *(max 43.9)* | **0.008–0.012** | **0.6–1.7** |

- **Fixes both offline BC drift and Stage 2b's slow speed:** offline-only BC drifted off-road at a median of `33 m` on `Town04` despite `0.34 m` centering; 263k steps of online DreamerV3 fine-tuning raised median `Town04` distance **4×** (`33 m → 130 m`), best highway drive to **644 m (77 s, survived to cutoff)** at **30.3 km/h**, and unseen `Town10HD` best drive to **382 m (57.5 s)** with **2× Stage 2b's median training return** in **2.6× fewer online steps**.
- **Honest caveat on fixed-sunset `Town10HD`:** performance was notably weaker on the fixed `ClearSunset` zero-shot seed (`6/14` collisions, median `13.9 m`, slow starts) than on randomized-weather `Town10HD` (`1/11` collisions, `61.9 m` median, `382 m` best), indicating sensitivity to low-angle sun/shadow glare and tight downtown spawn density on an unseen town.

![Stage 3 learning curve](figures/curve_s3.png)

### Earlier stages

- **Stage 2b (`carla_s2b`, 693k steps from scratch):** multiplicative lane centering + no-bloom camera + responsive steering; `51 / 54` (94.4%) collision-free (`0/27` on `Town04`+`Town03`), up to `217 m` on `Town03`, `202 m` on `Town04`, and `171 m` (two 90° turns) zero-shot on `Town10HD`, at cautious speeds (`14–20 km/h`).
- **Stage 2 (`carla_s2`, 353k steps from scratch):** `55 / 57` collision-free, `30–36 km/h` (up to `366 m` on `Town04`), exposed 18 s dashed-line straddling, guardrail drift under sunset bloom, and T-junction understeer.
- **Stage 1 (`carla_s1`, 352k steps, empty `Town10HD`):** `0 / 44` collisions, up to `483 m (51.4 s)`. Exposed steering thrashing (`dsteer=0.280`, `6.5–7.5` reversals/s) and unweighted GPS vector loss (`rec_vec: 1 → 50` cut vector loss `0.044 → 0.0074`).
---

## Setup & architecture

- **Observations:**
  - `image`: `128×128×3` front RGB windshield camera (`fov=100`, `x=2.0, z=1.45`, `exposure_compensation=-0.3`, `Epic` quality).
  - `vector` (7 floats): `[speed / target_speed, steer, accel, gps_fwd_10m / 15, gps_right_10m / 15, gps_fwd_24m / 30, gps_right_24m / 30]` — coarse forward GPS direction cues (no lane-error or obstacle coordinates).
- **Actions:** `[steer, throttle_or_brake]` in `[-1, 1]²`, with low-pass steering filter + rate limit and deterministic `pred()` action at evaluation.
- **Reward (Stage 2b):** multiplicative forward progress (`max(0, ds) × center_mult × heading_mult`, where `center_mult = max(0.05, 1 − (min(lat, 1.5)/1.35)²)`), minus overspeed (`0.15 × max(0, v − 10)`), one-shot solid-line invasion (`-0.5`), and steering smoothness (`0.15|Δs| + 0.6(Δs)² + 0.15·reversal`). Collision = `-20` terminal; off-road / oncoming / route stray (>6.0 m in traffic) = `-10` terminal.
- **Stack:** CARLA `0.9.16` (UE4.26, native Python 3.12 wheel + NumPy 2), `danijar/dreamerv3` (`e01491f`) + `patches/dreamerv3.patch` (JAX 0.12 keyword `jax.jit`, `mode == 'eval'` mean action, `loss_scales.rec_vec`, optional masked `loss_scales.bc` for offline pretraining, `carla` / `carla128` configs).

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

# Stage 3 Phase 1: Collect ~100k expert + off-center recovery steps across 6 Epic servers (~14 min)
.venv/bin/python scripts/collect_expert.py \
  --out runs/carla_s3_expert/replay --envs 6 --steps-per-env 16800 \
  --towns Town01,Town02,Town03,Town04,Town05,Town04 --traffic 35 --spawn-jitter 0.55

# Stage 3 Phase 2: Offline world-model + critic + BC pretraining on 1 H100 (~19 min)
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/offline_pretrain.py \
  --expert-dir runs/carla_s3_expert/replay --offline-dir runs/carla_s3_offline \
  --online-dir runs/carla_s3 --updates 6000

# Stage 3 Phase 3: Online DreamerV3 RL fine-tuning from pretrained checkpoint + seeded replay buffer
CKPT=$(cat runs/carla_s3_offline/ckpt/agent/latest)
CUDA_VISIBLE_DEVICES=6 .venv/bin/python dreamerv3/dreamerv3/main.py \
  --logdir runs/carla_s3 --configs carla carla128 size25m --task carla_Town01 \
  --run.from_checkpoint "runs/carla_s3_offline/ckpt/agent/$CKPT" \
  --env.carla.towns Town01,Town02,Town03,Town04,Town05,Town04 \
  --env.carla.traffic 35 --env.carla.weather_rand True --env.carla.stall_steps 150 \
  --env.carla.steer_smooth 0.35 --env.carla.steer_rate 0.22 --env.carla.smooth_cost 0.15 \
  --agent.loss_scales.bc 0.0 --agent.loss_scales.policy 1.0 \
  --script parallel --run.envs 6 --run.eval_envs 0 --run.train_ratio 64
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
