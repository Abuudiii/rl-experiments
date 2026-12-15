# DreamerV3 in CARLA 0.9.16 (Multi-Town, Live AI Traffic & Zero-Shot Generalization)

A single DreamerV3 world-model agent (`size25m`, `128×128` pitched-down front RGB camera + 9-dim speed/control/interpolated GPS direction vector) trained across **five CARLA towns** (`Town01`–`Town05`) with **live AI traffic** (35 NPC vehicles per town) and **8 randomized weather/lighting presets**, then evaluated **zero-shot on held-out downtown `Town10HD`** with live traffic.

Trained on an 8× NVIDIA H100 80GB node: 6 headless `Epic`-quality CARLA 0.9.16 servers on GPUs 0–5 (synchronous lock-step mode, `dt = 0.1 s`) + DreamerV3 (JAX 0.12, CUDA 13) on GPU 6.

![Zero-shot Town10HD full city loop with live AI traffic](figures/demo_zeroshot.gif)

*Stage 3b (lane-locked offline-to-online) zero-shot evaluation in unseen downtown `Town10HD` (random weather, 30 live AI vehicles): 90° left turn at the museum intersection onto the waterfront curve (`14–28 s` of a `92.4 s / 585 m` full city loop, 0 collisions, `0.43 m` median lane offset). Top: pilot camera with the exact `128×128` agent input inset, and chase camera. Bottom: overhead hawkeye camera, live GPS route map, and telemetry.*

![Town04 mountain highway 100s single-lane loop](figures/demo_highway.gif)

*Stage 3b seen `Town04` mountain highway with 35 live AI vehicles: holds the exact same right-most lane for the entire `100.1 s / 433 m` 180° curved highway loop (`0.35 m` median lane offset, `22%` of steps `>0.6 m`, `1.8` weave swings/min, `0` collisions, zero lane skips).*

![World-model open-loop dreams](figures/dream_s3b.gif)

*Stage 3b `128×128` world-model predictions at 205k online steps (`image` loss `150`, `vector` loss `0.010`). Each column is a 3.2 s stretch (32 steps at 10 Hz): real frames (top), model output (middle), and per-pixel error (bottom; flat grey = exact match). Green border = rebuilding from real frames; red border = pure 1.6-second imagination from actions alone.*

---

## Results

### Stage 3b — Lane-locked offline-to-online DreamerV3 (`carla_s3b`, 205k online steps, 2026-12-14)

Auditing Stage 3's footage frame by frame exposed why the car skipped across 3 highway lanes on curves and wove left-right inside its lane: CARLA's `GlobalRoutePlanner` injected sudden 10–12 m diagonal multi-lane cuts, `lane_err` reset to `0.0 m` whenever the car crossed a dashed line into an adjacent lane, and the wide quadratic centering curve (`1 − (lat/1.35)²`) still paid 80% reward at `0.6 m` off center.

Stage 3b fixes all four causes before running the same 3-phase offline-to-online pipeline on `Town01`–`Town05` (210 AI cars, 8 random weathers; **`Town10HD` strictly held out**):

- **Lane-locked route walker:** walks `wp.next(2.0)` staying strictly in the same lane outside junctions (`0` non-junction lane changes; max step-to-step route jump dropped from `12.5 m` → `2.0–2.5 m`).
- **Route-locked steep centering reward:** measures `lat_err` perpendicular to the planned route polyline (tightened to `3.2 m` max corridor), penalizes dashed (`−0.6`) and solid (`−1.0`) lane invasions, and uses `exp(−2.8 · lat_err) × cos(head)³` so `0.5 m` off center drops reward by 75%.
- **Sharper road view + lag reduction:** pitched-down `fov=85°, pitch=−8°` `128×128` camera (removes unused sky), continuous interpolated GPS lookahead at `4 m / 10 m / 24 m` (9-dim vector, zero 2 m snaps), and faster steering response (`steer_smooth=0.65, steer_rate=0.16`).

1. **Expert + recovery buffer (`scripts/collect_expert.py`, 15 min on 6 GPUs):** **107,305 steps** (`136` episodes, `0.001 m` median lane offset, `521 m` avg / `1,006 m` max drive, `0.0%` off-road, `0.7%` collisions, 40% off-center recovery spawns up to `±0.75 m`).
2. **Offline world-model + BC pretraining (`scripts/offline_pretrain.py`, 19 min on 1 H100):** 6,000 updates (`6.14M` replayed steps, `loss_scales.bc = 1.0, policy = 0.0`); `128×128` image loss `→ 205`, 9-dim vector loss `→ 0.0081`, action MSE `→ 0.0447`.
3. **Online DreamerV3 RL fine-tuning (`runs/carla_s3b`, 205k online steps):** pure DreamerV3 RL (`bc = 0.0, policy = 1.0`) from the offline checkpoint and pre-filled 107k replay buffer.

#### Progression across pipelines

| Pipeline | Online RL steps | `Town04` best / med dist | Unseen `Town10HD` (weather) best / med | Unseen `Town10HD` (sunset) best / med | `Town03` best / med |
|---|---:|---|---|---|---|
| **Stage 3b offline-only BC** | 0 | 269 m / 53 m *(0/13 col)* | 42 m / 23 m *(1/25 col, 0.27 m lat)* | — | — |
| **Stage 2b** *(from scratch)* | 693k | 202 m *(0/17 col)* | 171 m *(2/16 col)* | — | 217 m *(0/10 col)* |
| **Stage 3** *(offline-to-online)* | 263k | 644 m / 130 m *(0/11 col)* | 382 m / 62 m *(1/11 col)* | 65 m / 14 m *(6/14 col)* | 251 m / 77 m *(3/16 col)* |
| **Stage 3b** *(lane-locked)* | **205k** | **433 m (100 s cap) / 128 m** *(0/7 col)* | **585 m (92 s loop) / 178 m** *(1/7 col)* | **337 m / 70 m** *(3/9 col)* | **437 m / 153 m** *(0/8 col)* |

#### Stage 3b deterministic evaluation (`pred()` mean action, 31 episodes across 4 environments)

| Evaluation setting | Episodes | Collisions | Best continuous drive | Median drive | Median lat | Steps `>0.6 m` | Avg wheel move / step | Reversals / s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Zero-shot unseen `Town10HD` + 30 AI cars (random weather)** | 7 | 1 | **585 m (92.4 s)** *(full city loop, 4 turns, live traffic)* | **178.0 m** | **0.46 m** *(best 0.32)* | **39.4%** *(vs 53%)* | 0.014–0.031 | 0.7–1.6 |
| **Zero-shot unseen `Town10HD` + 30 AI cars (fixed sunset)** | 9 | 3 | **337 m (72.5 s)**; `ep08`: **123 m** (`0.25 m` lat, `9% >0.6 m`, yields to Cybertruck) | **70.2 m** | **0.50 m** *(ep08: 0.25)* | **41.8%** *(ep08: 9%)* | 0.011–0.029 | 0.7–1.4 |
| **Seen `Town04` highway + 35 AI cars (sunset)** | 7 | **0** | **433 m (100.1 s cap, 0 lane skips)** *(0.35 m lat, 22% >0.6 m, 1.8 swings/min)* | **128.3 m** | **0.49 m** *(best 0.29)* | **37.1%** *(ep01: 22%)* | **0.010–0.018** | **1.0–1.8** |
| **Seen `Town03` city + 35 AI cars (random weather)** | 8 | **0** | **437 m (67.8 s)**; `ep00`: **216 m** (`0.33 m` lat, brakes for Jeep, tunnel) | **152.9 m** | 0.58 m *(ep00: 0.33)* | **48.2%** *(vs 67%)* | **0.010–0.017** | **0.8–1.3** |

- **Eliminated the 3-lane highway skips:** `Town04 ep01` held the exact same right-most lane for all **100.1 seconds / 433 m** around the full 180° curved mountain highway loop (`0.00–0.77 m` across the curve, `1.8` weave swings/min, `0/7` collisions).
- **Large generalization gains on unseen `Town10HD`:** median drive jumped **2.9×** (`62 m → 178 m`) on random weather (completing a full **585 m / 92.4 s** closed city loop) and **5.0×** (`14 m → 70 m`, best `337 m`) on fixed sunset; `Town03` hit **0/8 collisions** and **2×** median distance (`77 m → 153 m`).
- **Tradeoff & honest limit:** `Town04` highway speed is more cautious (`15.6–21.5 km/h` vs. Stage 3's `30 km/h`) with occasional throttle/brake pulsing, and `Town03` / `Town10HD` still drift briefly near lane lines (`0.6–1.2 m`) right after tight intersection turns before re-centering.

![Stage 3b learning curve](figures/curve_s3b.png)

### Earlier stages

- **Stage 3 (`carla_s3`, 263k online steps):** first offline-to-online run (`644 m` highway at `30 km/h`, `382 m` zero-shot `Town10HD`), exposed `GlobalRoutePlanner` multi-lane highway skips and flat-parabola lane weaving.
- **Stage 2b (`carla_s2b`, 693k steps from scratch):** multiplicative lane centering + no-bloom camera; `51 / 54` collision-free, up to `217 m` (`Town03`), `202 m` (`Town04`), `171 m` zero-shot `Town10HD` at `14–20 km/h`.
- **Stage 2 (`carla_s2`, 353k steps from scratch):** `55 / 57` collision-free, exposed dashed-line straddling, sunset bloom, and T-junction understeer.
- **Stage 1 (`carla_s1`, 352k steps, empty `Town10HD`):** `0 / 44` collisions, up to `483 m`; exposed steering thrashing and unweighted GPS vector loss (`rec_vec: 1 → 50`).
---

## Setup & architecture

- **Observations:**
  - `image`: `128×128×3` front RGB windshield camera (`fov=85°, pitch=−8°`, `x=2.0, z=1.45`, `bloom=0`, `lens_flare=0`, `exposure_compensation=-0.3`, `Epic` quality).
  - `vector` (9 floats): `[speed / target_speed, steer, accel, f_4m / 6, r_4m / 6, f_10m / 15, r_10m / 15, f_24m / 30, r_24m / 30]` — continuous linearly-interpolated forward GPS cues along the lane-locked route (no obstacle coordinates).
- **Actions:** `[steer, throttle_or_brake]` in `[-1, 1]²`, with low-pass steering filter (`steer_smooth=0.65`, `steer_rate=0.16`) and deterministic `pred()` action at evaluation.
- **Reward (Stage 3b):** multiplicative forward progress (`max(0, ds) × exp(−2.8 · lat_err) × max(0, cos_head)³`), minus overspeed (`0.15 × max(0, v − 10.5)`), one-shot lane invasions (`−1.0` solid, `−0.6` dashed), and steering smoothness (`0.10|Δs| + 0.8(Δs)² + 0.20·reversal`). Collision = `−20` terminal; off-road / oncoming / route stray (`>3.2 m`) = `−10` terminal.
- **Stack:** CARLA `0.9.16` (UE4.26, native Python 3.12 wheel + NumPy 2), `danijar/dreamerv3` (`e01491f`) + `patches/dreamerv3.patch` (JAX 0.12 keyword `jax.jit`, `mode == 'eval'` mean action, `loss_scales.rec_vec`, optional masked `loss_scales.bc` for offline pretraining, `carla` / `carla128` configs).

---

## Reproduce

```bash
export LOGIN=a4 JOB=<slurm job> NODE_DIR=/home/AMD/absheikh/carla-worldmodel
bash scripts/sync_node.sh
ssh "$LOGIN" "srun --jobid=$JOB --overlap -n1 --chdir=$NODE_DIR bash scripts/setup_node.sh"

# Run the full Stage 3b pipeline (6 Epic CARLA servers -> 105k lane-locked expert buffer ->
# 6k offline pretraining updates -> online DreamerV3 RL -> 4-way 2,500-step deterministic HD eval):
bash scripts/run_s3b_pipeline.sh
```

Evaluate and record native 4-panel HD video (pilot 640×360 + exact agent 128×128 inset + chase + overhead hawkeye, all ticked in lock-step):

```bash
# On the node: run eval_only with --env.carla.record <dir> and distinct --env.carla.tm_port_base per process
# Locally: compose the 1280x720 HD video
uv run --with pillow python scripts/make_carla_video.py runs/video_s2_zeroshot demo.mp4 --episode -1
```

## Notes & limitations

- **Startup RenderThread stalls:** launching multiple Unreal servers concurrently with shared NFS shader caches occasionally stalls a server's `RenderThread` during boot (`GameThread timed out waiting for RenderThread after 60.00 secs`). `scripts/carla_servers.sh` gives each instance its own local `/tmp` cache and verifies RPC readiness sequentially before starting the next.
- **Replay checkpointing over NFS:** once replay exceeds ~250k `128×128` RGB frames (~15 GB), saving the replay buffer over NFS every 300 s throttles learner throughput ~10×; increase `--run.save_every` (e.g. `1800–3600`) or place `ckpt/replay` on node-local `/tmp` for longer runs.
- **DreamerV3 `parallel` step cap:** `--script parallel` does not auto-exit at `--run.steps`; `scripts/run_s3b_pipeline.sh` wraps it with a background step-watcher that sends `SIGTERM` once `metrics.jsonl` reaches `TARGET_STEPS`.
- One seed, no model-free PPO baseline in CARLA.
