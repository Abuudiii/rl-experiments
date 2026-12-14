"""Collect multi-town CARLA expert + recovery driving directly into DreamerV3 replay chunks.

Runs N parallel workers (one per headless CARLA server) using our exact CarlaEnv
so observation space, steering filter dynamics, GPS vector, and rewards match
online DreamerV3 fine-tuning 1-to-1.
"""

import argparse
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'dreamerv3'))


def _wrap(a):
  while a > math.pi:
    a -= 2.0 * math.pi
  while a < -math.pi:
    a += 2.0 * math.pi
  return a


def expert_action(env):
  """Pure-pursuit + traffic-yield controller matching CarlaEnv's action filter."""
  from envs.carla import _ego_vec

  tf = env._ego.get_transform()
  loc = tf.location
  eyaw = math.radians(tf.rotation.yaw)
  ex, ey = math.cos(eyaw), math.sin(eyaw)
  vel = env._ego.get_velocity()
  speed = math.hypot(vel.x, vel.y)

  route = env._route
  idx = env._wp_idx
  n = len(route)

  # Speed-adaptive lookahead along the planned route.
  la_dist = float(np.clip(4.2 + 0.48 * speed, 4.5, 10.5))
  la_idx = idx
  acc = 0.0
  while la_idx < n - 1 and acc < la_dist:
    acc += route[la_idx].transform.location.distance(route[la_idx + 1].transform.location)
    la_idx += 1
  f_la, r_la = _ego_vec(tf, route[la_idx].transform.location)
  alpha = math.atan2(r_la, max(f_la, 0.8))

  # Cross-track damping toward immediate route centerline.
  _, r0 = _ego_vec(tf, route[idx].transform.location)
  s_des = float(np.clip(1.30 * alpha + 0.16 * np.clip(r0, -2.0, 2.0), -0.85, 0.85))

  # Curve & junction speed planning over the next ~24 m.
  max_ang = 0.0
  near_junc = False
  for k in (3, 6, 9, 12):
    j = min(n - 1, idx + k)
    fk, rk = _ego_vec(tf, route[j].transform.location)
    max_ang = max(max_ang, abs(math.atan2(rk, max(fk, 1.0))))
  for k in range(0, 8):
    if route[min(n - 1, idx + k)].is_junction:
      near_junc = True
      break

  v_tgt = float(env._target_speed)
  if max_ang > 0.14:
    v_tgt = min(v_tgt, 9.2)
  if max_ang > 0.28:
    v_tgt = min(v_tgt, 7.0)
  if max_ang > 0.45:
    v_tgt = min(v_tgt, 5.2)
  if near_junc:
    v_tgt = min(v_tgt, 7.8)

  # Traffic collision avoidance: leading vehicles + 2 s crossing-path prediction.
  ego_pred_v = max(speed, 3.5)
  for npc in env._npcs:
    if not npc.is_alive:
      continue
    ntf = npc.get_transform()
    nloc = ntf.location
    f, r = _ego_vec(tf, nloc)
    if f < -1.0 or f > 32.0 or abs(r) > 12.0:
      continue
    nvel = npc.get_velocity()
    nvx, nvy = nvel.x, nvel.y
    # Same-lane leading car.
    if 0.5 < f < 30.0 and abs(r) < 2.2:
      npc_fwd_v = nvx * ex + nvy * ey
      gap = f - 5.5
      if gap <= 2.5:
        v_tgt = 0.0
      else:
        v_safe = max(0.0, 0.55 * (gap - 2.0) + 0.5 * max(0.0, npc_fwd_v))
        v_tgt = min(v_tgt, v_safe)
    # Crossing / merging vehicle prediction over next 2.0 s.
    if f > -0.5 and math.hypot(f, r) < 24.0:
      for t in (0.4, 0.8, 1.2, 1.6, 2.0):
        d = math.hypot(
            (loc.x + ex * ego_pred_v * t) - (nloc.x + nvx * t),
            (loc.y + ey * ego_pred_v * t) - (nloc.y + nvy * t))
        if d < 3.6:
          v_tgt = 0.0
          break
        if d < 4.8:
          v_tgt = min(v_tgt, 2.2)

  err_v = v_tgt - speed
  if v_tgt <= 0.15 or err_v < -1.5:
    tb_des = float(np.clip(0.45 * err_v, -1.0, -0.25))
  else:
    tb_des = float(np.clip(0.45 * err_v + 0.35, -0.5, 0.90))

  # Invert CarlaEnv's smoothing filter so recorded actions match online policy outputs.
  steer_req = float(np.clip(
      env._steer + (s_des - env._steer) / max(env._steer_smooth, 0.05), -1.0, 1.0))
  tb_req = float(np.clip(
      env._accel + (tb_des - env._accel) / 0.5, -1.0, 1.0))
  return np.array([steer_req, tb_req], dtype=np.float32)


def worker_fn(worker_id, args, ret_q):
  import embodied
  from envs.carla import Carla

  towns = [t.strip() for t in args.towns.split(',') if t.strip()]
  town = towns[worker_id % len(towns)]
  env = Carla(
      task=town,
      index=worker_id,
      size=(args.size, args.size),
      length=args.length,
      dt=0.1,
      host=args.host,
      port_base=args.port_base,
      port_stride=args.port_stride,
      tm_port_base=args.tm_port_base,
      towns=args.towns,
      traffic=args.traffic,
      weather='ClearSunset',
      weather_rand=args.weather_rand,
      target_speed=args.target_speed,
      max_dist=3.5,
      stall_steps=args.stall_steps,
      steer_smooth=0.35,
      steer_rate=0.22,
      smooth_cost=0.15,
      seed=args.seed,
      spawn_jitter=args.spawn_jitter,
  )

  replay = embodied.replay.Replay(
      length=65,
      capacity=max(500_000, args.steps_per_worker * 2),
      chunksize=1024,
      directory=args.out_dir,
      save_wait=True,
      name=f'expert_{worker_id}',
      seed=args.seed + worker_id,
  )

  deter_zero = np.zeros((args.deter,), np.float32)
  stoch_zero = np.zeros((args.stoch, args.classes), np.float32)

  saved_steps = 0
  ep_stats = []
  t0 = time.time()

  try:
    while saved_steps < args.steps_per_worker:
      ep_trans = []
      obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
      ep_ret = 0.0
      ep_lats = []
      ep_spds = []
      ep_sol = 0
      ep_col = 0
      ep_off = 0

      while True:
        if obs['is_last']:
          act = np.zeros(2, np.float32)
        else:
          act = expert_action(env)
        tran = {
            'image': obs['image'],
            'vector': obs['vector'],
            'reward': np.float32(obs['reward']),
            'is_first': np.bool_(obs['is_first']),
            'is_last': np.bool_(obs['is_last']),
            'is_terminal': np.bool_(obs['is_terminal']),
            'action': act,
            'dyn/deter': deter_zero,
            'dyn/stoch': stoch_zero,
        }
        ep_trans.append(tran)
        ep_ret += float(obs['reward'])
        if not obs['is_first']:
          ep_lats.append(float(obs['log/lat_err']))
          ep_spds.append(float(obs['log/speed']))
          ep_sol += int(obs['log/solid_line'] > 0.5)
          ep_col += int(obs['log/collision'] > 0.5)
          ep_off += int(obs['log/offroad'] > 0.5)
        if obs['is_last']:
          break
        obs = env.step({'action': act, 'reset': False})

      # Drop broken spawn glitches (<15 steps); keep real episodes + boundary failures.
      if len(ep_trans) < 15:
        continue
      for tr in ep_trans:
        replay.add(tr, worker=worker_id)
      saved_steps += len(ep_trans)
      ep_stats.append({
          'town': town,
          'len': len(ep_trans),
          'ret': round(ep_ret, 2),
          'dist': round(float(obs['log/route_dist']), 1),
          'med_lat': round(float(np.median(ep_lats)) if ep_lats else 0.0, 3),
          'mean_spd': round(float(np.mean(ep_spds)) if ep_spds else 0.0, 2),
          'solid': ep_sol,
          'col': ep_col,
          'off': ep_off,
      })
      if len(ep_stats) % 5 == 0 or saved_steps >= args.steps_per_worker:
        rate = saved_steps / max(1.0, time.time() - t0)
        last = ep_stats[-1]
        print(
            f'[w{worker_id}:{town}] steps={saved_steps}/{args.steps_per_worker} '
            f'({rate:.1f}/s) eps={len(ep_stats)} last: len={last["len"]} '
            f'dist={last["dist"]}m ret={last["ret"]} lat={last["med_lat"]}m '
            f'spd={last["mean_spd"]}m/s col={last["col"]} off={last["off"]}',
            flush=True)

    replay.save()
    ret_q.put((worker_id, saved_steps, ep_stats, None))
  except BaseException:
    import traceback
    ret_q.put((worker_id, saved_steps, ep_stats, traceback.format_exc()))
  finally:
    env.close()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out_dir', required=True)
  ap.add_argument('--envs', type=int, default=6)
  ap.add_argument('--steps_per_worker', type=int, default=20000)
  ap.add_argument('--towns', default='Town01,Town02,Town03,Town04,Town05,Town04')
  ap.add_argument('--traffic', type=int, default=35)
  ap.add_argument('--weather_rand', action='store_true')
  ap.add_argument('--size', type=int, default=128)
  ap.add_argument('--length', type=int, default=1000)
  ap.add_argument('--stall_steps', type=int, default=150)
  ap.add_argument('--target_speed', type=float, default=10.5)
  ap.add_argument('--spawn_jitter', type=float, default=0.55)
  ap.add_argument('--host', default='127.0.0.1')
  ap.add_argument('--port_base', type=int, default=2000)
  ap.add_argument('--port_stride', type=int, default=10)
  ap.add_argument('--tm_port_base', type=int, default=8000)
  ap.add_argument('--seed', type=int, default=42)
  # DreamerV3 size25m RSSM shapes for replay_context=1
  ap.add_argument('--deter', type=int, default=3072)
  ap.add_argument('--stoch', type=int, default=32)
  ap.add_argument('--classes', type=int, default=24)
  args = ap.parse_args()

  out = pathlib.Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  t0 = time.time()

  ctx = mp.get_context('spawn')
  ret_q = ctx.Queue()
  procs = []
  for w in range(args.envs):
    p = ctx.Process(target=worker_fn, args=(w, args, ret_q))
    p.start()
    procs.append(p)

  all_stats = []
  total_steps = 0
  errors = []
  for _ in range(args.envs):
    wid, steps, stats, err = ret_q.get()
    if err:
      errors.append((wid, err))
    total_steps += steps
    all_stats.extend(stats)
  for p in procs:
    p.join()
  if errors:
    for wid, err in errors:
      print(f'=== WORKER {wid} FAILED ===\n{err}', flush=True)
    raise RuntimeError(f'{len(errors)} expert worker(s) failed')
  dur = time.time() - t0
  summary = {
      'total_steps': total_steps,
      'episodes': len(all_stats),
      'wall_sec': round(dur, 1),
      'steps_per_sec': round(total_steps / max(1.0, dur), 1),
      'mean_len': round(float(np.mean([e['len'] for e in all_stats])), 1),
      'mean_dist_m': round(float(np.mean([e['dist'] for e in all_stats])), 1),
      'max_dist_m': round(float(np.max([e['dist'] for e in all_stats])), 1),
      'med_lat_m': round(float(np.median([e['med_lat'] for e in all_stats])), 3),
      'mean_spd_ms': round(float(np.mean([e['mean_spd'] for e in all_stats])), 2),
      'col_rate': round(float(np.mean([e['col'] > 0 for e in all_stats])), 3),
      'off_rate': round(float(np.mean([e['off'] > 0 for e in all_stats])), 3),
      'solid_per_ep': round(float(np.mean([e['solid'] for e in all_stats])), 2),
  }
  (out.parent / 'expert_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  (out.parent / 'expert_episodes.jsonl').write_text(
      '\n'.join(json.dumps(e) for e in all_stats) + '\n')
  print('\n=== EXPERT COLLECTION COMPLETE ===', flush=True)
  print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
  main()
