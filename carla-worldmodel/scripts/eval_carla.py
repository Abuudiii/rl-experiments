"""Standalone deterministic DreamerV3 evaluation & HD multi-camera recorder for CARLA."""

import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'dreamerv3'))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--ckpt', required=True, help='Path to ckpt/agent/<timestamp> directory')
  ap.add_argument('--out_dir', required=True, help='Output dir for rec/ frames and steps.jsonl')
  ap.add_argument('--town', required=True)
  ap.add_argument('--port', type=int, default=2000)
  ap.add_argument('--tm_port', type=int, default=8100)
  ap.add_argument('--traffic', type=int, default=35)
  ap.add_argument('--weather', default='ClearSunset')
  ap.add_argument('--weather_rand', action='store_true')
  ap.add_argument('--steps', type=int, default=2500)
  ap.add_argument('--length', type=int, default=1000)
  ap.add_argument('--stall_steps', type=int, default=150)
  ap.add_argument('--target_speed', type=float, default=10.0)
  ap.add_argument('--max_dist', type=float, default=3.2)
  ap.add_argument('--steer_smooth', type=float, default=0.65)
  ap.add_argument('--steer_rate', type=float, default=0.16)
  ap.add_argument('--smooth_cost', type=float, default=0.10)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--no_record', action='store_true')
  args = ap.parse_args()

  import elements
  import ruamel.yaml as yaml
  from dreamerv3.agent import Agent
  from envs.carla import Carla

  out = pathlib.Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  rec_dir = '' if args.no_record else str(out / 'rec')

  cfg_text = (ROOT / 'dreamerv3' / 'dreamerv3' / 'configs.yaml').read_text()
  cfgs = yaml.YAML(typ='safe').load(cfg_text)
  config = elements.Config(cfgs['defaults'])
  for name in ('size25m', 'carla', 'carla128'):
    config = config.update(cfgs[name])
  config = config.update({'logdir': str(out), 'seed': args.seed})

  env = Carla(
      task=args.town,
      index=0,
      size=(128, 128),
      length=args.length,
      dt=0.1,
      host='127.0.0.1',
      port_base=args.port,
      port_stride=10,
      tm_port_base=args.tm_port,
      towns=args.town,
      traffic=args.traffic,
      weather=args.weather,
      weather_rand=args.weather_rand,
      target_speed=args.target_speed,
      max_dist=args.max_dist,
      stall_steps=args.stall_steps,
      steer_smooth=args.steer_smooth,
      steer_rate=args.steer_rate,
      smooth_cost=args.smooth_cost,
      record=rec_dir,
      seed=args.seed,
  )

  obs_space = {k: v for k, v in env.obs_space.items() if not k.startswith('log/')}
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}

  agent = Agent(obs_space, act_space, elements.Config(
      **config.agent,
      logdir=str(out),
      seed=config.seed,
      jax=config.jax,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      replay_context=config.replay_context,
      report_length=config.report_length,
      replica=0,
      replicas=1,
  ))

  cp = elements.Checkpoint()
  cp.agent = agent
  cp.load(elements.Path(args.ckpt), keys=['agent'])
  print(f'Loaded checkpoint {args.ckpt} for {args.town} (steps={args.steps})', flush=True)

  carry = agent.init_policy(1)
  t0 = time.time()
  eps = []
  cur = None

  def _batch(obs):
    return {k: np.asarray(obs[k])[None] for k in obs_space}

  try:
    obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
    cur = {'len': 0, 'ret': 0.0, 'lats': [], 'spds': [], 'sol': 0, 'dsh': 0, 'tir': 0, 'dist': 0.0}
    for s in range(args.steps):
      carry, act, _ = agent.policy(carry, _batch(obs), mode='eval')
      a = np.asarray(act['action'][0], np.float32)
      obs = env.step({'action': a, 'reset': False})
      cur['len'] += 1
      cur['ret'] += float(obs['reward'])
      cur['lats'].append(float(obs['log/lat_err']))
      cur['spds'].append(float(obs['log/speed']))
      cur['sol'] += int(obs['log/solid_line'] > 0.5)
      cur['dsh'] += int(obs['log/dashed_line'] > 0.5)
      cur['tir'] += int(obs['log/tire_off'] > 0.5)
      cur['dist'] = float(obs['log/route_dist'])
      if obs['is_last']:
        end = 'COL' if obs['log/collision'] > 0.5 else ('OFF' if obs['log/offroad'] > 0.5 else 'TIME')
        cur['end'] = end
        eps.append(cur)
        print(
            f'[{args.town} ep{len(eps)-1:02d} step={s+1}/{args.steps}] '
            f'len={cur["len"]:4d} dist={cur["dist"]:5.1f}m '
            f'spd={statistics.mean(cur["spds"])*3.6:4.1f}km/h '
            f'lat={statistics.median(cur["lats"]):.2f}/{max(cur["lats"]):.2f}m '
            f'sol={cur["sol"]} dsh={cur["dsh"]} end={end}',
            flush=True)
        if s + 1 < args.steps:
          obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
          cur = {'len': 0, 'ret': 0.0, 'lats': [], 'spds': [], 'sol': 0, 'dsh': 0, 'tir': 0, 'dist': 0.0}
        else:
          cur = None
    if cur is not None and cur['len'] >= 10:
      cur['end'] = 'CUT'
      eps.append(cur)
  finally:
    env.close()

  summary = {
      'town': args.town,
      'weather': 'random' if args.weather_rand else args.weather,
      'steps': args.steps,
      'wall_sec': round(time.time() - t0, 1),
      'episodes': len(eps),
      'cols': sum(1 for e in eps if e['end'] == 'COL'),
      'max_dist_m': round(max((e['dist'] for e in eps), default=0.0), 1),
      'med_dist_m': round(statistics.median([e['dist'] for e in eps]) if eps else 0.0, 1),
      'med_lat_m': round(statistics.median([x for e in eps for x in e['lats']]) if eps else 0.0, 3),
      'frac_lat_gt_06': round(
          sum(x > 0.6 for e in eps for x in e['lats']) / max(1, sum(len(e['lats']) for e in eps)) * 100.0, 1),
  }
  (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  print(f'EVAL_DONE {args.town}: {json.dumps(summary)}', flush=True)
  sys.stdout.flush()
  sys.stderr.flush()
  import os
  os._exit(0)
if __name__ == '__main__':
  main()
