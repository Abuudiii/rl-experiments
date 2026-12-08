"""Smoke test envs/carla.py directly: GPS-following drive + random drive + resets + recording."""
import argparse
import math
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'dreamerv3'))
from embodied.envs.carla import Carla  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--town', default='Town10HD')
parser.add_argument('--port', type=int, default=2000)
parser.add_argument('--steps', type=int, default=300)
parser.add_argument('--traffic', type=int, default=0)
parser.add_argument('--record', default='')
args = parser.parse_args()

env = Carla(
    args.town, index=0, size=(128, 128), port_base=args.port,
    traffic=args.traffic, weather='ClearSunset', record=args.record)

obs = env.step({'reset': True, 'action': np.zeros(2, np.float32)})
print('obs keys:', sorted(obs.keys()))
print('image shape/dtype/std:', obs['image'].shape, obs['image'].dtype, round(float(obs['image'].std()), 1))
print('vector:', np.round(obs['vector'], 3))

# Drive using a simple P-controller on the GPS cue so we actually cross intersections and test route/reward.
t0 = time.time()
ep_rets, ep_dists, ep_ends = [], [], []
ret = 0.0
for step in range(args.steps):
  if obs['is_last']:
    ep_rets.append(round(ret, 1))
    ep_dists.append(round(float(obs['log/route_dist']), 1))
    ep_ends.append('col' if obs['log/collision'] > 0 else ('off' if obs['log/offroad'] > 0 else 'time'))
    ret = 0.0
    rt0 = time.time()
    obs = env.step({'reset': True, 'action': np.zeros(2, np.float32)})
    print(f'  reset took {time.time() - rt0:.2f}s')
    continue
  vec = obs['vector']
  # vec[3]=f1/15, vec[4]=r1/15; steer toward 10m waypoint, regulate speed to ~0.8*target.
  ang = math.atan2(float(vec[4]) * 15.0, max(1.0, float(vec[3]) * 15.0))
  steer = float(np.clip(1.2 * ang, -1.0, 1.0))
  accel = float(np.clip(0.8 - float(vec[0]), -0.5, 0.7))
  obs = env.step({'reset': False, 'action': np.array([steer, accel], np.float32)})
  ret += float(obs['reward'])
elapsed = time.time() - t0
print(f'{args.steps} steps in {elapsed:.1f}s ({args.steps/elapsed:.1f} steps/s)')
print(f'current ep: dist={float(obs["log/route_dist"]):.1f}m, ret={ret:.1f}, speed={float(obs["log/speed"]):.1f}m/s, lat={float(obs["log/lat_err"]):.2f}m')
print(f'completed eps: rets={ep_rets}, dists={ep_dists}, ends={ep_ends}')
env.close()
print('ENV_SMOKE_OK', flush=True)
os._exit(0)
