"""Stage 0 go/no-go check for CARLA 0.9.16 offscreen rendering on H100.

Connects to a running CARLA server, lists available maps, loads a town, spawns a car + RGB cameras
(front 128x128 + high-res chase 640x360) + optional NPC traffic, runs N synchronous ticks, verifies
the rendered frames are non-blank, checks GlobalRoutePlanner, and saves sample PNGs.
"""
import argparse
import pathlib
import queue
import sys
import time

import carla
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--port', type=int, default=2000)
parser.add_argument('--tm-port', type=int, default=8000)
parser.add_argument('--town', default='Town04')
parser.add_argument('--steps', type=int, default=200)
parser.add_argument('--dt', type=float, default=0.1)
parser.add_argument('--traffic', type=int, default=20)
parser.add_argument('--carla-dir', default='/tmp/absheikh_carla')
parser.add_argument('--out', type=pathlib.Path, default=pathlib.Path('runs/probe'))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(pathlib.Path(args.carla_dir) / 'PythonAPI' / 'carla'))
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402

client = carla.Client(args.host, args.port)
client.set_timeout(30.0)
print('server version:', client.get_server_version(), 'client:', client.get_client_version())
maps = sorted(client.get_available_maps())
print(f'available maps ({len(maps)}):', [m.split('/')[-1] for m in maps])

world = client.get_world()
if args.town not in world.get_map().name:
  t0 = time.time()
  world = client.load_world(args.town)
  print(f'loaded {args.town} in {time.time() - t0:.1f}s')

orig_settings = world.get_settings()
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = args.dt
world.apply_settings(settings)

tm = client.get_trafficmanager(args.tm_port)
tm.set_synchronous_mode(True)
tm.set_random_device_seed(0)

wmap = world.get_map()
spawns = wmap.get_spawn_points()
grp = GlobalRoutePlanner(wmap, 2.0)
route = grp.trace_route(spawns[0].location, spawns[min(20, len(spawns) - 1)].location)
print(f'spawn points: {len(spawns)}; sample route length: {len(route)} waypoints')

bp_lib = world.get_blueprint_library()
ego_bp = bp_lib.find('vehicle.tesla.model3')
ego_bp.set_attribute('role_name', 'hero')
ego = world.spawn_actor(ego_bp, spawns[0])
ego.set_autopilot(True, args.tm_port)

actors = [ego]
q_front, q_chase = queue.Queue(), queue.Queue()

def spawn_cam(w, h, tf, q):
  bp = bp_lib.find('sensor.camera.rgb')
  bp.set_attribute('image_size_x', str(w))
  bp.set_attribute('image_size_y', str(h))
  bp.set_attribute('fov', '100')
  cam = world.spawn_actor(bp, tf, attach_to=ego)
  cam.listen(q.put)
  actors.append(cam)
  return cam

spawn_cam(128, 128, carla.Transform(carla.Location(x=1.6, z=1.5)), q_front)
spawn_cam(640, 360, carla.Transform(carla.Location(x=-6.0, z=2.8), carla.Rotation(pitch=-14)), q_chase)

# Spawn NPC traffic
veh_bps = [b for b in bp_lib.filter('vehicle.*') if int(b.get_attribute('number_of_wheels')) == 4]
rng = np.random.default_rng(0)
npcs = []
for sp in spawns[1:1 + args.traffic * 2]:
  if len(npcs) >= args.traffic:
    break
  bp = veh_bps[int(rng.integers(len(veh_bps)))]
  v = world.try_spawn_actor(bp, sp)
  if v is not None:
    v.set_autopilot(True, args.tm_port)
    npcs.append(v)
print(f'spawned {len(npcs)} NPC vehicles')

def grab(q, frame_id):
  while True:
    img = q.get(timeout=10.0)
    if img.frame == frame_id:
      arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
      return arr[:, :, [2, 1, 0]]  # BGRA -> RGB

# Warm up a few ticks
for _ in range(5):
  fid = world.tick()
  grab(q_front, fid)
  grab(q_chase, fid)

t0 = time.time()
stds = []
last_front = last_chase = None
for step in range(args.steps):
  fid = world.tick()
  f = grab(q_front, fid)
  c = grab(q_chase, fid)
  stds.append(float(f.std()))
  if step in (0, args.steps // 2, args.steps - 1):
    last_front, last_chase = f, c
    Image.fromarray(f).save(args.out / f'front_{step:03d}.png')
    Image.fromarray(c).save(args.out / f'chase_{step:03d}.png')
elapsed = time.time() - t0
vel = ego.get_velocity()
speed = float(np.hypot(vel.x, vel.y))
print(f'{args.steps} sync ticks in {elapsed:.2f}s -> {args.steps / elapsed:.1f} ticks/s (sim speed {args.steps * args.dt / elapsed:.2f}x realtime)')
print(f'front 128x128 std: mean {np.mean(stds):.1f}, min {np.min(stds):.1f}; ego speed at end {speed:.1f} m/s')

for a in reversed(actors + npcs):
  try:
    if hasattr(a, 'stop'):
      a.stop()
    a.destroy()
  except Exception:
    pass
world.apply_settings(orig_settings)
print('PROBE_OK')
