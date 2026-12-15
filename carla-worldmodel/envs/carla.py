"""CARLA 0.9.16 environment for DreamerV3 (synchronous lock-step mode).

One CARLA server per worker (port_base + index * port_stride), optionally pinned to different towns via
`towns='Town01,Town02,Town03,Town05'`. Routes stay strictly lane-locked along straights/highways and
branch only at junctions. Observations are the pitched-down front RGB camera plus a smooth 9-element
vector (speed, previous controls, interpolated route offsets at 4 m, 10 m, and 24 m ahead).
"""
import json
import math
import pathlib
import queue
import sys
import time

import elements
import embodied
import numpy as np
from PIL import Image

WEATHERS = [
    'ClearNoon', 'CloudyNoon', 'WetNoon', 'WetCloudyNoon',
    'SoftRainNoon', 'ClearSunset', 'CloudySunset', 'WetSunset',
]


def _ego_vec(ego_tf, target_loc):
  """(forward, right) offset in metres from ego_tf to target_loc in CARLA's left-handed frame."""
  dx = target_loc.x - ego_tf.location.x
  dy = target_loc.y - ego_tf.location.y
  yaw = math.radians(ego_tf.rotation.yaw)
  cy, sy = math.cos(yaw), math.sin(yaw)
  fwd = dx * cy + dy * sy
  right = -dx * sy + dy * cy
  return fwd, right


def _seg_dist(px, py, ax, ay, bx, by):
  """2D distance from point (px, py) to segment (ax, ay)-(bx, by)."""
  vx, vy = bx - ax, by - ay
  denom = vx * vx + vy * vy
  if denom < 1e-6:
    return math.hypot(px - ax, py - ay)
  t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
  return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _grab(q, frame_id, timeout=15.0):
  """Pop BGRA camera frame matching frame_id from queue and return RGB uint8 HxWx3."""
  deadline = time.time() + timeout
  while True:
    rem = deadline - time.time()
    if rem <= 0:
      raise TimeoutError(f'Timed out waiting for CARLA sensor frame {frame_id}')
    img = q.get(timeout=rem)
    if img.frame == frame_id:
      arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
      return arr[:, :, [2, 1, 0]].copy()


class Carla(embodied.Env):

  def __init__(
      self, task, index=0, size=(64, 64), length=1000, dt=0.1,
      host='127.0.0.1', port_base=2000, port_stride=10, tm_port_base=8000,
      towns='', traffic=0, weather='ClearSunset', weather_rand=False, target_speed=10.0,
      max_dist=3.2, stall_steps=120, steer_smooth=0.65, steer_rate=0.16,
      smooth_cost=0.10, record='', record_size=(640, 360), seed=0,
      carla_dir='/tmp/absheikh_carla', spawn_jitter=0.0):
    town_list = [t.strip() for t in str(towns).split(',') if t.strip()]
    self._town = town_list[int(index) % len(town_list)] if town_list else str(task)
    self._size = tuple(int(x) for x in size)
    self._length = int(length)
    self._dt = float(dt)
    self._host = str(host)
    self._port = int(port_base) + int(index) * int(port_stride)
    self._tm_port = int(tm_port_base) + int(index)
    self._traffic = int(traffic)
    self._weather = str(weather)
    self._weather_rand = bool(weather_rand)
    self._target_speed = float(target_speed)
    self._max_dist = float(max_dist)
    self._stall_steps = int(stall_steps)
    self._steer_smooth = float(steer_smooth)
    self._steer_rate = float(steer_rate)
    self._smooth_cost = float(smooth_cost)
    self._record = str(record)
    self._record_size = tuple(int(x) for x in record_size)
    self._carla_dir = str(carla_dir)
    self._spawn_jitter = float(spawn_jitter)
    self._rng = np.random.default_rng(int(seed) + 1009 * int(index))

    self._client = None
    self._world = None
    self._map = None
    self._tm = None
    self._grp = None
    self._spawns = []
    self._ego = None
    self._npcs = []
    self._sensors = []
    self._q_agent = queue.Queue()
    self._q_pilot = queue.Queue()
    self._q_chase = queue.Queue()
    self._q_over = queue.Queue()
    self._collision_impulse = 0.0
    self._solid_line_hit = False
    self._dashed_line_hit = False
    self._proj_seg = (0, 0.0)
    self._done = True
    self._rec_log = None
    self._rec_count = 0
  @property
  def obs_space(self):
    return {
        'image': elements.Space(np.uint8, self._size + (3,)),
        'vector': elements.Space(np.float32, (9,)),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
        'log/speed': elements.Space(np.float32),
        'log/route_dist': elements.Space(np.float32),
        'log/lat_err': elements.Space(np.float32),
        'log/solid_line': elements.Space(np.float32),
        'log/dashed_line': elements.Space(np.float32),
        'log/tire_off': elements.Space(np.float32),
        'log/collision': elements.Space(np.float32),
        'log/offroad': elements.Space(np.float32),
        'log/steer_change': elements.Space(np.float32),
        'log/steer_flip': elements.Space(np.float32),
        'log/dt': elements.Space(np.float32),
    }

  @property
  def act_space(self):
    return {
        'action': elements.Space(
            np.float32, (2,),
            np.array([-1.0, -1.0], np.float32),
            np.array([1.0, 1.0], np.float32)),
        'reset': elements.Space(bool),
    }

  def _connect(self):
    import carla
    self._carla = carla
    # Route generation uses CARLA's native waypoint graph directly (lane-locked).
    self._client = carla.Client(self._host, self._port)
    self._client.set_timeout(60.0)
    self._world = self._client.get_world()
    if self._town not in self._world.get_map().name:
      self._world = self._client.load_world(self._town)
    self._cleanup_world_actors()

    settings = self._world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = self._dt
    settings.no_rendering_mode = False
    self._world.apply_settings(settings)

    if self._traffic > 0:
      self._tm = self._client.get_trafficmanager(self._tm_port)
      self._tm.set_synchronous_mode(True)
      self._tm.set_hybrid_physics_mode(True)
      self._tm.set_hybrid_physics_radius(70.0)
      self._tm.set_random_device_seed(int(self._rng.integers(1, 2**31 - 1)))
      self._tm.set_global_distance_to_leading_vehicle(2.5)
      self._tm.global_percentage_speed_difference(20.0)

    self._map = self._world.get_map()
    self._spawns = list(self._map.get_spawn_points())
    # Spawn ego vehicle once; episodes teleport it cleanly to avoid slow actor churn.
    bp_lib = self._world.get_blueprint_library()
    ego_bp = bp_lib.find('vehicle.tesla.model3')
    ego_bp.set_attribute('role_name', 'hero')
    if ego_bp.has_attribute('color'):
      ego_bp.set_attribute('color', '220,40,40')
    for sp in self._spawns:
      self._ego = self._world.try_spawn_actor(ego_bp, sp)
      if self._ego is not None:
        break
    if self._ego is None:
      raise RuntimeError(f'Failed to spawn ego vehicle in {self._town}')

    # Agent camera: pitched down -8 deg & 85 deg FOV to cut unused sky and sharpen lane markings.
    self._spawn_cam(
        self._size[1], self._size[0], 85,
        carla.Transform(carla.Location(x=2.0, z=1.45), carla.Rotation(pitch=-8.0)), self._q_agent)
    # Collision sensor.
    col_bp = bp_lib.find('sensor.other.collision')
    col = self._world.spawn_actor(col_bp, carla.Transform(), attach_to=self._ego)
    col.listen(self._on_collision)
    self._sensors.append(col)
    # Lane-invasion sensor (penalises crossing solid/double/curb markings, not dashed passing lines).
    li_bp = bp_lib.find('sensor.other.lane_invasion')
    li = self._world.spawn_actor(li_bp, carla.Transform(), attach_to=self._ego)
    li.listen(self._on_lane_invasion)
    self._sensors.append(li)

    # Optional high-resolution multi-camera recording for demo videos.
    if self._record:
      rec_dir = pathlib.Path(self._record)
      rec_dir.mkdir(parents=True, exist_ok=True)
      self._rec_dir = rec_dir
      self._rec_log = open(rec_dir / 'steps.jsonl', 'w')
      rw, rh = self._record_size
      self._spawn_cam(rw, rh, 100, carla.Transform(carla.Location(x=2.0, z=1.45)), self._q_pilot, bloom=0.15)
      self._spawn_cam(rw, rh, 95, carla.Transform(carla.Location(x=-6.0, z=2.8), carla.Rotation(pitch=-14)), self._q_chase, bloom=0.15)
      self._spawn_cam(rw, rh, 90, carla.Transform(carla.Location(x=4.0, z=28.0), carla.Rotation(pitch=-90)), self._q_over, bloom=0.15)

    if self._traffic > 0:
      self._spawn_traffic()

    # Initial warmup ticks so sensors start streaming.
    for _ in range(3):
      fid = self._world.tick()
      self._grab_all(fid)

  def _cleanup_world_actors(self):
    sensors = list(self._world.get_actors().filter('sensor.*'))
    vehicles = list(self._world.get_actors().filter('vehicle.*'))
    for v in vehicles:
      try:
        v.set_autopilot(False, self._tm_port)
      except Exception:
        pass
    for s in sensors:
      try:
        s.stop()
      except Exception:
        pass
    if sensors:
      self._client.apply_batch([self._carla.command.DestroyActor(a) for a in sensors])
    if vehicles:
      self._client.apply_batch([self._carla.command.DestroyActor(a) for a in vehicles])

  def _spawn_cam(self, w, h, fov, tf, q, bloom=0.0):
    bp = self._world.get_blueprint_library().find('sensor.camera.rgb')
    bp.set_attribute('image_size_x', str(w))
    bp.set_attribute('image_size_y', str(h))
    bp.set_attribute('fov', str(fov))
    if bp.has_attribute('exposure_compensation'):
      bp.set_attribute('exposure_compensation', '-0.3')
    if bp.has_attribute('bloom_intensity'):
      bp.set_attribute('bloom_intensity', str(bloom))
    if bp.has_attribute('lens_flare_intensity'):
      bp.set_attribute('lens_flare_intensity', '0.0')
    cam = self._world.spawn_actor(bp, tf, attach_to=self._ego)
    cam.listen(q.put)
    self._sensors.append(cam)
    return cam

  def _spawn_traffic(self):
    bp_lib = self._world.get_blueprint_library()
    veh_bps = [
        b for b in bp_lib.filter('vehicle.*')
        if int(b.get_attribute('number_of_wheels')) == 4
        and 'firetruck' not in b.id and 'ambulance' not in b.id
        and 'carlacola' not in b.id and 'bus' not in b.id]
    order = self._rng.permutation(len(self._spawns))
    ego_loc = self._ego.get_location()
    for idx in order:
      if len(self._npcs) >= self._traffic:
        break
      sp = self._spawns[int(idx)]
      if sp.location.distance(ego_loc) < 16.0:
        continue
      bp = veh_bps[int(self._rng.integers(len(veh_bps)))]
      if bp.has_attribute('color'):
        colors = bp.get_attribute('color').recommended_values
        if colors:
          bp.set_attribute('color', colors[int(self._rng.integers(len(colors)))])
      v = self._world.try_spawn_actor(bp, sp)
      if v is not None:
        v.set_autopilot(True, self._tm_port)
        self._tm.auto_lane_change(v, True)
        self._npcs.append(v)

  def _on_collision(self, event):
    imp = event.normal_impulse
    mag = math.sqrt(imp.x * imp.x + imp.y * imp.y + imp.z * imp.z)
    self._collision_impulse = max(self._collision_impulse, mag)
  def _on_lane_invasion(self, event):
    lm = self._carla.LaneMarkingType
    solid_types = (lm.Solid, lm.SolidSolid, lm.SolidBroken, lm.BrokenSolid, lm.Curb, lm.Grass)
    for m in event.crossed_lane_markings:
      if m.type in solid_types:
        self._solid_line_hit = True
      elif m.type == lm.Broken:
        self._dashed_line_hit = True

  def _grab_all(self, fid):
    agent = _grab(self._q_agent, fid)
    if self._record:
      return agent, _grab(self._q_pilot, fid), _grab(self._q_chase, fid), _grab(self._q_over, fid)
    return agent, None, None, None

  def _pick_clear_spawn(self):
    npc_locs = [v.get_location() for v in self._npcs if v.is_alive]
    order = self._rng.permutation(len(self._spawns))
    for idx in order:
      sp = self._spawns[int(idx)]
      if all(sp.location.distance(loc) > 16.0 for loc in npc_locs):
        return sp
    return self._spawns[int(order[0])]

  def _walk_lane_route(self, start_wp, num_wps=180, step=2.0):
    """Walk CARLA's waypoint graph staying strictly in the same lane; branch only at junctions."""
    wps = [start_wp]
    wp = start_wp
    for _ in range(num_wps - 1):
      nxt = wp.next(step)
      if not nxt:
        break
      wy = math.radians(wp.transform.rotation.yaw)
      cands = [w for w in nxt if math.cos(wy - math.radians(w.transform.rotation.yaw)) > -0.35]
      if not cands:
        cands = list(nxt)
      if len(cands) == 1:
        wp = cands[0]
      elif not wp.is_junction:
        same = [w for w in cands if w.road_id == wp.road_id and w.lane_id == wp.lane_id]
        if same:
          wp = same[0]
        else:
          # Entering a junction/split: pick any legal forward branch for turn diversity.
          wp = cands[int(self._rng.integers(len(cands)))]
      else:
        wp = cands[int(self._rng.integers(len(cands)))]
      wps.append(wp)
    return wps

  def _plan_route(self, start_tf, min_wps=100):
    """Build a lane-locked forward route starting at start_tf's exact driving lane."""
    swp = self._map.get_waypoint(
        start_tf.location, project_to_road=True, lane_type=self._carla.LaneType.Driving)
    if swp is None:
      return []
    syaw = math.radians(start_tf.rotation.yaw)
    wyaw = math.radians(swp.transform.rotation.yaw)
    if math.cos(syaw - wyaw) < 0.5:
      return []
    return self._walk_lane_route(swp, num_wps=max(180, min_wps), step=2.0)

  def _extend_route_if_needed(self):
    if len(self._route) - self._wp_idx >= 60:
      return
    extra = self._walk_lane_route(self._route[-1], num_wps=120, step=2.0)
    if len(extra) > 1:
      self._route.extend(extra[1:])
  def _reset(self):
    carla = self._carla
    if self._weather_rand:
      name = WEATHERS[int(self._rng.integers(len(WEATHERS)))]
      self._world.set_weather(getattr(carla.WeatherParameters, name))
    else:
      self._world.set_weather(getattr(carla.WeatherParameters, self._weather))

    # Teleport ego to a clear spawn with a valid route, zero velocity, settle suspension.
    route = []
    sp = self._spawns[0]
    for _ in range(30):
      sp = self._pick_clear_spawn()
      route = self._plan_route(sp, min_wps=120)
      if len(route) >= 60:
        break
    self._route = route
    self._wp_idx = 0
    self._proj_seg = (0, 0.0)

    r0_tf = route[0].transform if route else sp
    sp_loc = carla.Location(x=r0_tf.location.x, y=r0_tf.location.y, z=sp.location.z + 0.25)
    sp_rot = carla.Rotation(pitch=sp.rotation.pitch, yaw=r0_tf.rotation.yaw, roll=sp.rotation.roll)
    if self._spawn_jitter > 0.0 and route and not route[0].is_junction and self._rng.random() < 0.40:
      lat_off = float(self._rng.uniform(-self._spawn_jitter, self._spawn_jitter))
      yaw_off = float(self._rng.uniform(-10.0, 10.0))
      sy = math.radians(r0_tf.rotation.yaw)
      cand = carla.Location(
          x=r0_tf.location.x - lat_off * math.sin(sy),
          y=r0_tf.location.y + lat_off * math.cos(sy),
          z=sp.location.z + 0.25)
      cwp = self._map.get_waypoint(cand, project_to_road=False, lane_type=carla.LaneType.Driving)
      if cwp is not None and not cwp.is_junction and cwp.road_id == route[0].road_id and cwp.lane_id == route[0].lane_id:
        sp_loc = cand
        sp_rot = carla.Rotation(pitch=sp.rotation.pitch, yaw=r0_tf.rotation.yaw + yaw_off, roll=sp.rotation.roll)
    sp_lift = carla.Transform(sp_loc, sp_rot)
    self._ego.set_transform(sp_lift)
    self._ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    self._ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    self._ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))

    # Settle car on wheels and drain any pre-reset collision.
    frames = None
    for _ in range(5):
      fid = self._world.tick()
      frames = self._grab_all(fid)
    self._collision_impulse = 0.0
    self._solid_line_hit = False
    self._dashed_line_hit = False
    self._ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0))

    self._done = False
    self._steps = 0
    self._route_dist = 0.0
    self._best_dist = 0.0
    self._best_step = 0
    self._steer = 0.0
    self._accel = 0.0
    self._steer_change = 0.0
    self._steer_flip = 0.0
    self._last_steer_step = 0.0
    self._prev_loc = self._ego.get_location()
    self._time = time.time()
    self._route_metrics(self._ego.get_transform())
    return self._build_obs(frames, 0.0, is_first=True)

  def _sample_route_ahead(self, dist):
    """Return smoothly interpolated Location `dist` metres ahead of ego's projection on self._route."""
    n = len(self._route)
    if n == 0:
      return self._ego.get_location()
    seg_i, seg_t = self._proj_seg
    seg_i = max(0, min(n - 1, seg_i))
    if seg_i >= n - 1:
      return self._route[-1].transform.location
    a = self._route[seg_i].transform.location
    b = self._route[seg_i + 1].transform.location
    seg_len = math.hypot(b.x - a.x, b.y - a.y)
    cur_x = a.x + seg_t * (b.x - a.x)
    cur_y = a.y + seg_t * (b.y - a.y)
    cur_z = a.z + seg_t * (b.z - a.z)
    rem = max(0.0, float(dist))
    if rem <= 1e-6:
      return self._carla.Location(x=cur_x, y=cur_y, z=cur_z)
    rem_seg = (1.0 - seg_t) * seg_len
    if rem <= rem_seg and seg_len > 1e-6:
      f = seg_t + rem / seg_len
      return self._carla.Location(
          x=a.x + f * (b.x - a.x), y=a.y + f * (b.y - a.y), z=a.z + f * (b.z - a.z))
    rem -= rem_seg
    i = seg_i + 1
    while i < n - 1:
      p = self._route[i].transform.location
      q = self._route[i + 1].transform.location
      L = math.hypot(q.x - p.x, q.y - p.y)
      if rem <= L and L > 1e-6:
        f = rem / L
        return self._carla.Location(
            x=p.x + f * (q.x - p.x), y=p.y + f * (q.y - p.y), z=p.z + f * (q.z - p.z))
      rem -= L
      i += 1
    return self._route[-1].transform.location

  def _route_metrics(self, tf):
    """Project ego continuously onto the lane-locked route polyline.

    Returns (on_driving_lane, lane_err, route_err, cos_heading, route_tangent), where lane_err is
    strictly measured to the intended route's lane centerline (not any adjacent lane drifted into).
    """
    loc = tf.location
    n = len(self._route)
    start = max(0, self._wp_idx - 2)
    end = min(n - 1, self._wp_idx + 20)
    best_d = 1e9
    best_i = self._wp_idx
    best_t = 0.0
    best_tx, best_ty = 1.0, 0.0
    for i in range(start, end):
      a = self._route[i].transform.location
      b = self._route[i + 1].transform.location
      vx, vy = b.x - a.x, b.y - a.y
      denom = vx * vx + vy * vy
      if denom < 1e-6:
        t = 0.0
        d = math.hypot(loc.x - a.x, loc.y - a.y)
      else:
        t = max(0.0, min(1.0, ((loc.x - a.x) * vx + (loc.y - a.y) * vy) / denom))
        d = math.hypot(loc.x - (a.x + t * vx), loc.y - (a.y + t * vy))
      if d < best_d:
        best_d, best_i, best_t = d, i, t
        if denom >= 1e-6:
          inv = 1.0 / math.sqrt(denom)
          best_tx, best_ty = vx * inv, vy * inv
        else:
          ry = math.radians(self._route[i].transform.rotation.yaw)
          best_tx, best_ty = math.cos(ry), math.sin(ry)

    self._wp_idx = max(self._wp_idx, best_i)
    self._proj_seg = (best_i, best_t)
    self._extend_route_if_needed()

    road_wp = self._map.get_waypoint(
        loc, project_to_road=False, lane_type=self._carla.LaneType.Driving)
    on_driving_lane = road_wp is not None
    eyaw = math.radians(tf.rotation.yaw)
    cos_head = math.cos(eyaw) * best_tx + math.sin(eyaw) * best_ty
    # Route is strictly lane-locked, so best_d IS the exact lateral error from the intended lane.
    lane_err = best_d
    return on_driving_lane, lane_err, best_d, cos_head, (best_tx, best_ty)
  def step(self, action):
    if self._client is None:
      self._connect()
    if action['reset'] or self._done:
      return self._reset()

    asked = np.asarray(action['action'], np.float32)
    step = float(asked[0]) - self._steer
    if self._steer_smooth:
      step *= self._steer_smooth
    if self._steer_rate:
      step = float(np.clip(step, -self._steer_rate, self._steer_rate))
    self._steer_change = abs(step)
    self._steer_flip = float(
        step * self._last_steer_step < 0
        and abs(step) > 0.012 and abs(self._last_steer_step) > 0.012)
    self._last_steer_step = step
    self._steer = float(np.clip(self._steer + step, -1.0, 1.0))
    # Light smoothing on throttle/brake so longitudinal control isn't bang-bang either.
    self._accel = float(0.6 * self._accel + 0.4 * float(np.clip(asked[1], -1.0, 1.0)))

    throttle = max(0.0, self._accel)
    brake = max(0.0, -self._accel)
    self._collision_impulse = 0.0
    self._solid_line_hit = False
    self._dashed_line_hit = False
    self._ego.apply_control(self._carla.VehicleControl(
        throttle=throttle, steer=self._steer, brake=brake, reverse=False))

    fid = self._world.tick()
    frames = self._grab_all(fid)

    tf = self._ego.get_transform()
    loc = tf.location
    vel = self._ego.get_velocity()
    speed = math.hypot(vel.x, vel.y)
    on_lane, lane_err, route_err, cos_head, (tx, ty) = self._route_metrics(tf)

    # Continuous forward progress along route tangent.
    ds = (loc.x - self._prev_loc.x) * tx + (loc.y - self._prev_loc.y) * ty
    self._prev_loc = loc
    self._route_dist += max(0.0, ds)
    self._steps += 1
    if self._route_dist > self._best_dist + 0.5:
      self._best_dist = self._route_dist
      self._best_step = self._steps

    # Check whether either front tire (x=+1.8m, y=±0.85m) leaves legal same-direction driving lanes.
    eyaw = math.radians(tf.rotation.yaw)
    cy, sy = math.cos(eyaw), math.sin(eyaw)
    tire_off = False
    for lat_off in (-0.85, 0.85):
      tloc = self._carla.Location(
          x=loc.x + 1.8 * cy - lat_off * sy,
          y=loc.y + 1.8 * sy + lat_off * cy,
          z=loc.z)
      twp = self._map.get_waypoint(
          tloc, project_to_road=False, lane_type=self._carla.LaneType.Driving)
      if twp is None:
        tire_off = True
        break
      tyaw = math.radians(twp.transform.rotation.yaw)
      if not twp.is_junction and math.cos(eyaw - tyaw) < 0.0:
        tire_off = True
        break

    solid_hit = self._solid_line_hit
    dashed_hit = self._dashed_line_hit
    collided = self._collision_impulse > 5.0
    # Lane-locked corridor: allow ~1.45 m recovery beyond the 1.75 m lane edge, terminate if
    # completely abandoning the lane (> max_dist = 3.2 m) or going wrong-way/off-road.
    offroad = (not on_lane) or (route_err > self._max_dist) or (cos_head < 0.0)

    # Sharp exponential lane-centering + cubic heading alignment: dead-center pays full speed,
    # 0.5 m off center cuts progress by 75%, 0.8 m cuts it by ~90%, while staying > 0 to avoid
    # early-exit local optima. Dashed and solid line crossings both incur bounded one-shot hits.
    center_mult = max(0.02, math.exp(-2.8 * lane_err))
    heading_mult = max(0.0, cos_head) ** 3
    progress = max(0.0, float(np.clip(ds, 0.0, 2.5))) * center_mult * heading_mult
    overspeed = max(0.0, speed - self._target_speed)
    reward = (
        progress
        - 0.15 * overspeed
        - (1.0 if solid_hit else 0.0)
        - (0.6 if dashed_hit else 0.0)
        - self._smooth_cost * self._steer_change
        - 0.8 * (self._steer_change ** 2)
        - 0.20 * self._steer_flip)

    terminal = collided or offroad
    if collided:
      reward = -20.0
    elif offroad:
      reward = -10.0

    timeout = (
        self._steps >= self._length
        or (self._steps - self._best_step) >= self._stall_steps)
    self._done = terminal or timeout
    return self._build_obs(
        frames, reward, is_last=self._done, is_terminal=terminal,
        speed=speed, lat_err=lane_err, collided=collided, offroad=offroad,
        solid_hit=solid_hit, dashed_hit=dashed_hit, tire_off=tire_off)

  def _build_obs(
      self, frames, reward, is_first=False, is_last=False, is_terminal=False,
      speed=0.0, lat_err=0.0, collided=False, offroad=False,
      solid_hit=False, dashed_hit=False, tire_off=False):
    agent_img, pilot_img, chase_img, over_img = frames
    tf = self._ego.get_transform()

    # Smoothly interpolated route lookahead at 4 m, 10 m, and 24 m ahead (zero discrete jumps).
    f0, r0 = _ego_vec(tf, self._sample_route_ahead(4.0))
    f1, r1 = _ego_vec(tf, self._sample_route_ahead(10.0))
    f2, r2 = _ego_vec(tf, self._sample_route_ahead(24.0))
    vec = np.array([
        speed / max(1.0, self._target_speed),
        self._steer,
        self._accel,
        np.clip(f0 / 6.0, -2.0, 2.0),
        np.clip(r0 / 4.0, -2.0, 2.0),
        np.clip(f1 / 15.0, -2.0, 2.0),
        np.clip(r1 / 15.0, -2.0, 2.0),
        np.clip(f2 / 30.0, -2.0, 2.0),
        np.clip(r2 / 30.0, -2.0, 2.0),
    ], dtype=np.float32)
    now = time.time()
    dt = 0.0 if is_first else (now - self._time)
    self._time = now

    if self._record and pilot_img is not None:
      name = f'{self._rec_count:06d}'
      Image.fromarray(agent_img).save(self._rec_dir / f'agent_{name}.png')
      Image.fromarray(pilot_img).save(self._rec_dir / f'pilot_{name}.jpg', quality=92)
      Image.fromarray(chase_img).save(self._rec_dir / f'chase_{name}.jpg', quality=92)
      Image.fromarray(over_img).save(self._rec_dir / f'overhead_{name}.jpg', quality=92)
      ahead = [
          [round(w.transform.location.x, 1), round(w.transform.location.y, 1)]
          for w in self._route[self._wp_idx:self._wp_idx + 40:2]]
      row = dict(
          frame=name, town=self._town, step=self._steps,
          x=float(tf.location.x), y=float(tf.location.y), yaw=float(tf.rotation.yaw),
          speed=float(speed), steer=float(self._steer), accel=float(self._accel),
          lat_err=float(lat_err), route_dist=float(self._route_dist),
          gps_r1=float(r1), gps_f1=float(f1), gps_r0=float(r0), ahead=ahead,
          collided=bool(collided), offroad=bool(offroad),
          solid_hit=bool(solid_hit), dashed_hit=bool(dashed_hit), tire_off=bool(tire_off),
          first=bool(is_first), last=bool(is_last), terminal=bool(is_terminal))
      self._rec_log.write(json.dumps(row) + '\n')
      self._rec_log.flush()
      self._rec_count += 1

    return {
        'image': agent_img,
        'vector': vec,
        'reward': np.float32(reward),
        'is_first': is_first,
        'is_last': is_last,
        'is_terminal': is_terminal,
        'log/speed': np.float32(speed),
        'log/route_dist': np.float32(self._route_dist),
        'log/lat_err': np.float32(lat_err),
        'log/solid_line': np.float32(1.0 if solid_hit else 0.0),
        'log/dashed_line': np.float32(1.0 if dashed_hit else 0.0),
        'log/tire_off': np.float32(1.0 if tire_off else 0.0),
        'log/collision': np.float32(1.0 if collided else 0.0),
        'log/offroad': np.float32(1.0 if offroad else 0.0),
        'log/steer_change': np.float32(0.0 if is_first else self._steer_change),
        'log/steer_flip': np.float32(0.0 if is_first else self._steer_flip),
        'log/dt': np.float32(dt),
    }

  def close(self):
    if self._rec_log is not None:
      self._rec_log.close()
      self._rec_log = None
    if self._world is not None and self._client is not None:
      for v in self._npcs:
        try:
          v.set_autopilot(False, self._tm_port)
        except Exception:
          pass
      for s in self._sensors:
        try:
          s.stop()
        except Exception:
          pass
      cmds = [self._carla.command.DestroyActor(a) for a in self._sensors]
      cmds += [self._carla.command.DestroyActor(a) for a in self._npcs]
      if self._ego is not None:
        cmds.append(self._carla.command.DestroyActor(self._ego))
      if cmds:
        try:
          self._client.apply_batch(cmds)
        except Exception:
          pass
      self._sensors = []
      self._npcs = []
      self._ego = None
