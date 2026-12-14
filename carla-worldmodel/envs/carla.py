"""CARLA 0.9.16 environment for DreamerV3 (synchronous lock-step mode).

One CARLA server per worker (port_base + index * port_stride), optionally pinned to different towns via
`towns='Town01,Town02,Town03,Town05'`. Observations are the front RGB camera plus a 7-element vector
(speed, previous controls, coarse GPS direction to waypoints ~10 m and ~24 m ahead).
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
      max_dist=3.5, stall_steps=120, steer_smooth=0.35, steer_rate=0.22,
      smooth_cost=0.15, record='', record_size=(640, 360), seed=0,
      carla_dir='/tmp/absheikh_carla', spawn_jitter=0.0):
    town_list = [t.strip() for t in str(towns).split(',') if t.strip()]
    self._town = town_list[int(index) % len(town_list)] if town_list else str(task)
    self._index = int(index)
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
    self._done = True
    self._rec_log = None
    self._rec_count = 0

  @property
  def obs_space(self):
    return {
        'image': elements.Space(np.uint8, self._size + (3,)),
        'vector': elements.Space(np.float32, (7,)),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
        'log/speed': elements.Space(np.float32),
        'log/route_dist': elements.Space(np.float32),
        'log/lat_err': elements.Space(np.float32),
        'log/solid_line': elements.Space(np.float32),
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
    agents_path = str(pathlib.Path(self._carla_dir) / 'PythonAPI' / 'carla')
    if agents_path not in sys.path:
      sys.path.insert(0, agents_path)
    from agents.navigation.global_route_planner import GlobalRoutePlanner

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
    self._grp = GlobalRoutePlanner(self._map, 2.0)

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

    # Agent camera (exact resolution sent to DreamerV3).
    self._spawn_cam(
        self._size[1], self._size[0], 100,
        carla.Transform(carla.Location(x=2.0, z=1.45)), self._q_agent)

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
        break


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

  def _plan_route(self, start_tf, min_wps=100):
    """Plan a route starting from start_tf that actually moves forward (no opposite-lane snap or U-turn)."""
    start_loc = start_tf.location
    syaw = math.radians(start_tf.rotation.yaw)
    order = self._rng.permutation(len(self._spawns))
    best = []
    for min_d in (60.0, 25.0):
      for idx in order[:35]:
        dst = self._spawns[int(idx)].location
        if start_loc.distance(dst) < min_d:
          continue
        pts = self._grp.trace_route(start_loc, dst)
        if len(pts) < 10:
          continue
        wps = [wp for wp, _ in pts]
        # Reject routes that snap to the opposite lane or start behind start_tf.
        w0_yaw = math.radians(wps[0].transform.rotation.yaw)
        fwd, right = _ego_vec(start_tf, wps[min(5, len(wps) - 1)].transform.location)
        if math.cos(syaw - w0_yaw) < 0.5 or fwd < 3.0 or abs(right) > 4.0:
          continue
        if len(wps) >= min_wps:
          return wps
        if len(wps) > len(best):
          best = wps
      if best:
        break
    return best

  def _extend_route_if_needed(self):
    if len(self._route) - self._wp_idx >= 40:
      return
    extra = self._plan_route(self._route[-1].transform, min_wps=60)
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
    for _ in range(20):
      sp = self._pick_clear_spawn()
      route = self._plan_route(sp, min_wps=80)
      if len(route) >= 40:
        break
    self._route = route
    self._wp_idx = 0

    sp_loc = carla.Location(x=sp.location.x, y=sp.location.y, z=sp.location.z + 0.25)
    sp_rot = carla.Rotation(pitch=sp.rotation.pitch, yaw=sp.rotation.yaw, roll=sp.rotation.roll)
    if self._spawn_jitter > 0.0 and self._rng.random() < 0.35:
      lat_off = float(self._rng.uniform(-self._spawn_jitter, self._spawn_jitter))
      yaw_off = float(self._rng.uniform(-10.0, 10.0))
      sy = math.radians(sp.rotation.yaw)
      cand = carla.Location(
          x=sp.location.x - lat_off * math.sin(sy),
          y=sp.location.y + lat_off * math.cos(sy),
          z=sp.location.z + 0.25)
      cwp = self._map.get_waypoint(cand, project_to_road=False, lane_type=carla.LaneType.Driving)
      if cwp is not None and not cwp.is_junction:
        sp_loc = cand
        sp_rot = carla.Rotation(pitch=sp.rotation.pitch, yaw=sp.rotation.yaw + yaw_off, roll=sp.rotation.roll)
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
    return self._build_obs(frames, 0.0, is_first=True)

  def _route_metrics(self, tf):
    """Advance route pointer and compute (on_driving_lane, lane_err, route_err, cos_heading, route_tangent)."""
    loc = tf.location
    end = min(len(self._route), self._wp_idx + 20)
    best_i = self._wp_idx
    best_d = 1e9
    for i in range(self._wp_idx, end):
      d = loc.distance(self._route[i].transform.location)
      if d < best_d:
        best_d, best_i = d, i
    self._wp_idx = best_i
    self._extend_route_if_needed()
    # Point-to-segment distance handles sparse 10-15 m jumps across planned lane changes.
    route_err = best_d
    for j in (best_i - 1, best_i):
      if 0 <= j < len(self._route) - 1:
        a = self._route[j].transform.location
        b = self._route[j + 1].transform.location
        route_err = min(route_err, _seg_dist(loc.x, loc.y, a.x, a.y, b.x, b.y))
    rwp = self._route[self._wp_idx]
    ryaw = math.radians(rwp.transform.rotation.yaw)
    tx, ty = math.cos(ryaw), math.sin(ryaw)

    # Nearest legal driving lane (allows legal adjacent lanes when overtaking traffic).
    # Inside intersections CARLA has overlapping cross-street lanes, so use the planned route waypoint there.
    road_wp = self._map.get_waypoint(
        loc, project_to_road=False, lane_type=self._carla.LaneType.Driving)
    on_driving_lane = road_wp is not None
    eyaw = math.radians(tf.rotation.yaw)
    in_junction = bool(rwp.is_junction or (on_driving_lane and road_wp.is_junction))
    if on_driving_lane and not in_junction:
      rloc = road_wp.transform.location
      lyaw = math.radians(road_wp.transform.rotation.yaw)
      lane_err = abs(-(loc.x - rloc.x) * math.sin(lyaw) + (loc.y - rloc.y) * math.cos(lyaw))
      cos_head = math.cos(eyaw - lyaw)
    else:
      rloc = rwp.transform.location
      lane_err = abs(-(loc.x - rloc.x) * math.sin(ryaw) + (loc.y - rloc.y) * math.cos(ryaw))
      cos_head = math.cos(eyaw - ryaw)
    return on_driving_lane, lane_err, route_err, cos_head, (tx, ty)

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
        and abs(step) > 0.02 and abs(self._last_steer_step) > 0.02)
    self._last_steer_step = step
    self._steer = float(np.clip(self._steer + step, -1.0, 1.0))
    # Light smoothing on throttle/brake so longitudinal control isn't bang-bang either.
    self._accel = float(0.5 * self._accel + 0.5 * float(np.clip(asked[1], -1.0, 1.0)))

    throttle = max(0.0, self._accel)
    brake = max(0.0, -self._accel)
    self._collision_impulse = 0.0
    self._solid_line_hit = False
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
    collided = self._collision_impulse > 5.0
    # In traffic mode allow adjacent same-direction lane (3.5 m) + margin for overtakes,
    # while terminating missed T-junction turns quickly.
    route_limit = max(self._max_dist, 6.0) if self._traffic > 0 else self._max_dist
    offroad = (not on_lane) or (route_err > route_limit) or (cos_head < 0.0)

    # Multiplicative lane-centering & heading reward: centered driving pays up to 20x more
    # than line-straddling without making on-road survival deeply negative (avoids early-exit
    # local optima). Solid-line crossings get a bounded one-shot penalty; steering penalty
    # targets sign reversals so smooth decisive turns remain cheap.
    center_mult = max(0.05, 1.0 - (min(lane_err, 1.5) / 1.35) ** 2)
    heading_mult = max(0.0, cos_head)
    progress = max(0.0, float(np.clip(ds, 0.0, 2.5))) * center_mult * heading_mult
    overspeed = max(0.0, speed - self._target_speed)
    reward = (
        progress
        - 0.15 * overspeed
        - (0.5 if solid_hit else 0.0)
        - self._smooth_cost * self._steer_change
        - 0.6 * (self._steer_change ** 2)
        - 0.15 * self._steer_flip)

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
        solid_hit=solid_hit, tire_off=tire_off)

  def _build_obs(
      self, frames, reward, is_first=False, is_last=False, is_terminal=False,
      speed=0.0, lat_err=0.0, collided=False, offroad=False,
      solid_hit=False, tire_off=False):
    agent_img, pilot_img, chase_img, over_img = frames
    tf = self._ego.get_transform()

    # Coarse GPS direction to route waypoints ~10 m (5 wps) and ~24 m (12 wps) ahead.
    i1 = min(len(self._route) - 1, self._wp_idx + 5)
    i2 = min(len(self._route) - 1, self._wp_idx + 12)
    f1, r1 = _ego_vec(tf, self._route[i1].transform.location)
    f2, r2 = _ego_vec(tf, self._route[i2].transform.location)
    vec = np.array([
        speed / max(1.0, self._target_speed),
        self._steer,
        self._accel,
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
          gps_r1=float(r1), gps_f1=float(f1), ahead=ahead,
          collided=bool(collided), offroad=bool(offroad),
          solid_hit=bool(solid_hit), tire_off=bool(tire_off),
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
