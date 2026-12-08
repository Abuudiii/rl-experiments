"""Compose a 4-panel HD demo video from a folder recorded by envs/carla.py (--env.carla.record).

  uv run --with pillow python scripts/make_carla_video.py RECORD_DIR OUT.mp4 [--title TEXT] [--fps 10]

Panels (1280x720 total, 640x360 each):
  Top-left:     PILOT VIEW (640x360) with the exact agent input (64x64 or 128x128) inset
  Top-right:    CHASE CAMERA (640x360)
  Bottom-left:  HAWKEYE OVERHEAD CAMERA (640x360)
  Bottom-right: LIVE GPS ROUTE MAP + TELEMETRY (speed, steer, throttle/brake, distance)
"""
import argparse
import json
import math
import pathlib
import subprocess

from PIL import Image, ImageDraw, ImageFont

W, H = 640, 360
BG, FG, DIM = (16, 18, 22), (238, 240, 245), (140, 145, 160)
GREEN, RED, YELLOW, CYAN = (70, 220, 120), (235, 85, 85), (245, 200, 60), (80, 190, 250)

parser = argparse.ArgumentParser()
parser.add_argument('record', type=pathlib.Path)
parser.add_argument('out', type=pathlib.Path)
parser.add_argument('--title', default='DreamerV3 in CARLA')
parser.add_argument('--fps', type=int, default=10)
parser.add_argument('--episode', type=int, default=0, help='0-based episode index to render (default: longest if -1)')
parser.add_argument('--crf', type=int, default=20)
args = parser.parse_args()


def font(size):
  found = subprocess.run(['fc-match', '-f', '%{file}', 'sans'], capture_output=True, text=True).stdout.strip()
  return ImageFont.truetype(found, size) if found else ImageFont.load_default()


SMALL, MEDIUM, BIG = font(15), font(19), font(34)

all_rows = [json.loads(line) for line in (args.record / 'steps.jsonl').read_text().splitlines() if line.strip()]
episodes = []
cur = []
for r in all_rows:
  if r.get('first') and cur:
    episodes.append(cur)
    cur = []
  cur.append(r)
  if r.get('last'):
    episodes.append(cur)
    cur = []
if cur:
  episodes.append(cur)

if args.episode < 0:
  rows = max(episodes, key=lambda ep: ep[-1]['route_dist'])
else:
  rows = episodes[min(args.episode, len(episodes) - 1)]

# Build global bounding box for map panel from all car positions + planned ahead points.
pts = [(r['x'], r['y']) for r in rows]
for r in rows:
  for p in r.get('ahead', []):
    pts.append((p[0], p[1]))
lo_x, hi_x = min(p[0] for p in pts), max(p[0] for p in pts)
lo_y, hi_y = min(p[1] for p in pts), max(p[1] for p in pts)
span_x = max(20.0, hi_x - lo_x)
span_y = max(20.0, hi_y - lo_y)
MAP_X0, MAP_Y0, MAP_W, MAP_H = 16, 42, 270, 300
zoom = min((MAP_W - 20) / span_x, (MAP_H - 20) / span_y)


def to_map(x, y):
  px = MAP_X0 + MAP_W / 2 + (x - (lo_x + hi_x) / 2) * zoom
  py = MAP_Y0 + MAP_H / 2 + (y - (lo_y + hi_y) / 2) * zoom
  return px, py


def label(draw, text):
  draw.rectangle([0, 0, W, 26], fill=(0, 0, 0))
  draw.text((10, 4), text, font=SMALL, fill=FG)


def bar(draw, y, name, value, lo, hi, text, color=GREEN):
  x0, x1 = 310, W - 82
  draw.text((x0, y), name, font=SMALL, fill=DIM)
  draw.text((x1 + 10, y + 18), text, font=SMALL, fill=FG)
  draw.rectangle([x0, y + 20, x1, y + 34], outline=DIM)
  zero = x0 + (0 - lo) / (hi - lo) * (x1 - x0)
  pos = x0 + (min(max(value, lo), hi) - lo) / (hi - lo) * (x1 - x0)
  draw.rectangle([min(zero, pos), y + 21, max(zero, pos), y + 33], fill=color)


ffmpeg = subprocess.Popen([
    'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{2 * W}x{2 * H}',
    '-r', str(args.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(args.crf),
    str(args.out)], stdin=subprocess.PIPE)

trail = []
for idx, row in enumerate(rows):
  canvas = Image.new('RGB', (2 * W, 2 * H), BG)
  f = row['frame']

  # Top-left: Pilot + exact agent input inset
  pilot = Image.open(args.record / f'pilot_{f}.jpg').convert('RGB').resize((W, H), Image.LANCZOS)
  draw = ImageDraw.Draw(pilot)
  label(draw, f"PILOT VIEW  ({row.get('town', 'CARLA')})")
  agent = Image.open(args.record / f'agent_{f}.png').convert('RGB')
  aw, ah = agent.size
  inset = agent.resize((128, 128), Image.NEAREST)
  pilot.paste(inset, (W - 138, H - 138))
  draw.rectangle([W - 139, H - 139, W - 9, H - 9], outline=FG)
  draw.text((W - 144, H - 158), f'agent {aw}x{ah}', font=SMALL, fill=FG)
  canvas.paste(pilot, (0, 0))

  # Top-right: Chase camera
  chase = Image.open(args.record / f'chase_{f}.jpg').convert('RGB').resize((W, H), Image.LANCZOS)
  label(ImageDraw.Draw(chase), 'CHASE CAMERA')
  canvas.paste(chase, (W, 0))

  # Bottom-left: Overhead / Hawkeye
  over = Image.open(args.record / f'overhead_{f}.jpg').convert('RGB').resize((W, H), Image.LANCZOS)
  label(ImageDraw.Draw(over), 'HAWKEYE  (overhead follow camera)')
  canvas.paste(over, (0, H))

  # Bottom-right: Map & Telemetry
  panel = Image.new('RGB', (W, H), BG)
  draw = ImageDraw.Draw(panel)
  label(draw, f"MAP & TELEMETRY  —  {args.title}")
  draw.rectangle([MAP_X0, MAP_Y0, MAP_X0 + MAP_W, MAP_Y0 + MAP_H], fill=(24, 27, 34), outline=(50, 55, 68))
  ahead = [to_map(p[0], p[1]) for p in row.get('ahead', [])]
  if len(ahead) > 1:
    draw.line(ahead, fill=CYAN, width=4)
  trail.append(to_map(row['x'], row['y']))
  if len(trail) > 1:
    draw.line(trail, fill=YELLOW, width=2)
  cx, cy = trail[-1]
  draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=GREEN, outline=FG)

  kmh = row['speed'] * 3.6
  draw.text((310, 42), f"{kmh:4.1f} km/h", font=BIG, fill=FG)
  draw.text((310, 84), f"{idx / args.fps:5.1f} s   {row['route_dist']:5.0f} m driven", font=MEDIUM, fill=DIM)
  bar(draw, 128, 'steering', row['steer'], -1.0, 1.0, f"{row['steer']:+.2f}", GREEN)
  accel = row['accel']
  bar(draw, 182, 'throttle / brake', accel, -1.0, 1.0, f"{accel:+.2f}", GREEN if accel >= 0 else RED)
  bar(draw, 236, 'lane offset (m)', row['lat_err'], 0.0, 3.5, f"{row['lat_err']:.2f}", YELLOW)
  gps_ang = math.degrees(math.atan2(row['gps_r1'], max(0.1, row['gps_f1'])))
  bar(draw, 290, 'GPS turn cue (deg)', gps_ang, -60.0, 60.0, f"{gps_ang:+.0f}°", CYAN)
  canvas.paste(panel, (W, H))

  ffmpeg.stdin.write(canvas.tobytes())

ffmpeg.stdin.close()
ffmpeg.wait()
print(f"wrote {args.out}: {len(rows)} frames ({len(rows)/args.fps:.1f}s), {rows[-1]['route_dist']:.0f} m, terminal={rows[-1]['terminal']}")
