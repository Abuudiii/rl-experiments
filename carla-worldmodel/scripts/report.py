"""Summarise a CARLA DreamerV3 run: learning curve (distance & return vs driving minutes), eval stats, and videos.

  python scripts/report.py RUN_DIR OUT_DIR [--eval EVAL_DIR ...] [--hz 10]
"""
import argparse
import json
import pathlib
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def series(path, key):
  steps, values = [], []
  for line in path.read_text().splitlines():
    row = json.loads(line)
    if key in row:
      steps.append(row['step'])
      values.append(row[key])
  return steps, values


def videos(run, key):
  folder = run / 'scope' / (key.replace('/', '-') + '.mp4')
  return sorted(folder.glob('*.mp4')) if folder.is_dir() else []


parser = argparse.ArgumentParser()
parser.add_argument('run', type=pathlib.Path)
parser.add_argument('out', type=pathlib.Path)
parser.add_argument('--eval', type=pathlib.Path, nargs='*', default=[])
parser.add_argument('--hz', type=float, default=10.0)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
minutes = lambda steps: [s / args.hz / 60.0 for s in steps]

metrics = args.run / 'metrics.jsonl'
s_steps, scores = series(metrics, 'episode/score')
d_steps, dists = series(metrics, 'epstats/log/route_dist/max')
print(f'run {args.run}: {len(scores)} episodes, last step {s_steps[-1] if s_steps else 0}')
for target in (100, 300, 500):
  first = next((s for s, v in zip(d_steps, dists) if v >= target), None)
  if first is not None:
    print(f'first {target}m route: step {first} = {first / args.hz / 60:.1f} min of driving')
print(f'best route distance logged: {max(dists, default=0):.1f} m; best episode score: {max(scores, default=0):.1f}')

fig, axes = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
axes[0].plot(minutes(s_steps), scores, '.', markersize=2.5, alpha=0.45)
axes[0].set_ylabel('episode return')
axes[1].plot(minutes(d_steps), dists, '-', linewidth=1.6)
axes[1].set_ylabel('best route distance per log interval (m)')
axes[1].set_xlabel('simulated driving time (minutes, all cars summed)')
fig.tight_layout()
fig.savefig(args.out / 'curve.png', dpi=150)
print('wrote', args.out / 'curve.png')

for folder in args.eval:
  _, es = series(folder / 'metrics.jsonl', 'episode/score')
  _, el = series(folder / 'metrics.jsonl', 'episode/length')
  _, ed = series(folder / 'metrics.jsonl', 'epstats/log/route_dist/max')
  _, ec = series(folder / 'metrics.jsonl', 'epstats/log/collision/max')
  print(f'eval {folder.name}: {len(es)} eps | scores={[round(v, 1) for v in es]} | '
        f'lens={[int(v) for v in el]} | max_dists={[round(v, 1) for v in ed]} | cols={[int(v) for v in ec]}')

policy = videos(args.run, 'epstats/policy_image')
dream = videos(args.run, 'report/openloop/image')
for name, files, idx in [('drive_before.mp4', policy, 0), ('drive_after.mp4', policy, -1), ('dream.mp4', dream, -1)]:
  if files:
    shutil.copy(files[idx], args.out / name)
    print('wrote', args.out / name, '<-', files[idx].name)
  else:
    print('missing video for', name)
