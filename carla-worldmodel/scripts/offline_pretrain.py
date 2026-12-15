"""Offline world-model + critic + BC pretraining on DreamerV3 replay chunks.

Trains DreamerV3 (size25m, carla128) purely from a pre-collected replay buffer
(no live CARLA server required), refreshes RSSM replay bookmarks, saves the
pretrained agent checkpoint, and prepares a ready-to-resume online run dir with
the refreshed replay buffer + SamplesPerInsert limiter checkpoint.
"""

import argparse
import json
import pathlib
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'dreamerv3'))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--src_replay', required=True, help='Dir containing expert *.npz chunks')
  ap.add_argument('--offline_dir', required=True, help='Output dir for offline checkpoint & logs')
  ap.add_argument('--online_dir', required=True, help='Seeded online run dir (gets refreshed replay)')
  ap.add_argument('--updates', type=int, default=6000, help='Gradient steps (1024 steps each)')
  ap.add_argument('--log_every', type=int, default=200)
  ap.add_argument('--save_every', type=int, default=1500)
  ap.add_argument('--bc_scale', type=float, default=1.0)
  ap.add_argument('--value_scale', type=float, default=0.5)
  ap.add_argument('--repval_scale', type=float, default=0.3)
  ap.add_argument('--train_ratio', type=float, default=64.0)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--seed_replay_only', action='store_true', help='Skip training and only write online ckpt/replay from src_replay')
  args = ap.parse_args()

  import elements
  import embodied
  import ruamel.yaml as yaml
  from dreamerv3.agent import Agent

  offline_dir = pathlib.Path(args.offline_dir)
  online_dir = pathlib.Path(args.online_dir)
  offline_dir.mkdir(parents=True, exist_ok=True)
  online_replay_dir = online_dir / 'replay'
  online_replay_dir.mkdir(parents=True, exist_ok=True)

  # Copy expert chunks into online_dir/replay so raw archive stays untouched.
  src_files = sorted(pathlib.Path(args.src_replay).glob('*.npz'))
  if not src_files:
    raise RuntimeError(f'No .npz replay chunks found in {args.src_replay}')
  existing = {p.name for p in online_replay_dir.glob('*.npz')}
  copied = 0
  for p in src_files:
    if p.name not in existing:
      shutil.copy2(p, online_replay_dir / p.name)
      copied += 1
  print(f'Prepared {len(src_files)} replay chunks in {online_replay_dir} ({copied} copied)', flush=True)

  # Build exact DreamerV3 size25m + carla + carla128 config.
  cfg_text = (ROOT / 'dreamerv3' / 'dreamerv3' / 'configs.yaml').read_text()
  cfgs = yaml.YAML(typ='safe').load(cfg_text)
  config = elements.Config(cfgs['defaults'])
  for name in ('size25m', 'carla', 'carla128'):
    config = config.update(cfgs[name])
  config = config.update({
      'logdir': str(offline_dir),
      'seed': args.seed,
      'agent.loss_scales.bc': args.bc_scale,
      'agent.loss_scales.policy': 0.0,
      'agent.loss_scales.value': args.value_scale,
      'agent.loss_scales.repval': args.repval_scale,
  })
  config.save(elements.Path(offline_dir) / 'config.yaml')

  # Construct obs/act spaces directly without touching CARLA.
  obs_space = {
      'image': elements.Space(np.uint8, (128, 128, 3)),
      'vector': elements.Space(np.float32, (9,)),
      'reward': elements.Space(np.float32),
      'is_first': elements.Space(bool),
      'is_last': elements.Space(bool),
      'is_terminal': elements.Space(bool),
  }
  act_space = {
      'action': elements.Space(
          np.float32, (2,),
          np.array([-1.0, -1.0], np.float32),
          np.array([1.0, 1.0], np.float32)),
  }

  agent = Agent(obs_space, act_space, elements.Config(
      **config.agent,
      logdir=str(offline_dir),
      seed=config.seed,
      jax=config.jax,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      replay_context=config.replay_context,
      report_length=config.report_length,
      replica=0,
      replicas=1,
  ))

  batlen = config.batch_length
  length = config.consec_train * batlen + config.replay_context
  replay = embodied.replay.Replay(
      length=length,
      capacity=int(config.replay.size),
      online=False,
      chunksize=config.replay.chunksize,
      directory=elements.Path(online_replay_dir),
      save_wait=True,
      name='offline_train',
      seed=args.seed,
  )
  replay.load()
  print(f'Loaded replay: {len(replay)} items across {len(replay.chunks)} chunks', flush=True)
  if not args.seed_replay_only:
    from functools import partial as bind

    def make_stream(mode):
      fn = bind(replay.sample, config.batch_size, mode)
      st = embodied.streams.Stateless(fn)
      return iter(agent.stream(embodied.streams.Consec(
          st,
          length=config.batch_length if mode == 'train' else config.report_length,
          consec=config.consec_train if mode == 'train' else config.consec_report,
          prefix=config.replay_context,
          strict=(mode == 'train'),
          contiguous=True)))

    stream = make_stream('train')
    carry = agent.init_train(config.batch_size)

    cp_agent = elements.Checkpoint(elements.Path(offline_dir) / 'ckpt/agent')
    cp_agent.agent = agent
    metrics_path = offline_dir / 'metrics.jsonl'
    t0 = time.time()
    t_log = t0
    agg = elements.Agg()
    batch_steps = config.batch_size * batlen

    for upd in range(1, args.updates + 1):
      batch = next(stream)
      carry, outs, mets = agent.train(carry, batch)
      if 'replay' in outs:
        replay.update(outs['replay'])
      agg.add(mets)

      if upd % args.log_every == 0 or upd == args.updates:
        now = time.time()
        dt = max(1e-3, now - t_log)
        fps = (args.log_every if upd % args.log_every == 0 else upd % args.log_every) * batch_steps / dt
        res = {k: float(v) for k, v in agg.result().items() if np.ndim(v) == 0}
        row = {'update': upd, 'replayed': upd * batch_steps, 'fps_train': round(fps, 1), **res}
        with metrics_path.open('a') as f:
          f.write(json.dumps(row) + '\n')
        print(
            f'[offline {upd:5d}/{args.updates}] fps={fps:6.1f} '
            f'img={res.get("loss/image", 0):6.1f} vec={res.get("loss/vector", 0):.4f} '
            f'rew={res.get("loss/rew", 0):.3f} con={res.get("loss/con", 0):.4f} '
            f'dyn={res.get("loss/dyn", 0):.3f} bc={res.get("loss/bc", 0):.3f} '
            f'bc_mse={res.get("bc_mse", 0):.5f}',
            flush=True)
        t_log = now

      if upd % args.save_every == 0 or upd == args.updates:
        cp_agent.save()

    # Run one open-loop world-model report video for visual sanity check.
    rep_stream = make_stream('report')
    rep_carry = agent.init_report(config.batch_size)
    rep_batch = next(rep_stream)
    _, rep_mets = agent.report(rep_carry, rep_batch)
    if 'openloop/image' in rep_mets:
      vid = np.asarray(rep_mets['openloop/image'])
      np.save(str(offline_dir / 'dream_offline.npy'), vid)
      print(f'Saved open-loop offline dream array: {offline_dir / "dream_offline.npy"} {vid.shape}', flush=True)

    # Flush refreshed RSSM bookmarks back to disk (must also clear per-chunk .saved flags).
    for ch in replay.chunks.values():
      ch.saved = False
    replay.saved.clear()
    replay.save()
  else:
    t0 = time.time()
    print(f'Seed-replay-only mode: preserving existing agent ckpt in {offline_dir}', flush=True)
  replay_eval = embodied.replay.Replay(
      length=config.consec_report * config.report_length + config.replay_context,
      capacity=int(config.replay.size // 10),
      chunksize=config.replay.chunksize,
      directory=elements.Path(online_dir / 'replay_eval'),
      save_wait=True,
      name='offline_eval',
  )
  limiter = embodied.limiters.SamplesPerInsert(
      args.train_ratio / batlen,
      tolerance=4 * config.batch_size,
      minsize=config.batch_size * length,
  )
  limiter.size = len(replay)
  limiter.avail = 0.0

  cp_replay = elements.Checkpoint(elements.Path(online_dir) / 'ckpt/replay')
  cp_replay.replay_train = replay
  cp_replay.replay_eval = replay_eval
  cp_replay.limiter = limiter
  cp_replay.save()

  latest_agent = (offline_dir / 'ckpt/agent/latest').read_text().strip()
  print(f'\n=== OFFLINE PRETRAINING COMPLETE ({time.time() - t0:.1f}s) ===', flush=True)
  print(f'Pretrained agent: {offline_dir / "ckpt/agent" / latest_agent}', flush=True)
  print(f'Seeded online replay: {online_dir / "ckpt/replay"} ({len(replay)} items)', flush=True)


if __name__ == '__main__':
  main()
