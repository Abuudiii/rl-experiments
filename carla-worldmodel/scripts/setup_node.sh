#!/usr/bin/env bash
# Idempotent node setup for carla-worldmodel. Run inside an srun step with cwd = /home/AMD/absheikh/carla-worldmodel.
set -euo pipefail
ROOT=$(pwd)
CARLA=${CARLA_DIR:-/tmp/absheikh_carla}
DREAMER_SHA=e01491fad6434b2245a3b8ca201dd7faedcc458c
UV=/home/AMD/absheikh/.local/bin/uv

if [ ! -d dreamerv3/.git ]; then
  git clone -q https://github.com/danijar/dreamerv3 dreamerv3
fi
git -C dreamerv3 checkout -q -f "$DREAMER_SHA"
git -C dreamerv3 apply "$ROOT/patches/dreamerv3.patch"
if ls envs/*.py >/dev/null 2>&1; then
  cp envs/*.py dreamerv3/embodied/envs/
fi

if [ ! -x .venv/bin/python ]; then
  $UV venv -q -p /usr/bin/python3.12 .venv
  $UV pip install -q -p .venv/bin/python \
    "jax[cuda13]==0.12.0.1" jaxlib==0.12.0.1 \
    carla==0.9.16 numpy pillow gymnasium av chex colored_traceback einops elements granular ipdb \
    jaxtyping ninjax optax portal scope tqdm matplotlib networkx shapely
fi

if [ ! -x "$CARLA/CarlaUE4.sh" ]; then
  mkdir -p "$CARLA"
  curl -sSL -o "$CARLA/CARLA_0.9.16.tar.gz.part" https://downloads.carlasim.com/Linux/CARLA_0.9.16.tar.gz
  mv "$CARLA/CARLA_0.9.16.tar.gz.part" "$CARLA/CARLA_0.9.16.tar.gz"
  tar -xzf "$CARLA/CARLA_0.9.16.tar.gz" -C "$CARLA"
  rm -f "$CARLA/CARLA_0.9.16.tar.gz"
fi
echo "setup done: carla=$CARLA dreamerv3=$DREAMER_SHA"
