#!/usr/bin/env bash
# Mirror envs/ patches/ scripts/ from local carla-worldmodel/ to the Slurm node.
set -euo pipefail
cd "$(dirname "$0")/.."
LOGIN=${LOGIN:?set LOGIN (e.g. a4)}
JOB=${JOB:?set JOB to the running Slurm job id}
NODE_DIR=${NODE_DIR:-/home/AMD/absheikh/carla-worldmodel}
tar cz --exclude='__pycache__' envs patches scripts |
  ssh -o BatchMode=yes "$LOGIN" "srun --jobid=$JOB --overlap -n1 bash -c 'mkdir -p $NODE_DIR && cd $NODE_DIR && tar xz && if [ -d dreamerv3/embodied/envs ] && ls envs/*.py >/dev/null 2>&1; then cp envs/*.py dreamerv3/embodied/envs/; fi && find envs patches scripts -type f -not -path \"*__pycache__*\" | xargs md5sum | sort -k2 | md5sum'"
find envs patches scripts -type f -not -path '*__pycache__*' | xargs md5sum | sort -k2 | md5sum
