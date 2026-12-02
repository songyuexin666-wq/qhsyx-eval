#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
learner_name=${C3_LEARNER_ENV_NAME:-c3-dreamer}
worker_name=${C3_HABITAT_ENV_NAME:-c3-habitat}
habitat_commit=24dfda7a746037f7b6b63730a02e3d05a688fff0

if [[ -n "${C3_CONDA_COMMAND:-}" ]]; then
  conda_cmd=$C3_CONDA_COMMAND
elif command -v mamba >/dev/null 2>&1; then
  conda_cmd=mamba
elif command -v conda >/dev/null 2>&1; then
  conda_cmd=conda
elif command -v micromamba >/dev/null 2>&1; then
  conda_cmd=micromamba
else
  echo 'Install Miniforge/Conda, Mamba, or Micromamba first.' >&2
  exit 2
fi

if "$conda_cmd" run -n "$learner_name" python -c 'pass' >/dev/null 2>&1; then
  echo "Environment already exists: $learner_name" >&2
  exit 3
fi
if "$conda_cmd" run -n "$worker_name" python -c 'pass' >/dev/null 2>&1; then
  echo "Environment already exists: $worker_name" >&2
  exit 3
fi

"$conda_cmd" env create --name "$learner_name" --file "$repo_root/environment_dreamerv3.yaml"
"$conda_cmd" env create --name "$worker_name" --file "$repo_root/environment_habitat.yaml"

# Habitat 0.3.3 declares NumPy >=2, but the validated C3 tensor ABI and JAX
# checkpoint use NumPy 1.26. Build the exact tested Habitat commit without
# asking pip to replace the pinned numerical stack.
HABITAT_BUILD_GUI_VIEWERS=OFF \
HABITAT_WITH_BULLET=ON \
CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}" \
  "$conda_cmd" run -n "$worker_name" python -m pip install --no-deps \
  "git+https://github.com/facebookresearch/habitat-sim.git@$habitat_commit"

"$conda_cmd" run -n "$worker_name" python -m pip install --no-deps \
  --editable "$repo_root/graph_scorer"

learner_site=$(
  "$conda_cmd" run -n "$learner_name" \
    python -c 'import site; print(site.getsitepackages()[0])'
)
printf '%s\n' \
  "$repo_root/third_party/dreamerv3" \
  "$repo_root/graph_scorer" \
  "$repo_root/graph_scorer/scripts" \
  >"$learner_site/c3_explore_repo.pth"
echo "Wrote $learner_site/c3_explore_repo.pth"

"$conda_cmd" run -n "$learner_name" python -c \
  "import jax, numpy, elements, portal, dreamerv3, embodied; assert jax.__version__ == '0.4.33'; assert numpy.__version__ == '1.26.4'; print('learner:', jax.__version__, numpy.__version__, jax.devices())"

HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet \
  "$conda_cmd" run -n "$worker_name" python -c \
  "import habitat_sim, numpy, torch, graph_scorer; assert numpy.__version__ == '1.26.4'; assert torch.__version__.startswith('2.1.2'); print('worker:', habitat_sim.__file__, numpy.__version__, torch.__version__)"

cat <<EOF
Created $learner_name and $worker_name.

Activate the learner:
  $conda_cmd activate $learner_name

Use this worker executable in training commands:
  $repo_root/deploy/dreamer/habitat_python_conda.sh
EOF
