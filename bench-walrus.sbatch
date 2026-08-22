#!/bin/bash
#SBATCH --job-name=bench-walrus
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH --mail-user=mnov0010@student.monash.edu
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL

set -euo pipefail

# Times the frozen Walrus forward pass on synthetic random data. Reads nothing
# beyond the cached checkpoint/config; fields are random and Walrus has no
# data-dependent control flow.

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
DEMO_DIR="${REPO_ROOT}/demo_notebooks"
CHECKPOINT_DIR="${DEMO_DIR}/checkpoints"
CONFIG_DIR="${DEMO_DIR}/configs"

cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/venv/bin/activate" ]]; then
    source "${REPO_ROOT}/venv/bin/activate"
elif command -v micromamba >/dev/null 2>&1; then
    eval "$(micromamba shell hook -s bash)"
    micromamba activate walrus
else
    echo "No Python environment found. Expected ${REPO_ROOT}/venv or micromamba env 'walrus'." >&2
    exit 1
fi

pip install -q -e "${REPO_ROOT}"

nvidia-smi || true

mkdir -p "${CHECKPOINT_DIR}" "${CONFIG_DIR}"

CONFIG_PATH="${CONFIG_DIR}/extended_config.yaml"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/walrus.pt"

if [[ ! -f "${CONFIG_PATH}" ]]; then
    wget -q --show-progress \
        https://huggingface.co/polymathic-ai/walrus/resolve/main/extended_config.yaml \
        -O "${CONFIG_PATH}"
fi

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    wget -q --show-progress \
        https://huggingface.co/polymathic-ai/walrus/resolve/main/walrus.pt \
        -O "${CHECKPOINT_PATH}"
fi

python "${DEMO_DIR}/bench_timing.py" \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --config-dir "${CONFIG_DIR}" \
    --resolution 32 \
    --t-in 2 \
    --t-out 1 \
    --warmup 3 \
    --n-runs 10
