#!/usr/bin/env bash

# If invoked as `sh run_csdi.sh`, restart explicitly with Bash.
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

CONDA_ROOT="${CONDA_ROOT:-/opt/conda}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    echo "错误：未找到 Conda 初始化脚本：${CONDA_ROOT}/etc/profile.d/conda.sh" >&2
    echo "如果 Conda 不在 /opt/conda，请设置 CONDA_ROOT 后重试。" >&2
    exit 1
fi

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate csdi

cd "${SCRIPT_DIR}"
python -u run_csdi-auto-3.py "$@"