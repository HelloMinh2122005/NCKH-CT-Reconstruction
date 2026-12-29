#!/usr/bin/env bash
# LA-CT Web trên Linux: ./scripts/lact.sh setup | check | start [--public] | stop | status | smoke [--base-url URL]
# Tệp chưa có quyền thực thi thì gọi: bash scripts/lact.sh <lệnh>
set -euo pipefail
export PYTHONUTF8=1
app="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="$app/.venv/bin/python"
cmd="${1:-help}"
shift || true

case "$cmd" in
  setup)
    # Môi trường riêng, không dùng chung với kltn/demo/.venv
    [[ -x "$py" ]] || python3.12 -m venv "$app/.venv"
    "$py" -m pip --version >/dev/null 2>&1 || "$py" -m ensurepip --upgrade
    "$py" -m pip install --quiet "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128
    "$py" -m pip install --quiet -r "$app/requirements-web.txt" -r "$app/requirements-worker.txt" -r "$app/requirements-dev.txt"
    # ASTRA và ODL khai báo phụ thuộc quá rộng nên cài riêng, không kéo theo gói khác
    "$py" -m pip install --quiet --no-deps "astra-toolbox==2.3.0" "odl==0.8.3"
    exec "$py" "$app/scripts/lact.py" prepare "$@"
    ;;
  check | start | stop | status) exec "$py" "$app/scripts/lact.py" "$cmd" "$@" ;;
  smoke)
    "$py" "$app/scripts/fetch_demo_dicom.py"
    exec "$py" "$app/scripts/smoke.py" "$@"
    ;;
  *) sed -n 2p "${BASH_SOURCE[0]}"; exit 1 ;;
esac
