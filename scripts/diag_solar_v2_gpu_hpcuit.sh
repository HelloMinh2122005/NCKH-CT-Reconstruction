#!/bin/bash
# ==============================================================================
# CHẨN ĐOÁN GPU CHO SOLAR_DualMamba v2 TRÊN HPC-UIT (MIG)
# Run 20261130-solar-rootcause, spec-v2-diag.md và spec-v2-fastscan.md §6 (T1, T2).
# Gồm (không huấn luyện, không đổi mô hình):
#   1. Test đơn vị trên GPU: tests/test_solar_v2_switches.py (T1: nhân CUDA selective_scan khớp vòng lặp Python),
#      tests/test_diag_fbp_normal_operator.py, và tests/test_solar_v2_scripts.py (ưu tiên pytest, dự phòng unittest)
#   2. T-F3a/b/c: bất đối xứng, thương Rayleigh, trị riêng cực trị của M = FBP∘A (astra_cuda), cung 90° và 120°
#   3. T-F3e, T-D1: dùng checkpoint v1 tốt nhất theo val (saved_models_55p/SOLAR_DualMamba_{90,120}), 8 lát val L110
#   4. T-F2b: sai lệch toán tử eps = ||y - A(x_gt)||/||A(x_gt)|| trên 32 lát train + 8 lát val
#   5. T-FS1 (mức khối) và T-FS2 (mức mô hình, 4 lát val): bộ quét CUDA so với Python (chỉ cung 90°)
# Kết quả JSON ghi cùng thư mục log: scripts/output-hpc-uit/diag_solar_v2_gpu_hpcuit/log/diag_gpu_<góc>_<jobid>.json
# Partition small (gpu:1g.18gb:1): chẩn đoán chỉ cần vài GB VRAM (v1 đỉnh 5.3 GB, hpc-uit:90890); walltime tối đa 30 phút.
# Quyết định gắn với kết quả (đã đăng ký trước, spec-v2-diag §7): --cg_iters 3, bộ chặn độ cong, cách mô tả SPD trong luận văn.
# ==============================================================================
#SBATCH --job-name=diag_solar_v2_gpu_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/diag_solar_v2_gpu_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/diag_solar_v2_gpu_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1g.18gb:1

set -euo pipefail

# Hàm dọn dẹp tài nguyên khi kết thúc job hoặc bị ngắt đột ngột
cleanup() {
    local rc=$?
    echo "[INFO] cleanup rc=$rc at $(date)"
}
trap cleanup EXIT

REPO=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction
ENV_DIR=/datastore/doanhbc/minhdphan/envs/longnet
DATASETS=/datastore/doanhbc/minhdphan/datasets
LOGDIR="$REPO/scripts/output-hpc-uit/diag_solar_v2_gpu_hpcuit/log"

# Đảm bảo thư mục log tồn tại trước khi Slurm ghi nhận
mkdir -p "$LOGDIR"

echo "=== HPC-UIT DIAG GPU: SOLAR_DualMamba v2 ==="
echo "[INFO] start at $(date)"
echo "[INFO] hostname=$(hostname)"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

# Ghi lại cấu hình GPU MIG được cấp phát
nvidia-smi

# Kích hoạt môi trường Python trên /datastore (tránh tràn quota 10GB của $HOME)
set +u
source "$ENV_DIR/bin/activate"
set -u

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Chuyển hướng toàn bộ cache về /datastore
export XDG_CACHE_HOME=/datastore/doanhbc/minhdphan/cache
export PIP_CACHE_DIR=$XDG_CACHE_HOME/pip
export TORCH_HOME=$XDG_CACHE_HOME/torch
export HF_HOME=$XDG_CACHE_HOME/hf
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton

# Các lệnh dưới đây độc lập: một lệnh lỗi không được chặn các lệnh còn lại; mã thoát được gom ở cuối
RC_TOTAL=0
JOB_TAG="${SLURM_JOB_ID:-local}"

# ---- 1. Test đơn vị trên GPU (ưu tiên pytest trong envs/longnet; dự phòng unittest nếu env offline thiếu pytest) ----
TEST_TARGETS=(
    tests/test_solar_v2_switches.py
    tests/test_diag_fbp_normal_operator.py
    tests/test_solar_v2_scripts.py
)
if python -c "import pytest" >/dev/null 2>&1; then
    echo "[DIAG] (1/3) runner=pytest: ${TEST_TARGETS[*]}"
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -u -m pytest -v "${TEST_TARGETS[@]}" \
        || { echo "[ERROR] pytest lỗi" >&2; RC_TOTAL=1; }
else
    echo "[DIAG] (1/3) runner=unittest (pytest không có trong envs/longnet): ${TEST_TARGETS[*]}"
    python -u -m unittest "${TEST_TARGETS[@]}" -v \
        || { echo "[ERROR] unittest lỗi" >&2; RC_TOTAL=1; }
fi

# ---- 2. Chẩn đoán T-F3 / T-F2b / T-D1 (+ T-FS1/T-FS2 ở 90°) cho từng cung ----
for ANGLE in 90 120; do
    echo "[DIAG] (2/3) cung ${ANGLE}°"
    FASTSCAN=false
    if [ "$ANGLE" = "90" ]; then FASTSCAN=true; fi
    python -u tests/diag_fbp_normal_operator.py \
        --angle_range_deg "${ANGLE}.0" \
        --device cuda \
        --ckpt_dir "$REPO/saved_models_55p/SOLAR_DualMamba_${ANGLE}" \
        --dicom_dir "$DATASETS/aapm/split/" \
        --cache_dir "$DATASETS/aapm/limited_angle/" \
        --n_pairs 16 \
        --power_iters 100 \
        --small_grid false \
        --fastscan_check "$FASTSCAN" \
        --out_json "$LOGDIR/diag_gpu_${ANGLE}_${JOB_TAG}.json" \
        || { echo "[ERROR] diag cung ${ANGLE}° lỗi" >&2; RC_TOTAL=1; }
done

echo "[DIAG] (3/3) các tệp JSON kết quả:"
ls -la "$LOGDIR"/diag_gpu_*_"${JOB_TAG}".json 2>/dev/null || true
[ "$RC_TOTAL" -eq 0 ] || exit 1
echo "[INFO] DIAG GPU hoàn tất lúc $(date)"
