#!/bin/bash
# ==============================================================================
# ĐÁNH GIÁ TEST CHÍNH THỨC MỘT LẦN DUY NHẤT CHO SOLAR v2 (VÀ TÙY CHỌN LEARN-90 RERUN)
# Run 20261130-solar-rootcause, proposal solar-v2-proposal.md §5 (Single test run):
#   Chạy trên 4 bệnh nhân test đóng băng (L058, L064, L094, L107 = 757 lát) theo metrics-decision.md.
#   Tham số hóa:
#     SOLAR_VARIANT       = v2F (mặc định, đã chốt sau gate-selection.md) hoặc v2P
#     [Cập nhật 2026-12-04, V2.9: đã đổi mặc định sang v2F; giữ nguyên dòng chú thích trước V2.9 bên dưới để tuân thủ bảo toàn chú thích]
#     SOLAR_VARIANT       = v2P (mặc định) hoặc v2F (cấu hình đã chốt sau gate-selection.md)
#     INCLUDE_LEARN_RERUN = 1 (mặc định: kèm đánh giá saved_models_55p/LEARN_90_rerun tại 90°), hoặc 0 để bỏ qua
#     SCAN_IMPL           = để trống mặc định (dùng hparams trong checkpoint), hoặc đặt python/cuda để ghi đè
#   Ghi vào CSV RIÊNG: reports/hpc-uit-55p/solar_v2_test_per_slice_results.csv (không bao giờ ghi đè CSV v1).
#   [2026-12-05 SSIM-FP64-FIX] Mặc định gắn hậu tố CSV_SUFFIX=_ssimfp64 -> solar_v2_test_per_slice_results_ssimfp64.csv để bảo toàn bản CSV TF32 cũ.
# Partition normal (gpu:2g.35gb:1, 8 CPU, 16GB RAM, Time: 02:00:00).
# ==============================================================================
#SBATCH --job-name=test_solar_v2_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_solar_v2_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_solar_v2_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:2g.35gb:1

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

mkdir -p "$REPO/scripts/output-hpc-uit/test_solar_v2_hpcuit/log"
mkdir -p "$REPO/reports/hpc-uit-55p"

echo "=== HPC-UIT SINGLE-RUN TEST: SOLAR_DualMamba v2 ==="
echo "[INFO] start at $(date)"
echo "[INFO] hostname=$(hostname)"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

nvidia-smi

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

# [Cập nhật 2026-12-04, V2.9] Đổi mặc định từ v2P sang v2F theo gate-selection.md để lệnh sbatch trần chạy đúng cấu hình đã chốt
SOLAR_VARIANT="${SOLAR_VARIANT:-${1:-v2F}}"
case "$SOLAR_VARIANT" in
    v2P|v2F) ;;
    *)
        echo "[ERROR] SOLAR_VARIANT không hợp lệ: '$SOLAR_VARIANT' (chỉ chấp nhận 'v2P' hoặc 'v2F')." >&2
        exit 1
        ;;
esac
INCLUDE_LEARN_RERUN="${INCLUDE_LEARN_RERUN:-1}"
SCAN_IMPL_ARGS=()
if [ -n "${SCAN_IMPL:-}" ]; then
    SCAN_IMPL_ARGS=(--scan_impl "$SCAN_IMPL")
fi

# 4 bệnh nhân kiểm thử độc lập đóng băng theo split.md (757 lát cắt)
TEST_PATIENTS=("L058" "L064" "L094" "L107")
# [2026-12-05 SSIM-FP64-FIX] Gắn hậu tố mặc định _ssimfp64; chỉ xóa tệp đích khi CSV_SUFFIX khác rỗng (không xóa CSV gốc cũ)
CSV_SUFFIX="${CSV_SUFFIX:-_ssimfp64}"
CSV_OUTPUT="$REPO/reports/hpc-uit-55p/solar_v2_test_per_slice_results${CSV_SUFFIX}.csv"
if [ -n "$CSV_SUFFIX" ]; then
    rm -f "$CSV_OUTPUT"
fi

echo "[INFO] SOLAR_VARIANT: $SOLAR_VARIANT | INCLUDE_LEARN_RERUN: $INCLUDE_LEARN_RERUN"
echo "[INFO] Danh sách test patients: ${TEST_PATIENTS[*]}"
echo "[INFO] Tệp CSV kết quả per-slice: $CSV_OUTPUT"

# 1. Đánh giá biến thể SOLAR v2 đã chốt cho cả hai góc 90° và 120°
for ANGLE in 90 120; do
    CKPT_DIR="$REPO/saved_models_55p/SOLAR_DualMamba_${SOLAR_VARIANT}_${ANGLE}"
    METHOD_NAME="SOLAR_DualMamba_${SOLAR_VARIANT}"
    echo "================================================================================"
    echo "🎯 ĐÁNH GIÁ TEST: ${METHOD_NAME} LA-${ANGLE}° (64 views)"
    echo "================================================================================"
    if [ ! -d "$CKPT_DIR" ] || [ "$(find "$CKPT_DIR" -name "*.ckpt" 2>/dev/null | wc -l)" -eq 0 ]; then
        echo "[ERROR] Thiếu thư mục hoặc tệp checkpoint tại $CKPT_DIR (NO fallback)." >&2
        exit 1
    fi

    python -u baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py \
        --ckpt_path "$CKPT_DIR" \
        --dataset_type aapm \
        --dicom_dir "$DATASETS/aapm/split/" \
        --cache_dir "$DATASETS/aapm/limited_angle/" \
        --angle_range_deg "${ANGLE}.0" \
        --num_view 64 \
        --num_detectors 512 \
        --input_size 256 \
        --poisson_level 0 \
        --gaussian_level 0 \
        --batch_size 1 \
        --num_workers 4 \
        --test_patients "${TEST_PATIENTS[@]}" \
        --output_csv "$CSV_OUTPUT" \
        --job_id "${SLURM_JOB_ID:-local}" \
        --method "$METHOD_NAME" \
        "${SCAN_IMPL_ARGS[@]}"
done

# 2. Đánh giá kèm LEARN_90_rerun (90°) nếu được bật
if [ "$INCLUDE_LEARN_RERUN" = "1" ]; then
    LEARN_CKPT_DIR="$REPO/saved_models_55p/LEARN_90_rerun"
    echo "================================================================================"
    echo "🎯 ĐÁNH GIÁ TEST: LEARN_90_rerun LA-90° (64 views)"
    echo "================================================================================"
    if [ ! -d "$LEARN_CKPT_DIR" ] || [ "$(find "$LEARN_CKPT_DIR" -name "*.ckpt" 2>/dev/null | wc -l)" -eq 0 ]; then
        echo "[ERROR] INCLUDE_LEARN_RERUN=1 nhưng thiếu checkpoint tại $LEARN_CKPT_DIR (NO fallback)." >&2
        exit 1
    fi

    python -u baselines/LEARN/test_learn_la.py \
        --ckpt_path "$LEARN_CKPT_DIR" \
        --dataset_type aapm \
        --dicom_dir "$DATASETS/aapm/split/" \
        --cache_dir "$DATASETS/aapm/limited_angle/" \
        --angle_range_deg 90.0 \
        --num_view 64 \
        --num_detectors 512 \
        --input_size 256 \
        --poisson_level 0 \
        --gaussian_level 0 \
        --batch_size 1 \
        --num_workers 4 \
        --test_patients "${TEST_PATIENTS[@]}" \
        --output_csv "$CSV_OUTPUT" \
        --job_id "${SLURM_JOB_ID:-local}" \
        --method "LEARN_90_rerun"
fi

echo "[INFO] TEST SOLAR v2 hoàn tất lúc $(date)"
