#!/bin/bash
# ==============================================================================
# SCRIPT KẾT XUẤT HÌNH ẢNH ĐỊNH TÍNH T4.5 TRÊN CỤM HPC-UIT (MIG)
# Đề tài: Tái tạo ảnh cắt lớp CT góc giới hạn (Limited-Angle CT Reconstruction)
# Kịch bản: scripts/render_t4_qualitative_hpcuit.sh
# Mục tiêu: Kết xuất 4 lát cắt đại diện (tự chọn theo trung vị SOLAR v2-F ở 90° từ
#   solar_v2_test_per_slice_results.csv hoặc ghi đè bằng --targets) cho cả 90° và 120°
#   trên 7 cột: GT, FBP, DuDoTrans, LEARN, RegFormer, SOLAR v1, SOLAR v2-F.
# Profile: hpc-uit, Partition: small (gpu:1g.18gb:1, 4 CPU, 16GB RAM, Time: 00:20:00)
# ==============================================================================
#SBATCH --job-name=render_t4_qualitative_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/render_t4_qualitative_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/render_t4_qualitative_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1g.18gb:1

set -euo pipefail

# Hàm ghi nhận trạng thái dọn dẹp khi kết thúc job
cleanup() {
    local rc=$?
    echo "[INFO] cleanup rc=$rc at $(date)"
}
trap cleanup EXIT

# Đường dẫn không gian làm việc cô lập trên cụm HPC-UIT (cluster.json)
REPO=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction
ENV_DIR=/datastore/doanhbc/minhdphan/envs/longnet
DATASETS=/datastore/doanhbc/minhdphan/datasets

# Tạo thư mục log và thư mục đầu ra trước khi chạy
mkdir -p "$REPO/scripts/output-hpc-uit/render_t4_qualitative_hpcuit/log"
mkdir -p "$REPO/reports/hpc-uit-55p/figures_t4"

echo "=== HPC-UIT T4.5: QUALITATIVE FIGURE RENDERING ==="
echo "[INFO] Start at: $(date)"
echo "[INFO] Hostname: $(hostname)"
echo "[INFO] SLURM_JOB_ID: ${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION: ${SLURM_JOB_PARTITION:-small}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

# Ghi lại cấu hình GPU MIG được cấp phát
nvidia-smi

# Kích hoạt môi trường Python trên /datastore (tránh tràn hạn ngạch 10GB của $HOME)
set +u
source "$ENV_DIR/bin/activate"
set -u

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Chuyển hướng toàn bộ cache (kể cả Matplotlib) về /datastore để bảo vệ quota $HOME
export XDG_CACHE_HOME=/datastore/doanhbc/minhdphan/cache
export PIP_CACHE_DIR=$XDG_CACHE_HOME/pip
export TORCH_HOME=$XDG_CACHE_HOME/torch
export HF_HOME=$XDG_CACHE_HOME/hf
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export MPLCONFIGDIR=$XDG_CACHE_HOME/matplotlib
mkdir -p "$MPLCONFIGDIR"

# Chạy trình kết xuất T4.5 (nếu sbatch trần không tham số sẽ tự chọn 4 lát median từ solar_v2_test_per_slice_results.csv)
python -u scripts/render_t4_qualitative_hpcuit.py \
    --metrics_csv "$REPO/reports/hpc-uit-55p/solar_v2_test_per_slice_results.csv" \
    --dicom_dir "$DATASETS/aapm/split/" \
    --cache_dir "$DATASETS/aapm/limited_angle/" \
    --ckpt_root "$REPO/saved_models_55p" \
    --output_dir "$REPO/reports/hpc-uit-55p/figures_t4" \
    --angles 90 120 \
    --job_id "${SLURM_JOB_ID:-local}" \
    "$@"

echo "[INFO] T4.5 qualitative rendering completed at $(date)"
