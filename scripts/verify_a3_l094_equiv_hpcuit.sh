#!/bin/bash
# ==============================================================================
# CỔNG KIỂM TRA TƯƠNG ĐƯƠNG A3 TRÊN BỆNH NHÂN L094 (HPC-UIT, PARTITION SMALL)
# Chạy L094 qua đường xử lý mới (build_aapm_ext_split + prepare_data_sinogram_LA --splits test)
# vào thư mục tạm /datastore/doanhbc/minhdphan/datasets/aapm_ext_a3_tmp/ và đối chiếu
# gt, sino, fbp_u (90° & 120°) theo SOPInstanceUID với cache cũ của L094 (136 lát).
# ==============================================================================
#SBATCH --job-name=verify_a3_l094_equiv_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/verify_a3_l094_equiv_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/verify_a3_l094_equiv_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1g.18gb:1

set -euo pipefail

# Hàm dọn dẹp và ghi nhận mã thoát khi kết thúc job
cleanup() {
    local rc=$?
    echo "[INFO] cleanup rc=$rc at $(date)"
}
trap cleanup EXIT

REPO=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction
ENV_DIR=/datastore/doanhbc/minhdphan/envs/longnet
DATASETS=/datastore/doanhbc/minhdphan/datasets

# Tạo sẵn thư mục log trước khi chạy
mkdir -p "$REPO/scripts/output-hpc-uit/verify_a3_l094_equiv_hpcuit/log"

echo "=== HPC-UIT A3 EQUIVALENCE GATE: L094 (90° & 120°) ==="
echo "[INFO] start at $(date)"
echo "[INFO] hostname=$(hostname)"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

# Ghi lại cấu hình GPU MIG được cấp phát
nvidia-smi

# Nạp CUDA toolkit nếu khả dụng trên node tính toán HPC-UIT
if command -v module &> /dev/null; then
    module load cuda12.9/toolkit/12.9.1 2>/dev/null || true
elif [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load cuda12.9/toolkit/12.9.1 2>/dev/null || true
fi

# Kích hoạt môi trường Python trong /datastore (tránh vượt hạn ngạch 10 GB của $HOME)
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
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$TRITON_CACHE_DIR"

TMP_A3_DIR="${TMP_A3_DIR:-$DATASETS/aapm_ext_a3_tmp}"
RAW_L094_DIR="${RAW_L094_DIR:-$TMP_A3_DIR/raw}"
OLD_CACHE_DIR="${OLD_CACHE_DIR:-$DATASETS/aapm/limited_angle}"
OLD_SPLIT_DIR="${OLD_SPLIT_DIR:-$DATASETS/aapm/split}"

if [ ! -d "$RAW_L094_DIR/L094" ]; then
    echo "[ERROR] Thiếu ảnh DICOM L094 tại $RAW_L094_DIR/L094 (NO fallback)." >&2
    exit 1
fi
if [ ! -d "$OLD_CACHE_DIR/test" ]; then
    echo "[ERROR] Thiếu cache cũ tại $OLD_CACHE_DIR/test (NO fallback)." >&2
    exit 1
fi

python -u scripts/verify_a3_l094_equiv.py \
    --raw_dir "$RAW_L094_DIR" \
    --tmp_work_dir "$TMP_A3_DIR" \
    --old_cache_dir "$OLD_CACHE_DIR" \
    --old_split_dir "$OLD_SPLIT_DIR" \
    --old_raw_dir "$RAW_L094_DIR" \
    --patient_id L094 \
    --expected_slices 136 \
    --angles 90.0 120.0 \
    --num_view 64 \
    --num_detectors 512 \
    --input_size 256 \
    --rel_tol 1e-5

echo "[INFO] A3 equivalence gate finished at $(date)"
