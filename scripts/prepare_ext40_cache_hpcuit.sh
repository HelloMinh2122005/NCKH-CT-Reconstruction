#!/bin/bash
# ==============================================================================
# DỰNG SPLIT SYMLINK & SINH CACHE TEST MỞ RỘNG 40 BỆNH NHÂN (AAPM_EXT: 90° & 120°)
# Profile: hpc-uit, Partition: small (gpu:1g.18gb:1, 4 CPU, 8GB RAM, Time: 04:00:00).
# Đầu ra:
#   - /datastore/doanhbc/minhdphan/datasets/aapm_ext/split/test/<PID>/full_3mm/*.IMA
#   - /datastore/doanhbc/minhdphan/datasets/aapm_ext/limited_angle/test/ (5,935 lát ở 90° & 120°)
# ==============================================================================
#SBATCH --job-name=prepare_ext40_cache_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/prepare_ext40_cache_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/prepare_ext40_cache_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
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
mkdir -p "$REPO/scripts/output-hpc-uit/prepare_ext40_cache_hpcuit/log"

echo "=== HPC-UIT PREPARE EXT40 CACHE: 40 BỆNH NHÂN (5,935 LÁT, 90° & 120°) ==="
echo "[INFO] start at $(date)"
echo "[INFO] hostname=$(hostname)"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

# Ghi lại cấu hình GPU MIG được cấp phát
nvidia-smi

# Nạp module CUDA toolkit nếu khả dụng trên node tính toán HPC-UIT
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

RAW_DIR="${RAW_DIR:-$DATASETS/aapm_ext/raw}"
SPLIT_DIR="${SPLIT_DIR:-$DATASETS/aapm_ext/split}"
CACHE_DIR="${CACHE_DIR:-$DATASETS/aapm_ext/limited_angle}"

if [ ! -d "$RAW_DIR" ]; then
    echo "[ERROR] Thiếu thư mục raw 40 bệnh nhân tại $RAW_DIR (NO fallback)." >&2
    exit 1
fi

# Danh sách 40 bệnh nhân kiểm thử mở rộng đóng băng theo patients-new-40.csv (5,935 lát)
TEST_PATIENTS=(
    "L181" "L183" "L185" "L186" "L187" "L188" "L193" "L196" "L203" "L209"
    "L210" "L212" "L213" "L216" "L218" "L219" "L220" "L221" "L228" "L229"
    "L231" "L232" "L234" "L235" "L237" "L238" "L241" "L244" "L248" "L250"
    "L251" "L257" "L260" "L266" "L267" "L269" "L273" "L277" "L288" "L299"
)
[ "${#TEST_PATIENTS[@]}" -eq 40 ] || { echo "[ERROR] TEST_PATIENTS phải có đúng 40 bệnh nhân, thực tế: ${#TEST_PATIENTS[@]}" >&2; exit 1; }

# 1. Dựng symlink tương đối theo thứ tự z tăng dần và kiểm tra đủ 40 BN / 5,935 lát
echo "[1/3] Dựng split symlink tương đối tại $SPLIT_DIR ..."
python -u scripts/build_aapm_ext_split.py \
    --raw_dir "$RAW_DIR" \
    --split_dir "$SPLIT_DIR" \
    --patients "${TEST_PATIENTS[@]}" \
    --cohort aapm_ext

# 2. Sinh cache tập test cho cả 90° và 120° (64 views, 512 detectors, 256x256, noise_0)
for ANGLE_DEG in 90.0 120.0; do
    echo "--------------------------------------------------------------------------------"
    echo "[2/3] Đang sinh cache test aapm_ext cho góc ${ANGLE_DEG}° (--splits test)..."
    echo "--------------------------------------------------------------------------------"
    python -u data/aapm/prepare_data_sinogram_LA.py \
        --data_dir "$SPLIT_DIR" \
        --output_dir "$CACHE_DIR" \
        --splits test \
        --angle_range_deg "$ANGLE_DEG" \
        --num_view 64 \
        --num_detectors 512 \
        --input_size 256 \
        --poisson_level 0 \
        --gaussian_level 0 \
        --test_patients "${TEST_PATIENTS[@]}"
done

# 3. Kiểm tra toàn vẹn: đúng 5,935 tệp .npy và 0 tệp rỗng 0 byte (cũng không sót .tmp hoặc < 1000 byte)
echo "[3/3] Kiểm tra toàn vẹn số tệp và kích thước cache trong $CACHE_DIR/test/ ..."
python -u - "$CACHE_DIR" <<'PYEOF'
import os
import sys
from pathlib import Path

cache_dir = Path(sys.argv[1]) / "test"
expected = 5935
target_dirs = [
    cache_dir / "gt_size_256",
    cache_dir / "limited_ang_90deg_numview_64_size_256_noise_0" / "sino",
    cache_dir / "limited_ang_90deg_numview_64_size_256_noise_0" / "fbp_u",
    cache_dir / "limited_ang_120deg_numview_64_size_256_noise_0" / "sino",
    cache_dir / "limited_ang_120deg_numview_64_size_256_noise_0" / "fbp_u",
]

for d in target_dirs:
    if not d.is_dir():
        raise SystemExit(f"[ERROR] Thiếu thư mục cache: {d}")
    npy_files = [p for p in d.iterdir() if p.is_file() and p.name.endswith(".npy")]
    tmp_files = [p for p in d.iterdir() if p.name.endswith(".tmp")]
    zero_byte = [p for p in npy_files if p.stat().st_size == 0]
    undersized = [p for p in npy_files if p.stat().st_size < 1000]
    if len(npy_files) != expected or zero_byte or undersized or tmp_files:
        raise SystemExit(
            f"[ERROR] Kiểm tra cache thất bại tại {d}: "
            f"npy={len(npy_files)} (kỳ vọng {expected}), zero_byte={len(zero_byte)}, "
            f"undersized(<1000B)={len(undersized)}, tmp={len(tmp_files)}"
        )
    print(f"[OK] {d}: {len(npy_files)} tệp .npy hợp lệ, 0 tệp 0-byte")
PYEOF

echo "[INFO] Hoàn tất prepare_ext40_cache_hpcuit lúc $(date)"
