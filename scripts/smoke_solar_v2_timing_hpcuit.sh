#!/bin/bash
# ==============================================================================
# SMOKE THỜI GIAN SOLAR_DualMamba v2 (200 BƯỚC) TRÊN HPC-UIT (MIG)
# Run 20261130-solar-rootcause, proposal §4 (12-02) và §7: đo phút/epoch THỰC TẾ trước khi nộp job dài.
# Chạy tuần tự 4 cấu hình trên CÙNG một node, LA-90°, 200 bước huấn luyện + 8 lát val mỗi cấu hình:
#   P        = v2-P  (K=14 untied, scan cuda, sino-target consistent/rel, val gt_minmax, guard)
#   F        = v2-F  (K=8 untied, các công tắc khác như P)
#   V1_PY    = v1 đầy đủ, scan python (mặc định v1, đối chứng thời gian)
#   V1_CUDA  = v1 đầy đủ, scan cuda (T3 của spec-v2-fastscan: đo chi phí quét S thật)
# Mỗi cấu hình in dòng "[TIMING] ..." (s_per_it, proj_min_per_epoch với 8218 bước/epoch, nonfinite_steps,
# loss_sino_step0 = kiểm tra S5, peak_vram_mb). Quyết định (proposal §3, §7):
#   dự phóng > 55 giờ cho bất kỳ cấu hình nào => chuyển v2-P sang --cg_iters 3 (nếu T-F3e cho phép), hoặc chỉ chạy v2-F.
# Partition normal (gpu:2g.35gb:1) vì mô hình chi phí đo trên MIG 2g.35gb; slice nhỏ hơn cho số thời gian không so sánh được.
# Walltime 01:00:00: mỗi cấu hình khoảng 3-6 phút (khởi động + 200 bước + 8 lát val), tổng dự kiến ~20 phút.
# ==============================================================================
#SBATCH --job-name=smoke_solar_v2_timing_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/smoke_solar_v2_timing_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/smoke_solar_v2_timing_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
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

# Đảm bảo thư mục log tồn tại trước khi Slurm ghi nhận
mkdir -p "$REPO/scripts/output-hpc-uit/smoke_solar_v2_timing_hpcuit/log"

echo "=== HPC-UIT SMOKE THỜI GIAN: SOLAR_DualMamba v2 (200 bước) ==="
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

# Kiểm tra trước: nhân CUDA selective_scan phải import được, nếu không dừng ngay (KHÔNG fallback âm thầm về Python)
python -c "from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print('[INFO] selective_scan_fn OK')" \
    || { echo "[ERROR] không import được mamba_ssm.selective_scan_fn. Dừng (NO fallback)." >&2; exit 1; }

ANGLE_DEG="90.0"
JOB_TAG="${SLURM_JOB_ID:-local}"
# Thư mục checkpoint/log của smoke nằm RIÊNG, gắn mã job, không trùng bất kỳ thư mục huấn luyện nào
SMOKE_ROOT="$REPO/saved_models_55p/_smoke_v2_timing_${JOB_TAG}"
mkdir -p "$SMOKE_ROOT"

VAL_PATIENTS=("L110")
# Smoke chỉ cần một tập con bệnh nhân train (200 bước đầu): dùng 4 bệnh nhân đầu của danh sách 55 BN đóng băng
# và --allow_custom_split để bỏ qua kiểm tra số lát 8218 (smoke có chủ đích; cache của 4 BN này nằm trong 55 BN)
TRAIN_PATIENTS=("L004" "L006" "L012" "L014")

# Hàm chạy một cấu hình: $1 = tên cấu hình, các đối số còn lại = công tắc riêng của cấu hình
run_variant() {
    local NAME="$1"; shift
    echo "================================================================================"
    echo "[SMOKE] cấu hình ${NAME}"
    echo "================================================================================"
    # Lỗi của một cấu hình không dừng các cấu hình còn lại; mã thoát được ghi lại ở cuối
    if python -u baselines/SOLAR_DualMamba/train_solar_dualmamba_la.py \
        --dataset_type aapm \
        --dicom_dir "$DATASETS/aapm/split/" \
        --dataset_dir "$DATASETS/aapm/limited_angle/" \
        --output_dir "$SMOKE_ROOT/${NAME}" \
        --log_dir "$SMOKE_ROOT/${NAME}_logs" \
        --angle_range_deg "$ANGLE_DEG" \
        --num_view 64 \
        --num_detectors 512 \
        --input_size 256 \
        --feature_dim 48 \
        --window_size 8 \
        --sino_loss_weight 0.1 \
        --poisson_level 0 \
        --gaussian_level 0 \
        --batch_size 1 \
        --cg_iters 4 \
        --max_epochs 1 \
        --limit_train_batches 200 \
        --limit_val_batches 8 \
        --lr 1e-4 \
        --final_lr 1e-5 \
        --seed 42 \
        --val_patients "${VAL_PATIENTS[@]}" \
        --train_patients "${TRAIN_PATIENTS[@]}" \
        --allow_custom_split \
        --num_workers 4 \
        --use_precomputed \
        --timing_report true \
        "$@"; then
        echo "[SMOKE] cấu hình ${NAME}: OK"
    else
        echo "[SMOKE] cấu hình ${NAME}: LỖI (xem traceback phía trên)" >&2
        FAILED=$((FAILED + 1))
    fi
}

FAILED=0
# Cấu hình v2 đầy đủ theo proposal §3 (khác nhau ở K)
V2_FLAGS=(--untie_regularizer true --scan_impl cuda --sino_target consistent --sino_loss_norm rel
          --val_metric_range gt_minmax --cg_curv_guard true --cg_guard_eta 0.5 --no_wd_on_scalars false)
run_variant P        --n_iterations 14 "${V2_FLAGS[@]}"
run_variant F        --n_iterations 8  "${V2_FLAGS[@]}"
# Đối chứng v1 đầy đủ (mọi công tắc mặc định) với hai bộ quét, cùng node: T3 của spec-v2-fastscan
run_variant V1_PY    --n_iterations 8
run_variant V1_CUDA  --n_iterations 8 --scan_impl cuda

echo "[INFO] Số cấu hình lỗi: $FAILED"
echo "[INFO] Gom các dòng [TIMING]:"
grep -h "\[TIMING\]\|Peak VRAM\|Tổng số tham số" "scripts/output-hpc-uit/smoke_solar_v2_timing_hpcuit/log/${JOB_TAG}.out" 2>/dev/null || true
[ "$FAILED" -eq 0 ] || exit 1
echo "[INFO] SMOKE thời gian SOLAR v2 hoàn tất lúc $(date)"
