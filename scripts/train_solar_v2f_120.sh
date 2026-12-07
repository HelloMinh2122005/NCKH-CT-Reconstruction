#!/bin/bash
# ==============================================================================
# SCRIPT HUẤN LUYỆN SOLAR_DualMamba v2-F (DỰ PHÒNG) TẠI LA-120° TRÊN HPC-UIT (MIG)
# Run 20261130-solar-rootcause, proposal solar-v2-proposal.md §3 (fallback v2-F):
#   v2-F = giống v2-P nhưng K=8 (untied) + scan CUDA + sino-target nhất quán (rel) + val metric = test metric + CG guard
# Đề tài: Tái tạo ảnh cắt lớp CT góc giới hạn (Limited-Angle CT Reconstruction)
# Tác giả: MinhPD - VNU-HCM UIT
# Partition normal (gpu:2g.35gb:1, 8 CPU, 16GB RAM); E = 30 epoch, seed 42, batch 1
# Chi phí dự kiến (suy ra từ mô hình chi phí RC §6, CHƯA đo): ~55 phút/epoch, ~27 giờ; walltime 40:00:00 (<= 72 giờ/job)
# Kết quả smoke thời gian (smoke_solar_v2_timing_hpcuit.sh) phải được đối chiếu trước khi nộp job này.
# ==============================================================================
#SBATCH --job-name=train_solar_v2f_120
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/train_solar_v2f_120/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/train_solar_v2f_120/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=40:00:00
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
mkdir -p "$REPO/scripts/output-hpc-uit/train_solar_v2f_120/log"

echo "=== HPC-UIT TRAINING: SOLAR_DualMamba v2-F (LA-120°) ==="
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

# ================= CẤU HÌNH v2-F (đã đăng ký trước trong proposal §3) =================
ANGLE="120"
ANGLE_DEG="${ANGLE}.0"
# E = 30 (T1.5); có thể ghi đè bằng biến môi trường MAX_EPOCHS nhưng mặc định đã là 30
MAX_EPOCHS="${MAX_EPOCHS:-30}"
N_ITER=8
# Phương án dự phòng đã đăng ký (proposal §3): SCAN_IMPL=python CHỈ khi T1/T2 của fastscan thất bại (≈78 phút/epoch);
# mặc định là cấu hình chính (cuda, 4)
SCAN_IMPL="${SCAN_IMPL:-cuda}"
CG_ITERS="${CG_ITERS:-4}"
# [2026-12-07 B1] Tham số hóa hạt giống ngẫu nhiên (mặc định 42; chỉ cho phép 42, 43, 44)
SEED="${SEED:-42}"
case "$SEED" in
    42|43|44) ;;
    *)
        echo "[ERROR] Giá trị SEED='$SEED' không hợp lệ (chỉ chấp nhận 42, 43 hoặc 44)." >&2
        exit 1
        ;;
esac
echo "[INFO] Cấu hình góc quét: ${ANGLE_DEG}° (Views: 64)"
echo "[INFO] MAX_EPOCHS: $MAX_EPOCHS | N_ITER: $N_ITER | CG_ITERS: $CG_ITERS | SCAN_IMPL: $SCAN_IMPL | SEED: $SEED"

# Kiểm tra trước: nhân CUDA selective_scan phải import được, nếu không dừng ngay (KHÔNG fallback âm thầm về Python)
if [ "$SCAN_IMPL" = "cuda" ]; then
    python -c "from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print('[INFO] selective_scan_fn OK')" \
        || { echo "[ERROR] SCAN_IMPL=cuda nhưng không import được mamba_ssm.selective_scan_fn. Dừng (NO fallback)." >&2; exit 1; }
fi

# Thư mục checkpoint RIÊNG của v2-F: không bao giờ trùng thư mục v1 (saved_models_55p/SOLAR_DualMamba_${ANGLE})
OUTPUT_DIR="$REPO/saved_models_55p/SOLAR_DualMamba_v2F_${ANGLE}"
LOG_DIR="$REPO/lightning_logs/SOLAR_DualMamba_v2F_${ANGLE}"
# [2026-12-07 B1] Khi SEED != 42 (43 hoặc 44), gắn hậu tố _seed${SEED} để cô lập checkpoint và log
if [ "$SEED" != "42" ]; then
    OUTPUT_DIR="${OUTPUT_DIR}_seed${SEED}"
    LOG_DIR="${LOG_DIR}_seed${SEED}"
fi
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# ================= PHÂN CHIA BỆNH NHÂN (SPLIT.MD) =================
# Tập kiểm định cố định: L110 (1 bệnh nhân, 133 lát cắt)
VAL_PATIENTS=("L110")
# Tập kiểm thử độc lập: L058, L064, L094, L107 (4 bệnh nhân, 757 lát cắt) - KHÔNG dùng trong job huấn luyện
TEST_PATIENTS=("L058" "L064" "L094" "L107")

# Danh sách 55 bệnh nhân tập train đóng băng theo experiments/split.md (giống hệt script v1)
TRAIN_PATIENTS=(
    "L004" "L006" "L012" "L014" "L019" "L024" "L027" "L030" "L033" "L035"
    "L036" "L043" "L044" "L045" "L048" "L049" "L056" "L057" "L071" "L072"
    "L075" "L077" "L079" "L081" "L082" "L111" "L113" "L114" "L116" "L121"
    "L123" "L125" "L127" "L129" "L131" "L133" "L134" "L136" "L138" "L143"
    "L144" "L145" "L147" "L148" "L150" "L154" "L160" "L163" "L166" "L170"
    "L171" "L172" "L175" "L178" "L179"
)
[ "${#TRAIN_PATIENTS[@]}" -eq 55 ] || { echo "[ERROR] TRAIN_PATIENTS phải có đúng 55 bệnh nhân, thực tế: ${#TRAIN_PATIENTS[@]}" >&2; exit 1; }
echo "[INFO] Phân chia cố định: Train=${#TRAIN_PATIENTS[@]} BN, Val=${#VAL_PATIENTS[@]} BN, Test=${#TEST_PATIENTS[@]} BN"

# ================= CƠ CHẾ BẢO VỆ CHECKPOINT (T1.6) & RESUME CÓ CHỦ ĐÍCH =================
# [T1.6] Giữ hàng rào fail-fast: nếu thư mục đích $OUTPUT_DIR đã tồn tại và chứa bất kỳ tệp .ckpt nào,
# dừng ngay lập tức để bảo vệ checkpoint. Chỉ cho phép resume từ last.ckpt khi ALLOW_RESUME=1 được export rõ ràng.
ALLOW_RESUME="${ALLOW_RESUME:-0}"
EXTRA_ARGS=()
if [ -d "$OUTPUT_DIR" ] && find "$OUTPUT_DIR" -name "*.ckpt" 2>/dev/null | grep -q .; then
    if [ "$ALLOW_RESUME" = "1" ]; then
        RESUME_CKPT=$(find "$OUTPUT_DIR" -name "last.ckpt" 2>/dev/null | head -n 1 || true)
        if [ -n "$RESUME_CKPT" ] && [ -f "$RESUME_CKPT" ]; then
            echo "[INFO] ALLOW_RESUME=1: tiếp tục huấn luyện từ checkpoint: $RESUME_CKPT"
            EXTRA_ARGS=(--resume_ckpt "$RESUME_CKPT")
        else
            echo "[ERROR] ALLOW_RESUME=1 nhưng không tìm thấy last.ckpt trong $OUTPUT_DIR. Dừng (NO fallback)." >&2
            exit 1
        fi
    else
        echo "[ERROR] Thư mục đích $OUTPUT_DIR đã tồn tại và chứa checkpoint. Dừng ngay để bảo vệ checkpoint 55 BN (T1.6). Xuất ALLOW_RESUME=1 nếu muốn resume." >&2
        exit 1
    fi
fi

# ================= RUN TRAINING =================
echo "[INFO] Launching SOLAR_DualMamba v2-F Training on Limited-Angle CT (AAPM LA-120°) at $(date)"
echo "[INFO] Hạt giống tái lập thực nghiệm: --seed ${SEED} (spec-1-decisions.md Q5)"

python -u baselines/SOLAR_DualMamba/train_solar_dualmamba_la.py \
    --dataset_type aapm \
    --dicom_dir "$DATASETS/aapm/split/" \
    --dataset_dir "$DATASETS/aapm/limited_angle/" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$LOG_DIR" \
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
    --n_iterations "$N_ITER" \
    --cg_iters "$CG_ITERS" \
    --untie_regularizer true \
    --scan_impl "$SCAN_IMPL" \
    --sino_target consistent \
    --sino_loss_norm rel \
    --val_metric_range gt_minmax \
    --cg_curv_guard true \
    --cg_guard_eta 0.5 \
    --no_wd_on_scalars false \
    --timing_report true \
    --max_epochs "$MAX_EPOCHS" \
    --lr 1e-4 \
    --final_lr 1e-5 \
    --seed "$SEED" \
    --val_patients "${VAL_PATIENTS[@]}" \
    --train_patients "${TRAIN_PATIENTS[@]}" \
    --num_workers 4 \
    --use_precomputed \
    "${EXTRA_ARGS[@]}"

echo "[INFO] SOLAR_DualMamba v2-F Training (LA-120°) finished at $(date)"
