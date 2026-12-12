#!/bin/bash
# ==============================================================================
# SCRIPT HUẤN LUYỆN MÔ HÌNH BASELINE LEARN TRÊN SLURM HPC (LA-120°)
# Đề tài: Tái tạo ảnh cắt lớp CT góc giới hạn (Limited-Angle CT Reconstruction)
# Tác giả: MinhPD - VNU-HCM UIT
# Cụm máy chủ: Slurm HPC GPU (HPC-UIT MIG)
# Cập nhật HPC-UIT (MIG): Partition normal (gpu:2g.35gb:1, 8 CPU, 16GB RAM)
# ==============================================================================
#SBATCH --job-name=train_learn_la_120
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/train_learn_la_120/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/train_learn_la_120/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

# Hàm dọn dẹp tài nguyên khi kết thúc job hoặc bị ngắt đột ngột
cleanup() {
    local rc=$?
    echo "[INFO] cleanup rc=$rc at $(date)"
}
trap cleanup EXIT

# Ngưỡng VRAM yêu cầu tối thiểu (MB)
REQUIRED_VRAM=12000

REPO=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction
ENV_DIR=/datastore/doanhbc/minhdphan/envs/longnet
DATASETS=/datastore/doanhbc/minhdphan/datasets

# Đảm bảo thư mục log tồn tại trước khi Slurm ghi nhận
mkdir -p "$REPO/scripts/output-hpc-uit/train_learn_la_120/log"

echo "=== HPC-UIT TRAINING: LEARN (LA-120°) ==="
echo "[INFO] start at $(date)"
echo "[INFO] hostname=$(hostname)"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

# Ghi lại cấu hình GPU MIG được cấp phát
nvidia-smi

# ================= GPU CHECK =================
# Trên HPC-UIT, phân vùng MIG quản lý tài nguyên GPU trực tiếp qua Slurm GRES
# ================= MPS SETUP =================
# Cấu hình MIG độc lập phần cứng thay thế cơ chế chia sẻ NVIDIA MPS cũ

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

# ================= CẤU HÌNH GÓC QUÉT & CHECKPOINT =================
# [2026-11-20 T1.7] Tham số hóa số epoch: mặc định 50
# Cấu hình góc quét cố định cho Wave C: 120 độ
ANGLE="120"
ANGLE_DEG="${ANGLE}.0"
# Tham số hóa số epoch: mặc định 50 (T1.7)
MAX_EPOCHS="${MAX_EPOCHS:-50}"
# [2026-12-07 B1] Tham số hóa hạt giống ngẫu nhiên (mặc định 42; chỉ cho phép 42, 43, 44)
SEED="${SEED:-42}"
case "$SEED" in
    42|43|44) ;;
    *)
        echo "[ERROR] Giá trị SEED='$SEED' không hợp lệ (chỉ chấp nhận 42, 43 hoặc 44)." >&2
        exit 1
        ;;
esac
# [2026-12-12 B4] Tùy chọn RUN_TAG (mặc định rỗng để giữ nguyên seed 42 và B3); bỏ '_' đầu nếu có và kiểm tra an toàn tên thư mục
RUN_TAG="${RUN_TAG:-}"
CLEAN_RUN_TAG=""
if [ -n "$RUN_TAG" ]; then
    CLEAN_RUN_TAG="${RUN_TAG#_}"
    if [ -z "$CLEAN_RUN_TAG" ] || [ "$CLEAN_RUN_TAG" = "." ] || [ "$CLEAN_RUN_TAG" = ".." ] || ! [[ "$CLEAN_RUN_TAG" =~ ^[A-Za-z0-9_.-]+$ ]]; then
        echo "[ERROR] Giá trị RUN_TAG='$RUN_TAG' không hợp lệ (chỉ cho phép [A-Za-z0-9_.-], không rỗng sau khi bỏ '_' đầu và không dùng '.' hoặc '..')." >&2
        exit 1
    fi
fi
echo "[INFO] Cấu hình góc quét: ${ANGLE_DEG}° (Views: 64)"
echo "[INFO] MAX_EPOCHS: $MAX_EPOCHS | SEED: $SEED | RUN_TAG: ${RUN_TAG:-<none>}"

# Thư mục lưu checkpoint và log theo quy chuẩn saved_models/<Model>_<angle>/
# [2026-11-20 T1.6] Tách triệt để Checkpoint 55 BN: lưu vào saved_models_55p/<Model>_<angle>/
OUTPUT_DIR="$REPO/saved_models_55p/LEARN_120"
LOG_DIR="$REPO/lightning_logs/LEARN_120"
# [2026-12-07 B1] Khi SEED != 42 (43 hoặc 44), gắn hậu tố _seed${SEED} để cô lập checkpoint và log
if [ "$SEED" != "42" ]; then
    OUTPUT_DIR="${OUTPUT_DIR}_seed${SEED}"
    LOG_DIR="${LOG_DIR}_seed${SEED}"
fi
# [2026-12-12 B4] Nếu RUN_TAG hợp lệ (CLEAN_RUN_TAG khác rỗng), gắn hậu tố _${CLEAN_RUN_TAG} vào OUTPUT_DIR và LOG_DIR
if [ -n "${CLEAN_RUN_TAG:-}" ]; then
    OUTPUT_DIR="${OUTPUT_DIR}_${CLEAN_RUN_TAG}"
    LOG_DIR="${LOG_DIR}_${CLEAN_RUN_TAG}"
fi
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# ================= PHÂN CHIA BỆNH NHÂN (SPLIT.MD) =================
# Tập kiểm định cố định: L110 (1 bệnh nhân, 133 lát cắt)
VAL_PATIENTS=("L110")
# Tập kiểm thử độc lập: L058, L064, L094, L107 (4 bệnh nhân, 757 lát cắt)
TEST_PATIENTS=("L058" "L064" "L094" "L107")

# Lấy danh sách 55 bệnh nhân tập train từ thư mục split/train/ trên cụm
# [2026-11-19 GT-FIX-55PATIENTS-CHANGE35] Dùng danh sách 55 bệnh nhân đóng băng theo experiments/split.md và generate_la_dataset_120.sh (tránh find -exec basename bỏ qua symlink)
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

# ================= CƠ CHẾ RESUME TỪ LAST.CKPT =================
# [2026-11-20 T1.6] Tách triệt để Checkpoint 55 BN (Chặn T2): Không tự động resume đè trong saved_models_55p.
# Nếu thư mục đích $OUTPUT_DIR đã tồn tại và chứa bất kỳ tệp .ckpt nào, dừng ngay để bảo vệ checkpoint.
# [2026-12-07 B1] Bổ sung ALLOW_RESUME=1 để resume tường minh từ last.ckpt và bỏ khối dead-code RESUME_CKPT sau exit 1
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
echo "[INFO] Launching LEARN (Original) Training on Limited-Angle CT (AAPM LA-120°) at $(date)"
echo "[INFO] Hạt giống tái lập thực nghiệm: --seed ${SEED} (spec-1-decisions.md Q5)"

python -u baselines/LEARN/train_learn_la.py \
    --dataset_type aapm \
    --dicom_dir "$DATASETS/aapm/split/" \
    --dataset_dir "$DATASETS/aapm/limited_angle/" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$LOG_DIR" \
    --angle_range_deg "$ANGLE_DEG" \
    --num_view 64 \
    --num_detectors 512 \
    --input_size 256 \
    --poisson_level 0 \
    --gaussian_level 0 \
    --batch_size 1 \
    --n_iterations 14 \
    --max_epochs "$MAX_EPOCHS" \
    --lr 1e-4 \
    --seed "$SEED" \
    --val_patients "${VAL_PATIENTS[@]}" \
    --train_patients "${TRAIN_PATIENTS[@]}" \
    --num_workers 4 \
    --use_precomputed \
    "${EXTRA_ARGS[@]}"

echo "[INFO] LEARN Training (LA-120°) finished at $(date)"
