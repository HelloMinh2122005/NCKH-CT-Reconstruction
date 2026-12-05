#!/bin/bash
# ==============================================================================
# ĐÁNH GIÁ LẠI TOÀN BỘ TẬP KIỂM THỬ 55 BỆNH NHÂN VỚI SSIM FLOAT64 (KHẮC PHỤC TF32)
# Run 20261130-solar-rootcause, Task SSIM-FP64-FIX:
#   - Gộp toàn bộ các lượt đánh giá test 55 BN (4 BN test đóng băng: L058, L064, L094, L107 = 757 lát)
#     vào MỘT job Slurm duy nhất để tránh độ trễ giãn cách submit >= 1 giờ trên cụm HPC-UIT.
#   - Nạp đúng 16 tệp checkpoint đóng băng đã ghi nhận trong các log chính thức
#     (136448, 142523, 262088, 141770, 143289) — tuyệt đối KHÔNG fallback, KHÔNG chọn lại checkpoint.
#   - Xuất ra 7 tệp CSV mới mang hậu tố _ssimfp64 trong reports/hpc-uit-55p/
#     (tuyệt đối không chạm hoặc ghi đè các tệp CSV TF32 cũ).
# Profile: hpc-uit, Partition: normal (gpu:2g.35gb:1, 8 CPU, 16GB RAM, Time: 03:00:00).
# ==============================================================================
#SBATCH --job-name=rescore_test_ssimfp64_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/rescore_test_ssimfp64_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/rescore_test_ssimfp64_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

# Hàm dọn dẹp và ghi nhận mã thoát khi kết thúc job hoặc bị ngắt
cleanup() {
    local rc=$?
    echo "[INFO] cleanup rc=$rc at $(date)"
}
trap cleanup EXIT

REPO=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction
ENV_DIR=/datastore/doanhbc/minhdphan/envs/longnet
DATASETS=/datastore/doanhbc/minhdphan/datasets

# Tạo sẵn thư mục log và thư mục báo cáo trước khi chạy
mkdir -p "$REPO/scripts/output-hpc-uit/rescore_test_ssimfp64_hpcuit/log"
mkdir -p "$REPO/reports/hpc-uit-55p"

echo "=== HPC-UIT MERGED RESCORE TEST: SSIM FLOAT64 (KHẮC PHỤC LỖI TF32) ==="
echo "[INFO] start at $(date)"
echo "[INFO] hostname=$(hostname)"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "[INFO] SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "[INFO] Git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '<git-not-found>')"

# Ghi lại thông số MIG GPU được cấp phát
nvidia-smi

# Kích hoạt môi trường Python trong /datastore (tránh vượt hạn ngạch 10 GB của $HOME)
set +u
source "$ENV_DIR/bin/activate"
set -u

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Chuyển hướng toàn bộ thư mục cache về /datastore
export XDG_CACHE_HOME=/datastore/doanhbc/minhdphan/cache
export PIP_CACHE_DIR=$XDG_CACHE_HOME/pip
export TORCH_HOME=$XDG_CACHE_HOME/torch
export HF_HOME=$XDG_CACHE_HOME/hf
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton

# Kiểm tra thư mục dữ liệu AAPM bắt buộc (fail-fast nếu thiếu)
if [ ! -d "$DATASETS/aapm/split" ] || [ ! -d "$DATASETS/aapm/limited_angle" ]; then
    echo "[ERROR] Thiếu thư mục dữ liệu AAPM tại $DATASETS/aapm/ (NO fallback)." >&2
    exit 1
fi

# 4 bệnh nhân kiểm thử độc lập đóng băng theo split.md (tổng cộng 757 lát cắt)
TEST_PATIENTS=("L058" "L064" "L094" "L107")
JOB_TAG="${SLURM_JOB_ID:-local}"

# ---------------- KHAI BÁO CỐ ĐỊNH TOÀN BỘ 16 CHECKPOINT ĐÓNG BĂNG ----------------
# Wave A / Benchmark 90° & 120° (khớp tuyệt đối log job 136448 và 142523)
CKPT_LEARN_90="$REPO/saved_models_55p/LEARN_90/LEARN_AAPM_LA_90deg_view64/epoch=08-val_psnr=30.8147.ckpt"
CKPT_LEARN_120="$REPO/saved_models_55p/LEARN_120/LEARN_AAPM_LA_120deg_view64/epoch=27-val_psnr=35.9203.ckpt"
CKPT_REGFORMER_90="$REPO/saved_models_55p/RegFormer_90/RegFormer_AAPM_LA_90deg_view64/epoch=25-val_psnr=32.0065.ckpt"
CKPT_REGFORMER_120="$REPO/saved_models_55p/RegFormer_120/RegFormer_AAPM_LA_120deg_view64/epoch=25-val_psnr=35.6023.ckpt"
CKPT_DUDOTRANS_90="$REPO/saved_models_55p/DuDoTrans_90/DuDoTrans_AAPM_LA_90deg_view64/epoch=28-val_psnr=24.2597.ckpt"
CKPT_DUDOTRANS_120="$REPO/saved_models_55p/DuDoTrans_120/DuDoTrans_AAPM_LA_120deg_view64/epoch=18-val_psnr=26.6571.ckpt"
CKPT_SOLAR_V1_90="$REPO/saved_models_55p/SOLAR_DualMamba_90/solar_dualmamba_la-epoch=28-val_psnr=32.0122-val_ssim=0.9004.ckpt"
CKPT_SOLAR_V1_120="$REPO/saved_models_55p/SOLAR_DualMamba_120/solar_dualmamba_la-epoch=17-val_psnr=34.5662-val_ssim=0.9299.ckpt"

# SOLAR v2-F & LEARN_90_rerun (khớp tuyệt đối log job 262088)
CKPT_SOLAR_V2F_90="$REPO/saved_models_55p/SOLAR_DualMamba_v2F_90/solar_dualmamba_la-epoch=29-val_psnr=32.6964-val_ssim=0.9181.ckpt"
CKPT_SOLAR_V2F_120="$REPO/saved_models_55p/SOLAR_DualMamba_v2F_120/solar_dualmamba_la-epoch=28-val_psnr=36.2798-val_ssim=0.9517.ckpt"
CKPT_LEARN_90_RERUN="$REPO/saved_models_55p/LEARN_90_rerun/LEARN_AAPM_LA_90deg_view64/epoch=28-val_psnr=32.5138.ckpt"

# Wave B ablation 90° & 120° (khớp tuyệt đối log job 141770 và 143289)
CKPT_SOLAR_90_ABL_A="$REPO/saved_models_55p/SOLAR_DualMamba_90_abl-a/solar_dualmamba_la-epoch=28-val_psnr=31.7462-val_ssim=0.8965.ckpt"
CKPT_SOLAR_90_ABL_B="$REPO/saved_models_55p/SOLAR_DualMamba_90_abl-b/solar_dualmamba_la-epoch=25-val_psnr=30.2868-val_ssim=0.8775.ckpt"
CKPT_SOLAR_90_ABL_C="$REPO/saved_models_55p/SOLAR_DualMamba_90_abl-c/solar_dualmamba_la-epoch=25-val_psnr=31.5671-val_ssim=0.8900.ckpt"
CKPT_SOLAR_90_ABL_D="$REPO/saved_models_55p/SOLAR_DualMamba_90_abl-d/solar_dualmamba_la-epoch=28-val_psnr=31.7615-val_ssim=0.8971.ckpt"
CKPT_SOLAR_120_ABL_B="$REPO/saved_models_55p/SOLAR_DualMamba_120_abl-b/solar_dualmamba_la-epoch=25-val_psnr=33.3483-val_ssim=0.9149.ckpt"

# Kiểm tra fail-fast toàn bộ checkpoint TRƯỚC khi chạy để tránh chạy dở dang nếu thiếu tệp
ALL_FROZEN_CKPTS=(
    "$CKPT_LEARN_90"
    "$CKPT_LEARN_120"
    "$CKPT_REGFORMER_90"
    "$CKPT_REGFORMER_120"
    "$CKPT_DUDOTRANS_90"
    "$CKPT_DUDOTRANS_120"
    "$CKPT_SOLAR_V1_90"
    "$CKPT_SOLAR_V1_120"
    "$CKPT_SOLAR_V2F_90"
    "$CKPT_SOLAR_V2F_120"
    "$CKPT_LEARN_90_RERUN"
    "$CKPT_SOLAR_90_ABL_A"
    "$CKPT_SOLAR_90_ABL_B"
    "$CKPT_SOLAR_90_ABL_C"
    "$CKPT_SOLAR_90_ABL_D"
    "$CKPT_SOLAR_120_ABL_B"
)
echo "[INFO] Kiểm tra sự tồn tại của ${#ALL_FROZEN_CKPTS[@]} tệp checkpoint đóng băng..."
for CKPT in "${ALL_FROZEN_CKPTS[@]}"; do
    if [ ! -f "$CKPT" ]; then
        echo "[ERROR] Thiếu tệp checkpoint đóng băng bắt buộc: $CKPT (NO fallback, NO re-selection)." >&2
        exit 1
    fi
done
echo "[OK] Toàn bộ ${#ALL_FROZEN_CKPTS[@]} checkpoint đóng băng đều tồn tại."

# ---------------- KHAI BÁO VÀ LÀM SẠCH 7 TỆP CSV ĐÍCH _ssimfp64 ----------------
CSV_BENCH="$REPO/reports/hpc-uit-55p/benchmark_per_slice_results_ssimfp64.csv"
CSV_WAVE_C="$REPO/reports/hpc-uit-55p/wave_c_120_per_slice_results_ssimfp64.csv"
CSV_SOLAR_V2="$REPO/reports/hpc-uit-55p/solar_v2_test_per_slice_results_ssimfp64.csv"
CSV_WAVE_B_90="$REPO/reports/hpc-uit-55p/wave_b_ablation_90_per_slice_results_ssimfp64.csv"
CSV_WAVE_B_120="$REPO/reports/hpc-uit-55p/wave_b_ablation_120_per_slice_results_ssimfp64.csv"
CSV_FBP_90="$REPO/reports/hpc-uit-55p/fbp_90_per_slice_results_ssimfp64.csv"
CSV_FBP_120="$REPO/reports/hpc-uit-55p/fbp_120_per_slice_results_ssimfp64.csv"

# Chỉ xóa các tệp mang hậu tố _ssimfp64.csv (tuyệt đối không chạm CSV gốc cũ)
for CSV_TARGET in \
    "$CSV_BENCH" \
    "$CSV_WAVE_C" \
    "$CSV_SOLAR_V2" \
    "$CSV_WAVE_B_90" \
    "$CSV_WAVE_B_120" \
    "$CSV_FBP_90" \
    "$CSV_FBP_120"; do
    case "$CSV_TARGET" in
        *_ssimfp64.csv)
            rm -f "$CSV_TARGET"
            ;;
        *)
            echo "[ERROR] Đường dẫn CSV không mang hậu tố _ssimfp64.csv: $CSV_TARGET" >&2
            exit 1
            ;;
    esac
done

# Hàm chạy đánh giá trên một tệp checkpoint đóng băng tường minh (không chọn lại từ thư mục)
run_frozen_eval() {
    local METHOD_LABEL="$1"
    local SCRIPT_NAME="$2"
    local ANGLE="$3"
    local CKPT_FILE="$4"
    local CSV_TARGET="$5"
    local EXTRA_ARGS=("${@:6}")

    echo "================================================================================"
    echo "🎯 RESCORE SSIM-FP64: ${METHOD_LABEL} | Góc ${ANGLE}° | CSV: $(basename "$CSV_TARGET")"
    echo "[INFO] Checkpoint đóng băng đã nạp: $CKPT_FILE"
    echo "================================================================================"

    if [ ! -f "$CKPT_FILE" ]; then
        echo "[ERROR] Tệp checkpoint đóng băng không tồn tại: $CKPT_FILE (NO fallback)." >&2
        exit 1
    fi

    python -u "$SCRIPT_NAME" \
        --ckpt_path "$CKPT_FILE" \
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
        --output_csv "$CSV_TARGET" \
        --job_id "$JOB_TAG" \
        --method "$METHOD_LABEL" \
        "${EXTRA_ARGS[@]}"
}

# ---------------- (a1) BENCHMARK 90° & 120° (khớp job 136448) ----------------
run_frozen_eval "LEARN" "baselines/LEARN/test_learn_la.py" "90" "$CKPT_LEARN_90" "$CSV_BENCH"
run_frozen_eval "LEARN" "baselines/LEARN/test_learn_la.py" "120" "$CKPT_LEARN_120" "$CSV_BENCH"
run_frozen_eval "RegFormer" "baselines/RegFormer/test_regformer_la.py" "90" "$CKPT_REGFORMER_90" "$CSV_BENCH"
run_frozen_eval "RegFormer" "baselines/RegFormer/test_regformer_la.py" "120" "$CKPT_REGFORMER_120" "$CSV_BENCH"
run_frozen_eval "DuDoTrans" "baselines/DuDoTrans/test_dudotrans_la.py" "90" "$CKPT_DUDOTRANS_90" "$CSV_BENCH"
run_frozen_eval "DuDoTrans" "baselines/DuDoTrans/test_dudotrans_la.py" "120" "$CKPT_DUDOTRANS_120" "$CSV_BENCH"
run_frozen_eval "SOLAR_DualMamba" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_V1_90" "$CSV_BENCH"
run_frozen_eval "SOLAR_DualMamba" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "120" "$CKPT_SOLAR_V1_120" "$CSV_BENCH"

# ---------------- (a2) WAVE C 120° (khớp job 142523) ----------------
run_frozen_eval "LEARN" "baselines/LEARN/test_learn_la.py" "120" "$CKPT_LEARN_120" "$CSV_WAVE_C"
run_frozen_eval "RegFormer" "baselines/RegFormer/test_regformer_la.py" "120" "$CKPT_REGFORMER_120" "$CSV_WAVE_C"
run_frozen_eval "DuDoTrans" "baselines/DuDoTrans/test_dudotrans_la.py" "120" "$CKPT_DUDOTRANS_120" "$CSV_WAVE_C"
run_frozen_eval "SOLAR_DualMamba" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "120" "$CKPT_SOLAR_V1_120" "$CSV_WAVE_C"

# ---------------- (b) SOLAR v2-F 90° & 120° + LEARN_90_rerun (khớp job 262088) ----------------
run_frozen_eval "SOLAR_DualMamba_v2F" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_V2F_90" "$CSV_SOLAR_V2"
run_frozen_eval "SOLAR_DualMamba_v2F" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "120" "$CKPT_SOLAR_V2F_120" "$CSV_SOLAR_V2"
run_frozen_eval "LEARN_90_rerun" "baselines/LEARN/test_learn_la.py" "90" "$CKPT_LEARN_90_RERUN" "$CSV_SOLAR_V2"

# ---------------- (c) WAVE B ABLATION 90° (khớp 141770) & 120° (khớp 143289) ----------------
run_frozen_eval "SOLAR_DualMamba_abl-a" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_90_ABL_A" "$CSV_WAVE_B_90" --ablate a
run_frozen_eval "SOLAR_DualMamba_abl-b" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_90_ABL_B" "$CSV_WAVE_B_90" --ablate b --n_iterations 8
run_frozen_eval "SOLAR_DualMamba_abl-c" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_90_ABL_C" "$CSV_WAVE_B_90" --ablate c
run_frozen_eval "SOLAR_DualMamba_abl-d" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_90_ABL_D" "$CSV_WAVE_B_90" --ablate d
run_frozen_eval "SOLAR_DualMamba_abl-b" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "120" "$CKPT_SOLAR_120_ABL_B" "$CSV_WAVE_B_120" --ablate b --n_iterations 8

# ---------------- (d) FBP 90° & 120° (khớp log 10432 & 42456) ----------------
echo "================================================================================"
echo "🎯 RESCORE SSIM-FP64: FBP 90° | CSV: $(basename "$CSV_FBP_90")"
echo "[INFO] Chế độ FBP: --use_precomputed --device cuda (không dùng checkpoint)"
echo "================================================================================"
python -u scripts/evaluate_fbp.py \
    --angles 90.0 \
    --test_patients "${TEST_PATIENTS[@]}" \
    --dicom_dir "$DATASETS/aapm/split/" \
    --cache_dir "$DATASETS/aapm/limited_angle/" \
    --output_dir "$REPO/reports/hpc-uit-55p/fbp_90_eval_ssimfp64" \
    --output_csv "$CSV_FBP_90" \
    --job_id "$JOB_TAG" \
    --use_precomputed \
    --device cuda

echo "================================================================================"
echo "🎯 RESCORE SSIM-FP64: FBP 120° | CSV: $(basename "$CSV_FBP_120")"
echo "[INFO] Chế độ FBP: --use_precomputed --device cuda (không dùng checkpoint)"
echo "================================================================================"
python -u scripts/evaluate_fbp.py \
    --angles 120.0 \
    --test_patients "${TEST_PATIENTS[@]}" \
    --dicom_dir "$DATASETS/aapm/split/" \
    --cache_dir "$DATASETS/aapm/limited_angle/" \
    --output_dir "$REPO/reports/hpc-uit-55p/fbp_120_eval_ssimfp64" \
    --output_csv "$CSV_FBP_120" \
    --job_id "$JOB_TAG" \
    --use_precomputed \
    --device cuda

# ---------------- KIỂM TRA ĐỦ SỐ DÒNG CỦA CẢ 7 TỆP CSV ĐẦU RA ----------------
verify_row_count() {
    local CSV_PATH="$1"
    local EXPECTED_LINES="$2"
    if [ ! -f "$CSV_PATH" ]; then
        echo "[ERROR] Không tìm thấy tệp CSV đầu ra: $CSV_PATH" >&2
        exit 1
    fi
    local ACTUAL_LINES
    ACTUAL_LINES=$(wc -l < "$CSV_PATH" | tr -d '[:space:]')
    if [ "$ACTUAL_LINES" -ne "$EXPECTED_LINES" ]; then
        echo "[ERROR] Sai số dòng tại $CSV_PATH: thực tế=$ACTUAL_LINES, kỳ vọng=$EXPECTED_LINES" >&2
        exit 1
    fi
    echo "[OK] $CSV_PATH: $ACTUAL_LINES dòng (khớp kỳ vọng $EXPECTED_LINES)"
}

echo "================================================================================"
echo "📋 KIỂM TRA SỐ DÒNG 7 TỆP CSV _ssimfp64:"
verify_row_count "$CSV_BENCH" 6057       # 1 + 8*757
verify_row_count "$CSV_WAVE_C" 3029      # 1 + 4*757
verify_row_count "$CSV_SOLAR_V2" 2272    # 1 + 3*757
verify_row_count "$CSV_WAVE_B_90" 3029   # 1 + 4*757
verify_row_count "$CSV_WAVE_B_120" 758   # 1 + 757
verify_row_count "$CSV_FBP_90" 758       # 1 + 757
verify_row_count "$CSV_FBP_120" 758      # 1 + 757
echo "================================================================================"

echo "[INFO] Hoàn tất toàn bộ RESCORE SSIM-FP64 (7/7 CSV hợp lệ) lúc $(date)"
exit 0
