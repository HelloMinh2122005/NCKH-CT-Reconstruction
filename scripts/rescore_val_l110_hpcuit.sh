#!/bin/bash
# ==============================================================================
# ĐÁNH GIÁ LẠI TẬP VALIDATION L110 (INFERENCE-ONLY) CHO SOLAR v1 / v2-P / v2-F
# Run 20261130-solar-rootcause, proposal solar-v2-proposal.md §5 (Selection protocol):
#   Tính PSNR/SSIM/RMSE từng lát cắt trên bệnh nhân L110 (133 lát) theo đúng quy tắc
#   metrics-decision.md (data_range = (gt.min(), gt.max()) per slice) để chọn 1 cấu hình duy nhất.
# Kết quả CSV mới (không chạm mọi CSV v1): reports/hpc-uit-55p/solar_v2_val_l110_per_slice_results.csv
# Partition small (gpu:1g.18gb:1): inference không lưu activation nên < 4 GB VRAM; walltime 01:00:00.
# ==============================================================================
#SBATCH --job-name=rescore_val_l110_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/rescore_val_l110_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/rescore_val_l110_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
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

mkdir -p "$REPO/scripts/output-hpc-uit/rescore_val_l110_hpcuit/log"
mkdir -p "$REPO/reports/hpc-uit-55p"

echo "=== HPC-UIT RESCORE VAL L110: SOLAR v1 / v2-P / v2-F ==="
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

CSV_OUTPUT="$REPO/reports/hpc-uit-55p/solar_v2_val_l110_per_slice_results.csv"
rm -f "$CSV_OUTPUT"

# Tập kiểm định cố định L110 (133 lát) + danh sách 55 BN train chuẩn cho dm.setup("fit") & split guard
VAL_PATIENTS=("L110")
TRAIN_PATIENTS=(
    "L004" "L006" "L012" "L014" "L019" "L024" "L027" "L030" "L033" "L035"
    "L036" "L043" "L044" "L045" "L048" "L049" "L056" "L057" "L071" "L072"
    "L075" "L077" "L079" "L081" "L082" "L111" "L113" "L114" "L116" "L121"
    "L123" "L125" "L127" "L129" "L131" "L133" "L134" "L136" "L138" "L143"
    "L144" "L145" "L147" "L148" "L150" "L154" "L160" "L163" "L166" "L170"
    "L171" "L172" "L175" "L178" "L179"
)
[ "${#TRAIN_PATIENTS[@]}" -eq 55 ] || { echo "[ERROR] TRAIN_PATIENTS phải có đúng 55 bệnh nhân" >&2; exit 1; }

EVAL_COUNT=0

# Hàm đánh giá một mô hình trên tập val L110 (chỉ suy luận, metrics-decision.md)
run_val_rescore() {
    local METHOD_NAME="$1"
    local CKPT_SUBDIR="$2"
    local ANGLE="$3"
    local REQUIRED="$4"
    local CKPT_DIR="$REPO/saved_models_55p/${CKPT_SUBDIR}_${ANGLE}"

    echo "================================================================================"
    echo "🔎 VAL RESCORE (L110): ${METHOD_NAME} LA-${ANGLE}° (dir=${CKPT_DIR})"
    echo "================================================================================"

    if [ ! -d "$CKPT_DIR" ] || [ "$(find "$CKPT_DIR" -name "*.ckpt" 2>/dev/null | wc -l)" -eq 0 ]; then
        if [ "$REQUIRED" = "1" ]; then
            echo "[ERROR] Thiếu checkpoint bắt buộc tại $CKPT_DIR (NO fallback)." >&2
            exit 1
        fi
        echo "[WARN] Bỏ qua ${METHOD_NAME} LA-${ANGLE}°: chưa có checkpoint tại $CKPT_DIR"
        return 0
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
        --split val \
        --val_patients "${VAL_PATIENTS[@]}" \
        --train_patients "${TRAIN_PATIENTS[@]}" \
        --output_csv "$CSV_OUTPUT" \
        --job_id "${SLURM_JOB_ID:-local}" \
        --method "$METHOD_NAME"

    EVAL_COUNT=$((EVAL_COUNT + 1))
}

# 1. Checkpoint v1 chuẩn (bắt buộc tồn tại trên HPC-UIT)
run_val_rescore "SOLAR_DualMamba_v1"  "SOLAR_DualMamba"     "90"  "1"
run_val_rescore "SOLAR_DualMamba_v1"  "SOLAR_DualMamba"     "120" "1"

# 2. Biến thể v2-P và v2-F (bỏ qua có cảnh báo nếu một nhánh bị loại theo contingency)
REQUIRE_ALL_V2="${REQUIRE_ALL_V2:-0}"
run_val_rescore "SOLAR_DualMamba_v2P" "SOLAR_DualMamba_v2P" "90"  "$REQUIRE_ALL_V2"
run_val_rescore "SOLAR_DualMamba_v2P" "SOLAR_DualMamba_v2P" "120" "$REQUIRE_ALL_V2"
run_val_rescore "SOLAR_DualMamba_v2F" "SOLAR_DualMamba_v2F" "90"  "$REQUIRE_ALL_V2"
run_val_rescore "SOLAR_DualMamba_v2F" "SOLAR_DualMamba_v2F" "120" "$REQUIRE_ALL_V2"

if [ "$EVAL_COUNT" -eq 0 ] || [ ! -f "$CSV_OUTPUT" ]; then
    echo "[ERROR] Không đánh giá được mô hình nào hoặc thiếu $CSV_OUTPUT" >&2
    exit 1
fi

# Tóm tắt bảng điểm val L110 để phục vụ quyết định lựa chọn theo quy tắc hòa 0.05 dB (proposal §5)
python - "$CSV_OUTPUT" <<'PYEOF'
import csv
import statistics
import sys
from collections import defaultdict

csv_path = sys.argv[1]
groups = defaultdict(lambda: {"psnr": [], "ssim": [], "rmse": []})
with open(csv_path, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = (row["method"], row["angle"])
        groups[key]["psnr"].append(float(row["psnr"]))
        groups[key]["ssim"].append(float(row["ssim"]))
        groups[key]["rmse"].append(float(row["rmse"]))

print("\n=== VAL L110 SUMMARY (metrics-decision.md) ===")
by_method = defaultdict(list)
for (method, angle), vals in sorted(groups.items()):
    n = len(vals["psnr"])
    if n != 133:
        raise RuntimeError(f"Sai số lát val L110 cho {method}@{angle}: {n} != 133")
    mp = statistics.mean(vals["psnr"])
    ms = statistics.mean(vals["ssim"])
    mr = statistics.mean(vals["rmse"])
    by_method[method].append(mp)
    print(f"{method:22s} | angle={angle:>5s} | n={n} | PSNR={mp:.4f} | SSIM={ms:.4f} | RMSE={mr:.6f}")

print("--- Mean across available angles ---")
for method, psnrs in sorted(by_method.items()):
    print(f"{method:22s} | angles={len(psnrs)} | mean_PSNR={statistics.mean(psnrs):.4f}")
PYEOF

echo "[INFO] RESCORE VAL L110 hoàn tất lúc $(date)"
