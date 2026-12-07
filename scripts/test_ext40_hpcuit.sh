#!/bin/bash
# ==============================================================================
# ĐÁNH GIÁ 6 PHƯƠNG PHÁP CHÍNH TRÊN TẬP KIỂM THỬ MỞ RỘNG 40 BỆNH NHÂN (AAPM_EXT)
# Run 20261207-extended-test, Part A2.4 / A4:
#   - 12 nhóm = 6 phương pháp (FBP, DuDoTrans, LEARN, RegFormer, SOLAR v1, SOLAR v2-F) x 2 góc (90°, 120°).
#   - Dùng đúng 10 checkpoint đóng băng (90° LEARN dùng CKPT_LEARN_90_RERUN; tuyệt đối KHÔNG fallback).
#   - Kiểm tra nghiêm ngặt bằng --cohort aapm_ext (40 BN / 5,935 lát; KHÔNG dùng --allow_custom_split).
#   - SSIM tính bằng float64; xuất CSV vào reports/hpc-uit-ext40/ (không chạm reports/hpc-uit-55p/).
#   - Kiểm tra hậu kiểm: đủ 71,220 dòng dữ liệu (12 x 5,935) và 0 giá trị NaN/Inf.
# Profile: hpc-uit, Partition: normal (gpu:2g.35gb:1, 8 CPU, 16GB RAM, Time: 08:00:00).
# ==============================================================================
#SBATCH --job-name=test_ext40_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_ext40_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_ext40_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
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

# Tạo sẵn thư mục log và thư mục báo cáo riêng cho tập 40 BN trước khi chạy
mkdir -p "$REPO/scripts/output-hpc-uit/test_ext40_hpcuit/log"
mkdir -p "$REPO/reports/hpc-uit-ext40"

echo "=== HPC-UIT EXTENDED 40-PATIENT EVALUATION (AAPM_EXT, SSIM FLOAT64) ==="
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
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$TRITON_CACHE_DIR"

# Kiểm tra thư mục dữ liệu aapm_ext bắt buộc (fail-fast nếu thiếu)
EXT_SPLIT_DIR="${EXT_SPLIT_DIR:-$DATASETS/aapm_ext/split}"
EXT_CACHE_DIR="${EXT_CACHE_DIR:-$DATASETS/aapm_ext/limited_angle}"
if [ ! -d "$EXT_SPLIT_DIR" ] || [ ! -d "$EXT_CACHE_DIR" ]; then
    echo "[ERROR] Thiếu thư mục dữ liệu aapm_ext tại $DATASETS/aapm_ext/ (NO fallback)." >&2
    exit 1
fi

# 40 bệnh nhân kiểm thử mở rộng đóng băng theo patients-new-40.csv (tổng 5,935 lát cắt)
TEST_PATIENTS=(
    "L181" "L183" "L185" "L186" "L187" "L188" "L193" "L196" "L203" "L209"
    "L210" "L212" "L213" "L216" "L218" "L219" "L220" "L221" "L228" "L229"
    "L231" "L232" "L234" "L235" "L237" "L238" "L241" "L244" "L248" "L250"
    "L251" "L257" "L260" "L266" "L267" "L269" "L273" "L277" "L288" "L299"
)
[ "${#TEST_PATIENTS[@]}" -eq 40 ] || { echo "[ERROR] TEST_PATIENTS phải có đúng 40 BN, thực tế: ${#TEST_PATIENTS[@]}" >&2; exit 1; }
JOB_TAG="${SLURM_JOB_ID:-local}"

# ---------------- KHAI BÁO CỐ ĐỊNH 10 CHECKPOINT ĐÓNG BĂNG (KHỚP rescore_test_ssimfp64_hpcuit.sh) ----------------
CKPT_DUDOTRANS_90="$REPO/saved_models_55p/DuDoTrans_90/DuDoTrans_AAPM_LA_90deg_view64/epoch=28-val_psnr=24.2597.ckpt"
CKPT_DUDOTRANS_120="$REPO/saved_models_55p/DuDoTrans_120/DuDoTrans_AAPM_LA_120deg_view64/epoch=18-val_psnr=26.6571.ckpt"
# 90° LEARN bắt buộc dùng CKPT_LEARN_90_RERUN (không dùng CKPT_LEARN_90 bị phân kỳ)
CKPT_LEARN_90_RERUN="$REPO/saved_models_55p/LEARN_90_rerun/LEARN_AAPM_LA_90deg_view64/epoch=28-val_psnr=32.5138.ckpt"
CKPT_LEARN_120="$REPO/saved_models_55p/LEARN_120/LEARN_AAPM_LA_120deg_view64/epoch=27-val_psnr=35.9203.ckpt"
CKPT_REGFORMER_90="$REPO/saved_models_55p/RegFormer_90/RegFormer_AAPM_LA_90deg_view64/epoch=25-val_psnr=32.0065.ckpt"
CKPT_REGFORMER_120="$REPO/saved_models_55p/RegFormer_120/RegFormer_AAPM_LA_120deg_view64/epoch=25-val_psnr=35.6023.ckpt"
CKPT_SOLAR_V1_90="$REPO/saved_models_55p/SOLAR_DualMamba_90/solar_dualmamba_la-epoch=28-val_psnr=32.0122-val_ssim=0.9004.ckpt"
CKPT_SOLAR_V1_120="$REPO/saved_models_55p/SOLAR_DualMamba_120/solar_dualmamba_la-epoch=17-val_psnr=34.5662-val_ssim=0.9299.ckpt"
CKPT_SOLAR_V2F_90="$REPO/saved_models_55p/SOLAR_DualMamba_v2F_90/solar_dualmamba_la-epoch=29-val_psnr=32.6964-val_ssim=0.9181.ckpt"
CKPT_SOLAR_V2F_120="$REPO/saved_models_55p/SOLAR_DualMamba_v2F_120/solar_dualmamba_la-epoch=28-val_psnr=36.2798-val_ssim=0.9517.ckpt"

ALL_FROZEN_CKPTS=(
    "$CKPT_DUDOTRANS_90"
    "$CKPT_DUDOTRANS_120"
    "$CKPT_LEARN_90_RERUN"
    "$CKPT_LEARN_120"
    "$CKPT_REGFORMER_90"
    "$CKPT_REGFORMER_120"
    "$CKPT_SOLAR_V1_90"
    "$CKPT_SOLAR_V1_120"
    "$CKPT_SOLAR_V2F_90"
    "$CKPT_SOLAR_V2F_120"
)
echo "[INFO] Kiểm tra fail-fast ${#ALL_FROZEN_CKPTS[@]} checkpoint đóng băng..."
for CKPT in "${ALL_FROZEN_CKPTS[@]}"; do
    if [ ! -f "$CKPT" ]; then
        echo "[ERROR] Thiếu checkpoint đóng băng bắt buộc: $CKPT (NO fallback, NO re-selection)." >&2
        exit 1
    fi
done
echo "[OK] Toàn bộ ${#ALL_FROZEN_CKPTS[@]} checkpoint đóng băng đều tồn tại."

# ---------------- KHAI BÁO VÀ LÀM SẠCH CSV ĐÍCH TRONG reports/hpc-uit-ext40/ ----------------
OUT_DIR="$REPO/reports/hpc-uit-ext40"
CSV_FBP_90="$OUT_DIR/fbp_90_ext40_per_slice_results.csv"
CSV_FBP_120="$OUT_DIR/fbp_120_ext40_per_slice_results.csv"
CSV_DL_ALL="$OUT_DIR/dl_models_ext40_per_slice_results.csv"
CSV_COMBINED="$OUT_DIR/ext40_all12_per_slice_results.csv"

rm -f "$CSV_FBP_90" "$CSV_FBP_120" "$CSV_DL_ALL" "$CSV_COMBINED"

run_ext40_dl_eval() {
    local METHOD_LABEL="$1"
    local SCRIPT_NAME="$2"
    local ANGLE="$3"
    local CKPT_FILE="$4"

    echo "================================================================================"
    echo "🎯 EXT40 EVAL: ${METHOD_LABEL} | Góc ${ANGLE}° | Cohort: aapm_ext (40 BN, 5,935 lát)"
    echo "[INFO] Checkpoint đóng băng: $CKPT_FILE"
    echo "================================================================================"

    python -u "$SCRIPT_NAME" \
        --ckpt_path "$CKPT_FILE" \
        --dataset_type aapm \
        --cohort aapm_ext \
        --dicom_dir "$EXT_SPLIT_DIR/" \
        --cache_dir "$EXT_CACHE_DIR/" \
        --angle_range_deg "${ANGLE}.0" \
        --num_view 64 \
        --num_detectors 512 \
        --input_size 256 \
        --poisson_level 0 \
        --gaussian_level 0 \
        --batch_size 1 \
        --num_workers 4 \
        --test_patients "${TEST_PATIENTS[@]}" \
        --output_csv "$CSV_DL_ALL" \
        --job_id "$JOB_TAG" \
        --method "$METHOD_LABEL"
}

# ---------------- 1-2. FBP 90° & 120° (--use_precomputed --device cuda --cohort aapm_ext) ----------------
echo "================================================================================"
echo "🎯 EXT40 EVAL: FBP | Góc 90° | Cohort: aapm_ext (40 BN, 5,935 lát)"
echo "================================================================================"
python -u scripts/evaluate_fbp.py \
    --angles 90.0 \
    --cohort aapm_ext \
    --test_patients "${TEST_PATIENTS[@]}" \
    --dicom_dir "$EXT_SPLIT_DIR/" \
    --cache_dir "$EXT_CACHE_DIR/" \
    --output_dir "$OUT_DIR/fbp_90_eval" \
    --output_csv "$CSV_FBP_90" \
    --job_id "$JOB_TAG" \
    --use_precomputed \
    --device cuda

echo "================================================================================"
echo "🎯 EXT40 EVAL: FBP | Góc 120° | Cohort: aapm_ext (40 BN, 5,935 lát)"
echo "================================================================================"
python -u scripts/evaluate_fbp.py \
    --angles 120.0 \
    --cohort aapm_ext \
    --test_patients "${TEST_PATIENTS[@]}" \
    --dicom_dir "$EXT_SPLIT_DIR/" \
    --cache_dir "$EXT_CACHE_DIR/" \
    --output_dir "$OUT_DIR/fbp_120_eval" \
    --output_csv "$CSV_FBP_120" \
    --job_id "$JOB_TAG" \
    --use_precomputed \
    --device cuda

# ---------------- 3-12. 5 MÔ HÌNH HỌC SÂU x 2 GÓC (10 NHÓM) ----------------
run_ext40_dl_eval "DuDoTrans" "baselines/DuDoTrans/test_dudotrans_la.py" "90" "$CKPT_DUDOTRANS_90"
run_ext40_dl_eval "DuDoTrans" "baselines/DuDoTrans/test_dudotrans_la.py" "120" "$CKPT_DUDOTRANS_120"
run_ext40_dl_eval "LEARN_90_rerun" "baselines/LEARN/test_learn_la.py" "90" "$CKPT_LEARN_90_RERUN"
run_ext40_dl_eval "LEARN" "baselines/LEARN/test_learn_la.py" "120" "$CKPT_LEARN_120"
run_ext40_dl_eval "RegFormer" "baselines/RegFormer/test_regformer_la.py" "90" "$CKPT_REGFORMER_90"
run_ext40_dl_eval "RegFormer" "baselines/RegFormer/test_regformer_la.py" "120" "$CKPT_REGFORMER_120"
run_ext40_dl_eval "SOLAR_DualMamba" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_V1_90"
run_ext40_dl_eval "SOLAR_DualMamba" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "120" "$CKPT_SOLAR_V1_120"
run_ext40_dl_eval "SOLAR_DualMamba_v2F" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "90" "$CKPT_SOLAR_V2F_90"
run_ext40_dl_eval "SOLAR_DualMamba_v2F" "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py" "120" "$CKPT_SOLAR_V2F_120"

# ---------------- GỘP & KIỂM TRA ĐỦ 71,220 DÒNG DỮ LIỆU VÀ ZERO NAN ----------------
python -u - "$CSV_FBP_90" "$CSV_FBP_120" "$CSV_DL_ALL" "$CSV_COMBINED" <<'PYEOF'
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from data.split_guards import EXPECTED_AAPM_EXT_PATIENT_SLICES

fbp90, fbp120, dl_all, combined_out = [Path(p) for p in sys.argv[1:5]]
expected_cols = ["method", "angle", "patient_id", "slice_idx", "psnr", "ssim", "rmse", "job_id"]
expected_total_rows = 12 * 5935  # 71220

all_rows = []
seen_keys = set()
group_patient_counts = defaultdict(Counter)

for src in (fbp90, fbp120, dl_all):
    if not src.is_file():
        raise SystemExit(f"[ERROR] Thiếu tệp CSV đầu ra: {src}")
    with src.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_cols:
            raise SystemExit(f"[ERROR] Sai cột CSV trong {src}: {reader.fieldnames} != {expected_cols}")
        for line_no, row in enumerate(reader, start=2):
            for metric in ("psnr", "ssim", "rmse"):
                val = float(row[metric])
                if not math.isfinite(val):
                    raise SystemExit(f"[ERROR] Phát hiện giá trị không hữu hạn ({metric}={row[metric]}) tại {src}:{line_no}")
            key = (row["method"], str(int(round(float(row["angle"])))), row["patient_id"], int(float(row["slice_idx"])))
            if key in seen_keys:
                raise SystemExit(f"[ERROR] Trùng khóa lát cắt {key} trong {src}:{line_no}")
            seen_keys.add(key)
            group_patient_counts[(key[0], key[1])][row["patient_id"]] += 1
            all_rows.append(row)

if len(all_rows) != expected_total_rows:
    raise SystemExit(f"[ERROR] Tổng số dòng dữ liệu={len(all_rows)} != kỳ vọng {expected_total_rows}")
if len(group_patient_counts) != 12:
    raise SystemExit(f"[ERROR] Số nhóm (method, angle)={len(group_patient_counts)} != 12")

for grp, pcounts in sorted(group_patient_counts.items()):
    if dict(sorted(pcounts.items())) != EXPECTED_AAPM_EXT_PATIENT_SLICES:
        raise SystemExit(f"[ERROR] Nhóm {grp} có phân bố bệnh nhân không khớp 40 BN / 5935 lát.")

with combined_out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=expected_cols)
    writer.writeheader()
    writer.writerows(all_rows)

print(f"[OK] Đã hợp nhất và xác minh {len(all_rows)} dòng dữ liệu (12 nhóm x 5,935 lát, 0 NaN/Inf) -> {combined_out}")
PYEOF

echo "[INFO] Hoàn tất đánh giá EXT40 (71,220 dòng hợp lệ) lúc $(date)"
exit 0
