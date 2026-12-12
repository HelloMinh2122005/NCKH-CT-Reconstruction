#!/bin/bash
# ==============================================================================
# ĐÁNH GIÁ ĐA SEED (43 & 44) CHO SOLAR v2-F VÀ LEARN TRÊN AAPM (4 BN) VÀ AAPM_EXT (40 BN)
# Run 20261207-extended-test, Part B3 (.lab/20261207-extended-test/theory/spec-b3.md):
#   - 8 lượt = 2 mô hình (SOLAR_DualMamba_v2F, LEARN) x 2 góc (90°, 120°) x 2 seed (43, 44).
#   - Luôn chọn checkpoint có val_psnr cao nhất trên L110 bằng baselines.eval_utils.find_best_val_checkpoint
#     (tuyệt đối không fallback về last.ckpt hay thay thế bằng seed khác).
#   - Hỗ trợ B3_TARGETS ("ALL" hoặc danh sách khóa cách nhau bằng dấu phẩy),
#     B3_COHORTS ("both" | "aapm" | "aapm_ext", mặc định "both"), và B3_OUT_TAG (tùy chọn).
#   - Đánh giá nghiêm ngặt bằng --cohort aapm (4 BN / 757 lát) và --cohort aapm_ext (40 BN / 5,935 lát);
#     tuyệt đối không dùng cờ bỏ qua kiểm tra phân chia dữ liệu.
#   - SSIM tính bằng float64; chỉ xuất CSV vào reports/hpc-uit-b3-multiseed/
#     (không chạm reports/hpc-uit-55p/ hay reports/hpc-uit-ext40/).
#   - Hậu kiểm Python xác minh đúng cột, đúng tổng số dòng, phân bố từng bệnh nhân, 0 trùng lặp, 0 NaN/Inf.
# Profile: hpc-uit, Partition: normal (gpu:2g.35gb:1, 8 CPU, 16GB RAM, Time: 08:00:00).
# ==============================================================================
#SBATCH --job-name=test_b3_multiseed_hpcuit
#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_b3_multiseed_hpcuit/log/%j.out
#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_b3_multiseed_hpcuit/log/%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

PREFLIGHT_TMP=""

# Hàm dọn dẹp tệp tạm tiền kiểm và ghi nhận mã thoát khi kết thúc job hoặc bị ngắt
cleanup() {
    local rc=$?
    if [ -n "${PREFLIGHT_TMP:-}" ] && [ -d "$PREFLIGHT_TMP" ]; then
        rm -rf "$PREFLIGHT_TMP"
    fi
    echo "[INFO] cleanup rc=$rc at $(date)"
}
trap cleanup EXIT

REPO="${REPO:-/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction}"
ENV_DIR="${ENV_DIR:-/datastore/doanhbc/minhdphan/envs/longnet}"
DATASETS="${DATASETS:-/datastore/doanhbc/minhdphan/datasets}"
CACHE_ROOT="${CACHE_ROOT:-/datastore/doanhbc/minhdphan/cache}"

# Tạo sẵn thư mục log trước khi ghi nhận thông tin khởi động
mkdir -p "$REPO/scripts/output-hpc-uit/test_b3_multiseed_hpcuit/log"

echo "=== HPC-UIT PART B3 MULTI-SEED (43 & 44) EVALUATION (SSIM FLOAT64) ==="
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

# Chuyển hướng toàn bộ thư mục cache về /datastore (ghi đè tuyệt đối biến cache mặc định nếu có)
export XDG_CACHE_HOME="$CACHE_ROOT"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export HF_HOME="$XDG_CACHE_HOME/hf"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$TRITON_CACHE_DIR"

# ---------------- PHÂN TÍCH VÀ KIỂM TRA HỢP LỆ BIẾN MÔI TRƯỜNG B3 ----------------
B3_TARGETS="${B3_TARGETS-ALL}"
B3_COHORTS="${B3_COHORTS-both}"
B3_OUT_TAG="${B3_OUT_TAG:-}"
JOB_TAG="${SLURM_JOB_ID:-local}"

# Kiểm tra B3_COHORTS (chỉ chấp nhận: both, aapm, aapm_ext)
RUN_AAPM=0
RUN_EXT40=0
case "$B3_COHORTS" in
    both)
        RUN_AAPM=1
        RUN_EXT40=1
        ;;
    aapm)
        RUN_AAPM=1
        ;;
    aapm_ext)
        RUN_EXT40=1
        ;;
    *)
        echo "[ERROR] B3_COHORTS='$B3_COHORTS' không hợp lệ (chỉ chấp nhận: both, aapm, aapm_ext)." >&2
        exit 1
        ;;
esac

# Kiểm tra B3_OUT_TAG an toàn cho tên tệp (không chứa dấu gạch chéo hay nhảy thư mục)
if [ -n "$B3_OUT_TAG" ]; then
    if [ "$B3_OUT_TAG" = "." ] || [ "$B3_OUT_TAG" = ".." ] || ! [[ "$B3_OUT_TAG" =~ ^[A-Za-z0-9_.-]+$ ]]; then
        echo "[ERROR] B3_OUT_TAG='$B3_OUT_TAG' không hợp lệ (chỉ cho phép [A-Za-z0-9_.-], không dùng '.' hoặc '..')." >&2
        exit 1
    fi
fi

# Thứ tự chuẩn của toàn bộ 8 lượt B3 (2 mô hình x 2 góc x 2 seed 43/44)
ALL_B3_TARGETS=(
    "v2f_90_s43"
    "learn_90_s43"
    "v2f_90_s44"
    "learn_90_s44"
    "v2f_120_s43"
    "learn_120_s43"
    "v2f_120_s44"
    "learn_120_s44"
)

# [2026-12-12 GT-16] Bí danh nhóm cho lượt chạy B4 (6 lượt) và B4_LEARN (2 lượt LEARN 120° 30-epoch) khi truyền qua sbatch --export
B4_TARGETS=(
    "learn_120_s43_e30"
    "learn_120_s44_e30"
    "regformer_90_s43"
    "regformer_90_s44"
    "regformer_120_s43"
    "regformer_120_s44"
)
B4_LEARN_TARGETS=(
    "learn_120_s43_e30"
    "learn_120_s44_e30"
)

# Hàm ánh xạ mỗi khóa mục tiêu sang "SCRIPT|ANGLE|METHOD|CKPT_DIR"
get_b3_target_spec() {
    local KEY="$1"
    case "$KEY" in
        v2f_90_s43)
            echo "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py|90|SOLAR_DualMamba_v2F_seed43|$REPO/saved_models_55p/SOLAR_DualMamba_v2F_90_seed43"
            ;;
        learn_90_s43)
            echo "baselines/LEARN/test_learn_la.py|90|LEARN_90_rerun_seed43|$REPO/saved_models_55p/LEARN_90_rerun_seed43/LEARN_AAPM_LA_90deg_view64"
            ;;
        v2f_90_s44)
            echo "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py|90|SOLAR_DualMamba_v2F_seed44|$REPO/saved_models_55p/SOLAR_DualMamba_v2F_90_seed44"
            ;;
        learn_90_s44)
            echo "baselines/LEARN/test_learn_la.py|90|LEARN_90_rerun_seed44|$REPO/saved_models_55p/LEARN_90_rerun_seed44/LEARN_AAPM_LA_90deg_view64"
            ;;
        v2f_120_s43)
            echo "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py|120|SOLAR_DualMamba_v2F_seed43|$REPO/saved_models_55p/SOLAR_DualMamba_v2F_120_seed43"
            ;;
        learn_120_s43)
            echo "baselines/LEARN/test_learn_la.py|120|LEARN_seed43|$REPO/saved_models_55p/LEARN_120_seed43/LEARN_AAPM_LA_120deg_view64"
            ;;
        v2f_120_s44)
            echo "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py|120|SOLAR_DualMamba_v2F_seed44|$REPO/saved_models_55p/SOLAR_DualMamba_v2F_120_seed44"
            ;;
        learn_120_s44)
            echo "baselines/LEARN/test_learn_la.py|120|LEARN_seed44|$REPO/saved_models_55p/LEARN_120_seed44/LEARN_AAPM_LA_120deg_view64"
            ;;
        # [2026-12-12 B4] 6 mục tiêu bổ sung (chạy qua B3_TARGETS=... và B3_OUT_TAG=b4; không thuộc ALL_B3_TARGETS)
        learn_120_s43_e30)
            echo "baselines/LEARN/test_learn_la.py|120|LEARN_seed43_e30|$REPO/saved_models_55p/LEARN_120_seed43_e30/LEARN_AAPM_LA_120deg_view64"
            ;;
        learn_120_s44_e30)
            echo "baselines/LEARN/test_learn_la.py|120|LEARN_seed44_e30|$REPO/saved_models_55p/LEARN_120_seed44_e30/LEARN_AAPM_LA_120deg_view64"
            ;;
        regformer_90_s43)
            echo "baselines/RegFormer/test_regformer_la.py|90|RegFormer_seed43|$REPO/saved_models_55p/RegFormer_90_seed43/RegFormer_AAPM_LA_90deg_view64"
            ;;
        regformer_90_s44)
            echo "baselines/RegFormer/test_regformer_la.py|90|RegFormer_seed44|$REPO/saved_models_55p/RegFormer_90_seed44/RegFormer_AAPM_LA_90deg_view64"
            ;;
        regformer_120_s43)
            echo "baselines/RegFormer/test_regformer_la.py|120|RegFormer_seed43|$REPO/saved_models_55p/RegFormer_120_seed43/RegFormer_AAPM_LA_120deg_view64"
            ;;
        regformer_120_s44)
            echo "baselines/RegFormer/test_regformer_la.py|120|RegFormer_seed44|$REPO/saved_models_55p/RegFormer_120_seed44/RegFormer_AAPM_LA_120deg_view64"
            ;;
        *)
            return 1
            ;;
    esac
}

# Tách và xác thực toàn bộ khóa mục tiêu trong B3_TARGETS (fail-fast khi rỗng, lạ, dư dấu phẩy hoặc trùng)
# [2026-12-12 GT-16] Hỗ trợ thêm dấu phân tách '+' (tránh bị sbatch --export cắt tại ',') và hai bí danh nhóm B4, B4_LEARN (IS_FULL_ALL=0)
SELECTED_TARGETS=()
IS_FULL_ALL=0
if [ "$B3_TARGETS" = "ALL" ]; then
    SELECTED_TARGETS=("${ALL_B3_TARGETS[@]}")
    IS_FULL_ALL=1
elif [ "$B3_TARGETS" = "B4" ]; then
    SELECTED_TARGETS=("${B4_TARGETS[@]}")
elif [ "$B3_TARGETS" = "B4_LEARN" ]; then
    SELECTED_TARGETS=("${B4_LEARN_TARGETS[@]}")
else
    if [ -z "${B3_TARGETS//[[:space:]]/}" ]; then
        echo "[ERROR] B3_TARGETS rỗng; phải là 'ALL', 'B4', 'B4_LEARN' hoặc danh sách khóa mục tiêu cách nhau bằng dấu phẩy hoặc '+'." >&2
        exit 1
    fi
    if [[ "$B3_TARGETS" =~ ^[[:space:]]*[,+] ]] || [[ "$B3_TARGETS" =~ [,+][[:space:]]*$ ]]; then
        echo "[ERROR] B3_TARGETS='$B3_TARGETS' chứa khóa rỗng ở đầu hoặc cuối dấu phân tách (',' hoặc '+')." >&2
        exit 1
    fi
    IFS=',+' read -r -a RAW_TARGETS <<< "$B3_TARGETS"
    for RAW_KEY in "${RAW_TARGETS[@]}"; do
        KEY="${RAW_KEY#"${RAW_KEY%%[![:space:]]*}"}"
        KEY="${KEY%"${KEY##*[![:space:]]}"}"
        if [ -z "$KEY" ]; then
            echo "[ERROR] Phát hiện khóa mục tiêu rỗng trong B3_TARGETS='$B3_TARGETS'." >&2
            exit 1
        fi
        if ! get_b3_target_spec "$KEY" >/dev/null; then
            echo "[ERROR] Khóa mục tiêu không hợp lệ trong B3_TARGETS: '$KEY'. Hợp lệ: ALL (${ALL_B3_TARGETS[*]}), B4 (${B4_TARGETS[*]}), hoặc B4_LEARN (${B4_LEARN_TARGETS[*]})." >&2
            exit 1
        fi
        if [ "${#SELECTED_TARGETS[@]}" -gt 0 ]; then
            for SEEN_KEY in "${SELECTED_TARGETS[@]}"; do
                if [ "$SEEN_KEY" = "$KEY" ]; then
                    echo "[ERROR] Trùng khóa mục tiêu '$KEY' trong B3_TARGETS='$B3_TARGETS'." >&2
                    exit 1
                fi
            done
        fi
        SELECTED_TARGETS+=("$KEY")
    done
fi

if [ "${#SELECTED_TARGETS[@]}" -eq 0 ]; then
    echo "[ERROR] Không có mục tiêu B3 nào được chọn từ B3_TARGETS='$B3_TARGETS'." >&2
    exit 1
fi

echo "[INFO] B3_TARGETS=$B3_TARGETS (số mục tiêu=${#SELECTED_TARGETS[@]}: ${SELECTED_TARGETS[*]})"
echo "[INFO] B3_COHORTS=$B3_COHORTS (RUN_AAPM=$RUN_AAPM, RUN_EXT40=$RUN_EXT40) | B3_OUT_TAG=${B3_OUT_TAG:-<none>}"

# ---------------- KIỂM TRA TIỀN KIỂM FAIL-FAST (DỮ LIỆU + CHECKPOINT) ----------------
OLD_SPLIT_DIR="${OLD_SPLIT_DIR:-$DATASETS/aapm/split}"
OLD_CACHE_DIR="${OLD_CACHE_DIR:-$DATASETS/aapm/limited_angle}"
EXT_SPLIT_DIR="${EXT_SPLIT_DIR:-$DATASETS/aapm_ext/split}"
EXT_CACHE_DIR="${EXT_CACHE_DIR:-$DATASETS/aapm_ext/limited_angle}"

if [ "$RUN_AAPM" -eq 1 ]; then
    if [ ! -d "$OLD_SPLIT_DIR" ] || [ ! -d "$OLD_CACHE_DIR" ]; then
        echo "[ERROR] Thiếu thư mục dữ liệu aapm (4 BN cũ): OLD_SPLIT_DIR=$OLD_SPLIT_DIR, OLD_CACHE_DIR=$OLD_CACHE_DIR (NO fallback)." >&2
        exit 1
    fi
fi

if [ "$RUN_EXT40" -eq 1 ]; then
    if [ ! -d "$EXT_SPLIT_DIR" ] || [ ! -d "$EXT_CACHE_DIR" ]; then
        echo "[ERROR] Thiếu thư mục dữ liệu aapm_ext (40 BN mới): EXT_SPLIT_DIR=$EXT_SPLIT_DIR, EXT_CACHE_DIR=$EXT_CACHE_DIR (NO fallback)." >&2
        exit 1
    fi
fi

# Chọn checkpoint có val_psnr cao nhất cho MỌI mục tiêu được chọn trước khi chạy đánh giá nào
PREFLIGHT_TMP=$(mktemp -d)
RESOLVED_ENTRIES=()
METHOD_ANGLE_SPECS=()

echo "[INFO] Kiểm tra tiền kiểm ${#SELECTED_TARGETS[@]} checkpoint bằng baselines.eval_utils.find_best_val_checkpoint..."
for KEY in "${SELECTED_TARGETS[@]}"; do
    SPEC=$(get_b3_target_spec "$KEY")
    IFS='|' read -r SCRIPT_NAME ANGLE METHOD_LABEL CKPT_DIR <<< "$SPEC"
    CKPT_RECORD="$PREFLIGHT_TMP/${KEY}.ckpt"

    python -u - "$CKPT_DIR" "$KEY" "$METHOD_LABEL" "$ANGLE" "$CKPT_RECORD" <<'PYEOF'
import os
import re
import sys
from baselines.eval_utils import find_best_val_checkpoint

ckpt_dir, target_key, method_label, angle_str, out_record = sys.argv[1:6]
best_path = find_best_val_checkpoint(ckpt_dir)
basename = os.path.basename(best_path)
match = re.search(r"val_psnr=([0-9]+(?:\.[0-9]+)?)", basename)
if not match:
    raise SystemExit(
        f"[ERROR] Checkpoint được chọn cho mục tiêu {target_key} không chứa val_psnr hợp lệ: {best_path}"
    )
val_psnr = float(match.group(1))
print(
    f"[PREFLIGHT] target={target_key} method={method_label} angle={angle_str} "
    f"val_psnr={val_psnr:.4f} ckpt={best_path}"
)
with open(out_record, "w", encoding="utf-8") as fh:
    fh.write(best_path)
PYEOF

    RESOLVED_CKPT=$(cat "$CKPT_RECORD")
    if [ -z "$RESOLVED_CKPT" ] || [ ! -f "$RESOLVED_CKPT" ]; then
        echo "[ERROR] Không thể xác định tệp checkpoint hợp lệ cho mục tiêu $KEY: '$RESOLVED_CKPT'." >&2
        exit 1
    fi
    RESOLVED_ENTRIES+=("$KEY|$SCRIPT_NAME|$ANGLE|$METHOD_LABEL|$RESOLVED_CKPT")
    METHOD_ANGLE_SPECS+=("${METHOD_LABEL}:${ANGLE}")
done
echo "[OK] Tiền kiểm hoàn tất: toàn bộ ${#RESOLVED_ENTRIES[@]} checkpoint và thư mục dữ liệu đã sẵn sàng."

# ---------------- DANH SÁCH BỆNH NHÂN ĐÓNG BĂNG CHO 2 COHORT ----------------
# 4 bệnh nhân kiểm thử độc lập cũ theo split.md (tổng 757 lát cắt)
OLD_TEST_PATIENTS=("L058" "L064" "L094" "L107")
[ "${#OLD_TEST_PATIENTS[@]}" -eq 4 ] || { echo "[ERROR] OLD_TEST_PATIENTS phải có đúng 4 BN, thực tế: ${#OLD_TEST_PATIENTS[@]}" >&2; exit 1; }

# 40 bệnh nhân kiểm thử mở rộng đóng băng theo patients-new-40.csv (tổng 5,935 lát cắt)
EXT_TEST_PATIENTS=(
    "L181" "L183" "L185" "L186" "L187" "L188" "L193" "L196" "L203" "L209"
    "L210" "L212" "L213" "L216" "L218" "L219" "L220" "L221" "L228" "L229"
    "L231" "L232" "L234" "L235" "L237" "L238" "L241" "L244" "L248" "L250"
    "L251" "L257" "L260" "L266" "L267" "L269" "L273" "L277" "L288" "L299"
)
[ "${#EXT_TEST_PATIENTS[@]}" -eq 40 ] || { echo "[ERROR] EXT_TEST_PATIENTS phải có đúng 40 BN, thực tế: ${#EXT_TEST_PATIENTS[@]}" >&2; exit 1; }

# ---------------- KHAI BÁO VÀ LÀM SẠCH CSV ĐÍCH TRONG reports/hpc-uit-b3-multiseed/ ----------------
OUT_DIR="$REPO/reports/hpc-uit-b3-multiseed"
mkdir -p "$OUT_DIR"

if [ "$IS_FULL_ALL" -eq 1 ]; then
    CSV_PREFIX="b3"
else
    CSV_PREFIX="b3_subset"
fi
if [ -n "$B3_OUT_TAG" ]; then
    CLEAN_TAG="${B3_OUT_TAG#_}"
    CSV_PREFIX="${CSV_PREFIX}_${CLEAN_TAG}"
fi

CSV_AAPM="$OUT_DIR/${CSV_PREFIX}_aapm_per_slice_results.csv"
CSV_EXT40="$OUT_DIR/${CSV_PREFIX}_ext40_per_slice_results.csv"

# Chỉ xóa tệp CSV đích của cohort được chọn chạy để không ghi nối dữ liệu cũ và bảo toàn cohort còn lại
if [ "$RUN_AAPM" -eq 1 ]; then
    rm -f "$CSV_AAPM"
fi
if [ "$RUN_EXT40" -eq 1 ]; then
    rm -f "$CSV_EXT40"
fi

# Hàm chạy đánh giá trên một checkpoint đã chọn (hình học 64 views / 512 det / 256x256, SSIM float64)
run_b3_eval() {
    local COHORT_NAME="$1"
    local DICOM_DIR="$2"
    local CACHE_DIR="$3"
    local CSV_TARGET="$4"
    local METHOD_LABEL="$5"
    local SCRIPT_NAME="$6"
    local ANGLE="$7"
    local CKPT_FILE="$8"
    shift 8
    local PATIENTS=("$@")

    echo "================================================================================"
    echo "🎯 B3 EVAL: ${METHOD_LABEL} | Góc ${ANGLE}° | Cohort: ${COHORT_NAME} (${#PATIENTS[@]} BN)"
    echo "[INFO] Script: $SCRIPT_NAME"
    echo "[INFO] Checkpoint đã chọn (best val_psnr): $CKPT_FILE"
    echo "[INFO] CSV đích: $CSV_TARGET"
    echo "================================================================================"

    python -u "$SCRIPT_NAME" \
        --ckpt_path "$CKPT_FILE" \
        --dataset_type aapm \
        --cohort "$COHORT_NAME" \
        --dicom_dir "$DICOM_DIR" \
        --cache_dir "$CACHE_DIR" \
        --angle_range_deg "${ANGLE}.0" \
        --num_view 64 \
        --num_detectors 512 \
        --input_size 256 \
        --poisson_level 0 \
        --gaussian_level 0 \
        --batch_size 1 \
        --num_workers 4 \
        --test_patients "${PATIENTS[@]}" \
        --output_csv "$CSV_TARGET" \
        --job_id "$JOB_TAG" \
        --method "$METHOD_LABEL"
}

# ---------------- THỰC THI ĐÁNH GIÁ TRÊN CÁC COHORT ĐÃ CHỌN ----------------
if [ "$RUN_AAPM" -eq 1 ]; then
    echo "=== GIAI ĐOẠN 1: ĐÁNH GIÁ TRÊN COHORT aapm (4 BN CŨ, 757 LÁT/NHÓM) ==="
    for ENTRY in "${RESOLVED_ENTRIES[@]}"; do
        IFS='|' read -r _KEY SCRIPT_NAME ANGLE METHOD_LABEL CKPT_FILE <<< "$ENTRY"
        run_b3_eval \
            "aapm" \
            "$OLD_SPLIT_DIR/" \
            "$OLD_CACHE_DIR/" \
            "$CSV_AAPM" \
            "$METHOD_LABEL" \
            "$SCRIPT_NAME" \
            "$ANGLE" \
            "$CKPT_FILE" \
            "${OLD_TEST_PATIENTS[@]}"
    done
fi

if [ "$RUN_EXT40" -eq 1 ]; then
    echo "=== GIAI ĐOẠN 2: ĐÁNH GIÁ TRÊN COHORT aapm_ext (40 BN MỚI, 5,935 LÁT/NHÓM) ==="
    for ENTRY in "${RESOLVED_ENTRIES[@]}"; do
        IFS='|' read -r _KEY SCRIPT_NAME ANGLE METHOD_LABEL CKPT_FILE <<< "$ENTRY"
        run_b3_eval \
            "aapm_ext" \
            "$EXT_SPLIT_DIR/" \
            "$EXT_CACHE_DIR/" \
            "$CSV_EXT40" \
            "$METHOD_LABEL" \
            "$SCRIPT_NAME" \
            "$ANGLE" \
            "$CKPT_FILE" \
            "${EXT_TEST_PATIENTS[@]}"
    done
fi

# ---------------- HẬU KIỂM PYTHON: CỘT, SỐ DÒNG, PHÂN BỐ BN, TRÙNG KHÓA, NAN/INF ----------------
verify_b3_csv() {
    local COHORT_NAME="$1"
    local CSV_PATH="$2"
    shift 2
    local EXPECTED_GROUPS=("$@")

    python -u - "$COHORT_NAME" "$CSV_PATH" "${EXPECTED_GROUPS[@]}" <<'PYEOF'
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from data.split_guards import (
    EXPECTED_AAPM_EXT_PATIENT_SLICES,
    EXPECTED_AAPM_EXT_TEST_COUNT,
    EXPECTED_AAPM_SPLIT_COUNTS,
)

# Phân bố số lát cắt chuẩn cho 4 BN kiểm thử cũ (tổng 757 lát)
EXPECTED_AAPM_TEST_SLICES = {
    "L058": 210,
    "L064": 209,
    "L094": 136,
    "L107": 202,
}

cohort_name = sys.argv[1]
csv_path = Path(sys.argv[2])
expected_groups = set()
for spec in sys.argv[3:]:
    method_name, angle_str = spec.rsplit(":", 1)
    expected_groups.add((method_name, str(int(angle_str))))

expected_cols = ["method", "angle", "patient_id", "slice_idx", "psnr", "ssim", "rmse", "job_id"]

if cohort_name == "aapm":
    expected_patient_slices = EXPECTED_AAPM_TEST_SLICES
    expected_slices_per_group = EXPECTED_AAPM_SPLIT_COUNTS["test"]
elif cohort_name == "aapm_ext":
    expected_patient_slices = EXPECTED_AAPM_EXT_PATIENT_SLICES
    expected_slices_per_group = EXPECTED_AAPM_EXT_TEST_COUNT
else:
    raise SystemExit(f"[ERROR] Cohort không hợp lệ trong hậu kiểm: {cohort_name!r}")

if sum(expected_patient_slices.values()) != expected_slices_per_group:
    raise SystemExit("[ERROR] Bảng phân bố lát cắt kỳ vọng nội bộ không nhất quán.")

if not csv_path.is_file():
    raise SystemExit(f"[ERROR] Không tìm thấy tệp CSV đầu ra B3: {csv_path}")

expected_total_rows = len(expected_groups) * expected_slices_per_group
all_rows = []
seen_keys = set()
group_patient_counts = defaultdict(Counter)

with csv_path.open("r", encoding="utf-8", newline="") as fh:
    reader = csv.DictReader(fh)
    if reader.fieldnames != expected_cols:
        raise SystemExit(f"[ERROR] Sai cột CSV trong {csv_path}: {reader.fieldnames} != {expected_cols}")
    for line_no, row in enumerate(reader, start=2):
        for metric in ("psnr", "ssim", "rmse"):
            val = float(row[metric])
            if not math.isfinite(val):
                raise SystemExit(
                    f"[ERROR] Phát hiện giá trị không hữu hạn ({metric}={row[metric]}) tại {csv_path}:{line_no}"
                )
        angle_norm = str(int(round(float(row["angle"]))))
        slice_idx = int(float(row["slice_idx"]))
        key = (row["method"], angle_norm, row["patient_id"], slice_idx)
        if key in seen_keys:
            raise SystemExit(f"[ERROR] Trùng khóa lát cắt {key} trong {csv_path}:{line_no}")
        seen_keys.add(key)
        group_patient_counts[(row["method"], angle_norm)][row["patient_id"]] += 1
        all_rows.append(row)

if len(all_rows) != expected_total_rows:
    raise SystemExit(
        f"[ERROR] Tổng số dòng dữ liệu trong {csv_path}={len(all_rows)} != kỳ vọng {expected_total_rows}"
    )

if set(group_patient_counts.keys()) != expected_groups:
    raise SystemExit(
        f"[ERROR] Tập nhóm (method, angle) trong {csv_path}={sorted(group_patient_counts.keys())} "
        f"!= kỳ vọng {sorted(expected_groups)}"
    )

for grp, pcounts in sorted(group_patient_counts.items()):
    if dict(sorted(pcounts.items())) != dict(sorted(expected_patient_slices.items())):
        raise SystemExit(
            f"[ERROR] Nhóm {grp} trong {csv_path} có phân bố bệnh nhân không khớp chuẩn cohort '{cohort_name}': "
            f"{dict(sorted(pcounts.items()))}"
        )

print(
    f"[OK] Hậu kiểm CSV {cohort_name}: {len(all_rows)} dòng "
    f"({len(expected_groups)} nhóm x {expected_slices_per_group} lát, 0 trùng lặp, 0 NaN/Inf) -> {csv_path}"
)
PYEOF
}

if [ "$RUN_AAPM" -eq 1 ]; then
    verify_b3_csv "aapm" "$CSV_AAPM" "${METHOD_ANGLE_SPECS[@]}"
fi
if [ "$RUN_EXT40" -eq 1 ]; then
    verify_b3_csv "aapm_ext" "$CSV_EXT40" "${METHOD_ANGLE_SPECS[@]}"
fi

echo "[INFO] Hoàn tất đánh giá B3 multi-seed lúc $(date)"
exit 0
