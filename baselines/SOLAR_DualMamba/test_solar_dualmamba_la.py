"""
================================================================================
SCRIPT ĐÁNH GIÁ: SOLAR_DualMamba (LIMITED-ANGLE CT)
Second-Order Dual-Domain Newton-CG Unrolling with Angular Sinogram Bi-Mamba
and Image-Domain Swin-Window Regularizer.

Dự án: Nghiên cứu Tái tạo Ảnh Cắt lớp CT Góc Giới hạn (Limited-Angle CT Reconstruction)
Tác giả: MinhPD — Nhóm Nghiên cứu Tái tạo Ảnh Y tế (VNU-HCM UIT)
================================================================================
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import numpy as np
import torch
import pytorch_lightning as pl

# Tương thích PyTorch 2.6+
if hasattr(torch, "load"):
    _orig_torch_load = torch.load
    def _safe_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)
    torch.load = _safe_torch_load

from data.datamodule_factory import get_datamodule
from data.split_guards import assert_aapm_split_counts
from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA
from baselines.eval_utils import find_best_val_checkpoint, run_slice_by_slice_evaluation

# Danh sách 55 bệnh nhân huấn luyện AAPM đóng băng theo split.md (dùng khi chạy --split val mà không truyền --train_patients)
_FROZEN_AAPM_TRAIN_55 = [
    "L004", "L006", "L012", "L014", "L019", "L024", "L027", "L030", "L033", "L035",
    "L036", "L043", "L044", "L045", "L048", "L049", "L056", "L057", "L071", "L072",
    "L075", "L077", "L079", "L081", "L082", "L111", "L113", "L114", "L116", "L121",
    "L123", "L125", "L127", "L129", "L131", "L133", "L134", "L136", "L138", "L143",
    "L144", "L145", "L147", "L148", "L150", "L154", "L160", "L163", "L166", "L170",
    "L171", "L172", "L175", "L178", "L179",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Kiểm thử và đánh giá mô hình đột phá miền kép SOLAR_DualMamba trên Limited-Angle CT")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Đường dẫn đến tệp trọng số checkpoint (.ckpt) hoặc thư mục chứa checkpoint để tự động chọn best val_psnr")
    parser.add_argument("--dataset_type", type=str, default="aapm", choices=["aapm", "deeplesion", "lidc"])
    parser.add_argument("--dicom_dir", type=str, default="/datastore/uittogether3/LuuTru/Thanhld/CT-Reconstruction/split/")
    parser.add_argument("--cache_dir", type=str, default="/datastore/uittogether3/LuuTru/MinhPD/dataset/aapm/limited_angle/")
    parser.add_argument("--angle_range_deg", type=float, default=90.0)
    parser.add_argument("--num_view", type=int, default=64)
    parser.add_argument("--num_detectors", type=int, default=512)
    parser.add_argument("--input_size", type=int, default=256)
    parser.add_argument("--poisson_level", type=float, default=0.0)
    parser.add_argument("--gaussian_level", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--test_patients",
        nargs="+",
        default=["L058", "L064", "L094", "L107"],
        help="Mã bệnh nhân kiểm thử độc lập (mặc định: L058 L064 L094 L107 theo split.md)"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Đường dẫn tệp CSV lưu kết quả đánh giá chi tiết theo từng lát cắt"
    )
    parser.add_argument(
        "--job_id",
        type=str,
        default=None,
        help="Mã Slurm Job ID phục vụ truy xuất nguồn gốc (mặc định: lấy từ biến môi trường SLURM_JOB_ID)"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="SOLAR_DualMamba",
        help="Tên phương pháp đánh giá (mặc định: SOLAR_DualMamba)"
    )
    parser.add_argument(
        "--ablate",
        type=str,
        choices=["none", "a", "b", "c", "d"],
        default="none",
        help="Cấu hình loại bỏ thành phần (ablation switch): none, a, b, c, d"
    )
    parser.add_argument(
        "--n_iterations",
        type=int,
        default=8,
        help="Số giai đoạn unrolling tối ưu bậc 2 của SOLAR (mặc định = 8 stages)"
    )
    parser.add_argument(
        "--scan_impl",
        type=str,
        choices=["python", "cuda"],
        default=None,
        help="[v2 fastscan] Ghi đè bộ quét Bi-Mamba khi nạp checkpoint (chỉ áp dụng khi truyền cờ; trọng số không đổi)"
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["test", "val"],
        default="test",
        help="Phân chia dữ liệu cần đánh giá: 'test' (4 bệnh nhân, mặc định) hoặc 'val' (L110, rescore theo metrics-decision.md)"
    )
    parser.add_argument(
        "--val_patients",
        nargs="+",
        default=["L110"],
        help="Mã bệnh nhân kiểm định khi --split val (mặc định: L110 theo split.md)"
    )
    parser.add_argument(
        "--train_patients",
        nargs="+",
        default=None,
        help="Danh sách bệnh nhân train truyền vào dm.setup('fit') khi --split val (mặc định dùng 55 BN chuẩn AAPM)"
    )
    parser.add_argument(
        "--allow_custom_split",
        action="store_true",
        default=False,
        help="Cho phép bỏ qua kiểm tra số lát cắt chuẩn AAPM (757) khi chạy smoke test nhỏ có chủ đích"
    )
    # [2026-12-07 A2.3] Tham số chọn cohort kiểm thử AAPM (mặc định 'aapm' = 4 BN/757 lát)
    parser.add_argument(
        "--cohort",
        type=str,
        choices=["aapm", "aapm_ext"],
        default="aapm",
        help="Tên cohort kiểm thử AAPM: 'aapm' (4 BN/757 lát, mặc định) hoặc 'aapm_ext' (40 BN/5935 lát)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # In thông tin Git commit phục vụ kiểm chứng nguồn gốc
    try:
        import subprocess
        git_hash = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        git_hash = "<unknown>"
    print(f"[INFO] Git rev-parse HEAD: {git_hash}")

    job_id = args.job_id or os.environ.get("SLURM_JOB_ID", "local")
    print(f"[INFO] Slurm Job ID: {job_id}")

    angle_range_deg = args.angle_range_deg
    start_ang = np.deg2rad(-angle_range_deg / 2.0)
    end_ang = np.deg2rad(angle_range_deg / 2.0)

    # Lựa chọn checkpoint: nếu truyền vào thư mục hoặc không truyền, tự động tìm best val_psnr
    if args.ckpt_path is None or os.path.isdir(args.ckpt_path):
        search_dir = args.ckpt_path if args.ckpt_path else os.path.join(PROJECT_ROOT, f"saved_models/SOLAR_DualMamba_{int(angle_range_deg)}")
        ckpt_path = find_best_val_checkpoint(search_dir)
    else:
        ckpt_path = args.ckpt_path

    setting_tag = f"limited_ang_{int(angle_range_deg)}deg_numview_{args.num_view}_size_{args.input_size}"
    if args.poisson_level > 0:
        setting_tag += f"_poisson_{int(args.poisson_level)}"
    else:
        setting_tag += "_noise_0"

    print("=" * 80)
    print("🔍 ĐÁNH GIÁ MÔ HÌNH ĐỘT PHÁ MIỀN KÉP: SOLAR_DualMamba (Sinogram Bi-Mamba + Newton-CG Swin)")
    print(f"- Tệp checkpoint: {ckpt_path}")
    print(f"- Tập dữ liệu: {args.dataset_type.upper()} | Dải góc: {angle_range_deg}° (Views: {args.num_view})")
    if args.split == "val":
        print(f"- Phân chia đánh giá: VAL ({args.val_patients})")
    else:
        print(f"- Bệnh nhân kiểm thử: {args.test_patients}")
    if args.output_csv:
        print(f"- File CSV xuất kết quả per-slice: {args.output_csv}")
    print("=" * 80)

    dm_kwargs = dict(
        dataset_type=args.dataset_type,
        dicom_dir=args.dicom_dir,
        cache_dir=args.cache_dir,
        setting_tag=setting_tag,
        start_ang=start_ang,
        end_ang=end_ang,
        num_view=args.num_view,
        num_detectors=args.num_detectors,
        input_size=args.input_size,
        poisson_level=args.poisson_level,
        gaussian_level=args.gaussian_level,
        use_precomputed=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        test_patients=args.test_patients,
    )
    if args.split == "val":
        # Khi đánh giá L110 trên tập val qua dm.setup('fit'), truyền 55 BN train chuẩn nếu không chỉ định
        train_patients = args.train_patients
        if train_patients is None and args.dataset_type.lower() == "aapm":
            train_patients = list(_FROZEN_AAPM_TRAIN_55)
        dm_kwargs["train_patients"] = train_patients
        dm_kwargs["val_patients"] = args.val_patients

    dm = get_datamodule(**dm_kwargs)
    if args.split == "val":
        # Kiểm tra nghiêm ngặt số lát cắt AAPM (8218 train / 133 val L110) ngay sau setup("fit")
        dm.setup("fit")
        if args.dataset_type.lower() == "aapm":
            assert_aapm_split_counts(dm, "fit", allow_custom_split=args.allow_custom_split, cohort=args.cohort)
            if not args.allow_custom_split and len(dm.val_dataset) != 133:
                raise AssertionError(f"Kỳ vọng đúng 133 lát cắt val L110, thực tế: {len(dm.val_dataset)}")
    else:
        # Kiểm tra nghiêm ngặt số lượng lát cắt tập kiểm thử AAPM (757 lát) ngay sau setup("test") (T0.6)
        dm.setup("test")
        if args.dataset_type.lower() == "aapm":
            assert_aapm_split_counts(dm, "test", allow_custom_split=args.allow_custom_split, cohort=args.cohort)

    # Thiết lập tham số truyền vào load_from_checkpoint
    load_kwargs = {
        "num_view": args.num_view,
        "num_detectors": args.num_detectors,
        "start_ang": start_ang,
        "end_ang": end_ang,
        "input_size": args.input_size,
    }
    # Chỉ truyền ablate khi người dùng truyền cờ --ablate trên dòng lệnh (U8)
    if any(arg == "--ablate" or arg.startswith("--ablate=") for arg in sys.argv):
        load_kwargs["ablate"] = args.ablate
    # Chỉ truyền n_iterations khi người dùng truyền cờ --n_iterations trên dòng lệnh
    if any(arg == "--n_iterations" or arg.startswith("--n_iterations=") for arg in sys.argv):
        load_kwargs["n_iterations"] = args.n_iterations
    # [v2] Chỉ ghi đè scan_impl khi người dùng truyền cờ; trọng số không đổi nên checkpoint v1 nạp được với cả hai giá trị
    if args.scan_impl is not None:
        load_kwargs["scan_impl"] = args.scan_impl

    model = SOLAR_DualMamba_LA.load_from_checkpoint(
        ckpt_path,
        **load_kwargs,
    )
    model.eval()

    # Thực hiện đánh giá chi tiết theo từng lát cắt và xuất CSV nếu có yêu cầu
    if args.output_csv:
        eval_kwargs = dict(
            model=model,
            datamodule=dm,
            method_name=args.method,
            angle_deg=angle_range_deg,
            output_csv=args.output_csv,
            job_id=job_id,
            dataset_type=args.dataset_type,
            allow_custom_split=args.allow_custom_split,
            cohort=args.cohort,
        )
        if args.split != "test":
            eval_kwargs["split"] = args.split
        run_slice_by_slice_evaluation(**eval_kwargs)
    else:
        trainer = pl.Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
        )
        if args.split == "val":
            val_results = trainer.validate(model, datamodule=dm)
            print("\n📊 KẾT QUẢ ĐÁNH GIÁ VALIDATION (SOLAR_DualMamba):")
            print(val_results)
        else:
            test_results = trainer.test(model, datamodule=dm)
            print("\n📊 KẾT QUẢ ĐÁNH GIÁ ĐỊNH LƯỢNG (SOLAR_DualMamba):")
            print(test_results)


if __name__ == "__main__":
    main()
