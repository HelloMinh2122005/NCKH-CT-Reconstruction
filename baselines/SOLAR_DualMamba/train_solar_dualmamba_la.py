"""
================================================================================
SCRIPT HUẤN LUYỆN: SOLAR_DualMamba (LIMITED-ANGLE CT)
Second-Order Dual-Domain Newton-CG Unrolling with Angular Sinogram Bi-Mamba
and Image-Domain Swin-Window Regularizer.

Dự án: Nghiên cứu Tái tạo Ảnh Cắt lớp CT Góc Giới hạn (Limited-Angle CT Reconstruction)
Tác giả: MinhPD — Nhóm Nghiên cứu Tái tạo Ảnh Y tế (VNU-HCM UIT)
================================================================================
"""

import os
import sys
from pathlib import Path

# Đảm bảo thư mục gốc dự án luôn nằm trong sys.path để import các module data/ và baselines/
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import math
import time
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

# Tương thích PyTorch 2.6+
if hasattr(torch, "load"):
    _orig_torch_load = torch.load
    def _safe_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)
    torch.load = _safe_torch_load

# Import DataModule Factory và Mô hình SOLAR_DualMamba
from data.datamodule_factory import get_datamodule
from data.split_guards import assert_aapm_split_counts
from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA


def str2bool(value):
    """Chuyển chuỗi dòng lệnh ('true'/'1'/'yes' hoặc 'false'/'0'/'no') sang bool; báo lỗi nếu giá trị lạ."""
    if isinstance(value, bool):
        return value
    norm = str(value).strip().lower()
    if norm in ("true", "1", "yes"):
        return True
    if norm in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Giá trị boolean không hợp lệ: {value!r}")


class StepTimingCallback(getattr(pl, "Callback", object)):
    """
    Đo thời gian từng bước huấn luyện cho job smoke (chỉ bật khi --timing_report).
    Bỏ qua `warmup` bước đầu (khởi động CUDA/cuDNN), rồi lấy trung bình s/it và dự phóng phút/epoch.
    Ghi nhận: loss_sino ở step 0 (đối chiếu eps^2 của T-F2b), số bước loss không hữu hạn (T4), VRAM đỉnh.
    """

    def __init__(self, warmup: int = 10, steps_per_epoch: int = 8218):
        super().__init__()
        self.warmup = warmup                    # Số bước khởi động bị loại khỏi thống kê
        self.steps_per_epoch = steps_per_epoch  # Số bước mỗi epoch (batch=1: 8218 lát train)
        self.times = []                         # Thời gian (giây) của các bước sau khởi động
        self.nonfinite = 0                      # Số bước có loss NaN/Inf
        self.loss_sino_step0 = None             # loss_sino tại step 0
        self.loss_sino_all = []                 # loss_sino mọi bước (để lấy trung bình)
        self._t0 = None                         # Mốc thời gian bắt đầu bước hiện tại

    def record_step(self, batch_idx: int, dt: float, loss: float, loss_sino: float):
        """Ghi một bước: batch_idx (int), dt (giây), loss (float), loss_sino (float)."""
        if batch_idx >= self.warmup:
            self.times.append(dt)
        if not math.isfinite(loss):
            self.nonfinite += 1
        if batch_idx == 0:
            self.loss_sino_step0 = loss_sino
        self.loss_sino_all.append(loss_sino)

    def summary(self, pl_module=None) -> dict:
        """Trả về thống kê tổng hợp: s_per_it, proj_min_per_epoch, nonfinite_steps, loss_sino_step0, loss_sino_mean (kèm bộ chặn CG nếu có)."""
        s_per_it = sum(self.times) / max(len(self.times), 1)
        out = {
            "n_timed_steps": len(self.times),
            "s_per_it": s_per_it,
            "proj_min_per_epoch": s_per_it * self.steps_per_epoch / 60.0,  # Phút/epoch dự phóng
            "nonfinite_steps": self.nonfinite,
            "loss_sino_step0": self.loss_sino_step0,
            "loss_sino_mean": sum(self.loss_sino_all) / max(len(self.loss_sino_all), 1),
        }
        cg_solver = getattr(pl_module, "cg_solver", None) if pl_module is not None else None
        if cg_solver is not None:
            # Báo cáo số lần bộ chặn độ cong CG kích hoạt ở cả pha train và validation
            hits = int(getattr(cg_solver, "guard_hits", 0))
            checks = int(getattr(cg_solver, "guard_checks", 0))
            vhits = int(getattr(cg_solver, "guard_hits_eval", 0))
            vchecks = int(getattr(cg_solver, "guard_checks_eval", 0))
            out["cg_guard_hits"] = hits
            out["cg_guard_checks"] = checks
            out["cg_guard_rate"] = float(hits) / max(checks, 1)
            out["val_cg_guard_hits"] = vhits
            out["val_cg_guard_checks"] = vchecks
            out["val_cg_guard_rate"] = float(vhits) / max(vchecks, 1)
        return out

    @staticmethod
    def _sync():
        # Đồng bộ CUDA để thời gian đo không bị che bởi thực thi bất đồng bộ
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._sync()
        self._t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._sync()
        dt = time.perf_counter() - self._t0
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        ls = pl_module.last_loss_sino
        self.record_step(batch_idx, dt, float(loss.detach()), float(ls) if ls is not None else float("nan"))

    def on_train_end(self, trainer, pl_module):
        s = self.summary(pl_module)
        print("[TIMING] " + " ".join(f"{k}={v}" for k, v in s.items()))
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"[TIMING] peak_vram_mb={peak:.1f}")


def parse_args():
    """
    Khai báo và phân tích toàn bộ tham số dòng lệnh phục vụ huấn luyện SOLAR_DualMamba trên Limited-Angle CT.
    """
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình đột phá miền kép SOLAR_DualMamba trên Limited-Angle CT")
    
    # 1. Cấu hình Tập dữ liệu
    parser.add_argument(
        "--dataset_type", "--dataset_name",
        dest="dataset_type",
        type=str,
        choices=["aapm", "deeplesion", "lidc"],
        default="aapm",
        help="Lựa chọn tập dữ liệu huấn luyện: 'aapm', 'deeplesion' hoặc 'lidc' (mặc định: 'aapm')"
    )
    parser.add_argument(
        "--dicom_dir",
        type=str,
        default="/datastore/uittogether3/LuuTru/Thanhld/CT-Reconstruction/split/",
        help="Đường dẫn thư mục chứa ảnh DICOM (.IMA) gốc AAPM để làm Ground Truth"
    )
    parser.add_argument(
        "--dataset_dir", "--data_dir", "--cache_dir",
        dest="dataset_dir",
        type=str,
        default="/datastore/uittogether3/LuuTru/MinhPD/dataset/aapm/limited_angle/",
        help="Đường dẫn thư mục cache chứa dữ liệu đã sinh (.npy)"
    )
    parser.add_argument(
        "--train_patients",
        nargs="+",
        default=None,
        help="Danh sách mã bệnh nhân dùng cho tập huấn luyện (Train)"
    )
    parser.add_argument(
        "--val_patients",
        nargs="+",
        default=None,
        help="Danh sách mã bệnh nhân dùng cho tập kiểm định (Validation)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Kích thước mini-batch cho mỗi bước huấn luyện (mặc định = 1 lát cắt)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Số luồng CPU nạp dữ liệu song song qua DataLoader"
    )
    
    # 2. Cấu hình Hình học & Vật lý CT góc giới hạn (LA-CT Physics)
    parser.add_argument(
        "--angle_range_deg",
        type=float,
        default=90.0,
        help="Độ rộng cung quét góc giới hạn tính bằng độ (ví dụ: 120 độ)"
    )
    parser.add_argument(
        "--start_ang_deg",
        type=float,
        default=None,
        help="Góc quét bắt đầu tính bằng độ"
    )
    parser.add_argument(
        "--end_ang_deg",
        type=float,
        default=None,
        help="Góc quét kết thúc tính bằng độ"
    )
    parser.add_argument(
        "--num_view",
        type=int,
        default=64,
        help="Số góc chiếu (views) trong dải góc giới hạn (64 views)"
    )
    parser.add_argument(
        "--num_detectors",
        type=int,
        default=512,
        help="Số lượng phần tử cảm biến trên thanh detector (512 detectors)"
    )
    parser.add_argument(
        "--input_size",
        type=int,
        default=256,
        help="Độ phân giải không gian ảnh đầu vào và đầu ra (256x256 pixel)"
    )
    parser.add_argument(
        "--feature_dim",
        type=int,
        default=48,
        help="Số kênh đặc trưng của khối điều hòa kép và khối Sinogram Mamba (mặc định = 48)"
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=8,
        help="Kích thước cửa sổ Window Attention của Swin Transformer (mặc định = 8x8)"
    )
    parser.add_argument(
        "--sino_loss_weight",
        type=float,
        default=0.1,
        help="Trọng số tổn thất tái tạo sinogram miền chiếu (mặc định = 0.1)"
    )
    
    # 3. Cấu hình Nhiễu
    parser.add_argument(
        "--poisson_level",
        type=float,
        default=0.0,
        help="Mức photon mô phỏng nhiễu Poisson"
    )
    parser.add_argument(
        "--gaussian_level",
        type=float,
        default=0.0,
        help="Độ lệch chuẩn mô phỏng nhiễu Gaussian"
    )
    parser.add_argument(
        "--use_precomputed",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        nargs="?",
        const=True,
        default=True,
        help="Đọc trực tiếp từ file cache .npy đã tính sẵn"
    )
    
    # 4. Siêu tham số SOLAR Bậc 2
    parser.add_argument(
        "--n_iterations",
        type=int,
        default=8,
        help="Số giai đoạn unrolling tối ưu bậc 2 của SOLAR (mặc định = 8 stages)"
    )
    parser.add_argument(
        "--cg_iters",
        type=int,
        default=4,
        help="Số bước lặp Conjugate Gradient Matrix-Free mỗi stage (mặc định = 4 steps)"
    )
    
    # 5. Cấu hình Huấn luyện
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=50,
        help="Tổng số epoch huấn luyện tối đa (mặc định = 50 epochs)"
    )
    parser.add_argument(
        "--lr", "--initial_lr",
        dest="initial_lr",
        type=float,
        default=1e-4,
        help="Tốc độ học ban đầu của bộ tối ưu Adam (mặc định = 1e-4)"
    )
    parser.add_argument(
        "--final_lr",
        type=float,
        default=1e-5,
        help="Tốc độ học tối thiểu trong lịch hạ Cosine Annealing (mặc định = 1e-5)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Hạt giống ngẫu nhiên phục vụ tái lập kết quả theo quyết định Q5 (mặc định = 42)"
    )
    
    # 6. Thư mục Checkpoint & Logging
    parser.add_argument(
        "--output_dir", "--checkpoints_dir",
        dest="output_dir",
        type=str,
        default="/datastore/uittogether3/LuuTru/MinhPD/saved_models/SOLAR_DualMamba/",
        help="Thư mục lưu trữ checkpoint trọng số mô hình (.ckpt)"
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="lightning_logs/SOLAR_DualMamba/",
        help="Thư mục lưu log TensorBoard"
    )
    parser.add_argument(
        "--resume_ckpt", "--resume_from_checkpoint",
        dest="resume_ckpt",
        type=str,
        default=None,
        help="Đường dẫn đến checkpoint .ckpt để tiếp tục huấn luyện (Resume Training)"
    )
    parser.add_argument(
        "--limit_train_batches",
        type=int,
        default=None,
        help="Số lượng batch huấn luyện tối đa mỗi epoch (phục vụ smoke test / debug)"
    )
    parser.add_argument(
        "--limit_val_batches",
        type=int,
        default=None,
        help="Số lượng batch kiểm định tối đa mỗi epoch (phục vụ smoke test / debug)"
    )
    parser.add_argument(
        "--ablate",
        type=str,
        choices=["none", "a", "b", "c", "d"],
        default="none",
        help="Cấu hình loại bỏ thành phần (ablation switch): none, a (bỏ sinogram), b (GD DC), c (conv sinogram), d (CNN regularizer)"
    )
    parser.add_argument(
        "--allow_custom_split",
        action="store_true",
        default=False,
        help="Cho phép bỏ qua kiểm tra số lát cắt chuẩn AAPM (8218/133) khi chạy smoke test nhỏ có chủ đích"
    )

    # 7. Công tắc cấu hình SOLAR v2 (mặc định của MỌI cờ dưới đây tái lập đúng v1)
    parser.add_argument(
        "--untie_regularizer",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="[v2 untie] Mỗi stage có khối điều hòa riêng (K bản sao) thay vì dùng chung (mặc định = false, như v1)"
    )
    parser.add_argument(
        "--scan_impl",
        type=str,
        choices=["python", "cuda"],
        default="python",
        help="[v2 fastscan] Bộ quét Bi-Mamba dọc trục góc: python (vòng lặp v1) hoặc cuda (selective_scan_fn)"
    )
    parser.add_argument(
        "--sino_target",
        type=str,
        choices=["measured", "consistent"],
        default="measured",
        help="[v2 sino-t] Mục tiêu loss sinogram: measured (y, v1) hoặc consistent (A_256 x_gt)"
    )
    parser.add_argument(
        "--sino_loss_norm",
        type=str,
        choices=["abs", "rel"],
        default="abs",
        help="[v2 sino-t] Chuẩn hóa loss sinogram: abs (MSE, v1) hoặc rel (sai số tương đối theo mẫu)"
    )
    parser.add_argument(
        "--val_metric_range",
        type=str,
        choices=["unit", "gt_minmax"],
        default="unit",
        help="[v2 hygiene] Dải động metric validation: unit (data_range=1, v1) hoặc gt_minmax (như metric test)"
    )
    parser.add_argument(
        "--cg_curv_guard",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="[v2 hygiene] Bật bộ chặn độ cong trong CG: kappa = max(pAp, eta*mu*||p||^2) (mặc định = false, như v1)"
    )
    parser.add_argument(
        "--cg_guard_eta",
        type=float,
        default=0.5,
        help="[v2 hygiene] Hệ số eta của bộ chặn độ cong (mặc định = 0.5)"
    )
    parser.add_argument(
        "--no_wd_on_scalars",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="[v2 hygiene] Không weight decay cho λ/μ, bias, norm, bảng bias vị trí (mặc định = false, như v1)"
    )
    parser.add_argument(
        "--timing_report",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Đo s/it, dự phóng phút/epoch, VRAM đỉnh, loss_sino ở step 0 và số bước NaN (phục vụ job smoke thời gian)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Thiết lập seed tái lập thực nghiệm theo quyết định Q5 (spec-1-decisions.md)
    pl.seed_everything(args.seed, workers=True)

    # Tính toán góc bắt đầu và kết thúc (radian)
    angle_range_deg = args.angle_range_deg
    if args.start_ang_deg is not None and args.end_ang_deg is not None:
        start_ang = np.deg2rad(args.start_ang_deg)
        end_ang = np.deg2rad(args.end_ang_deg)
    else:
        start_ang = np.deg2rad(-angle_range_deg / 2.0)
        end_ang = np.deg2rad(angle_range_deg / 2.0)

    # Chuẩn hóa setting tag
    setting_tag = f"limited_ang_{int(angle_range_deg)}deg_numview_{args.num_view}_size_{args.input_size}"
    if args.poisson_level > 0:
        setting_tag += f"_poisson_{int(args.poisson_level)}"
    else:
        setting_tag += "_noise_0"

    print("=" * 80)
    print("🚀 KHỞI ĐỘNG HUẤN LUYỆN KIẾN TRÚC ĐỘT PHÁ MIỀN KÉP: SOLAR_DualMamba")
    print("   (Dual-Domain Angular Sinogram Bi-Mamba + Newton-CG Swin Regularizer)")
    print(f"- Tập dữ liệu: {args.dataset_type.upper()} ({setting_tag})")
    print(f"- Dải góc quét: {angle_range_deg}° (Views: {args.num_view}, Detectors: {args.num_detectors})")
    print(f"- Kích thước ảnh: {args.input_size}x{args.input_size} | Unrolling Stages: {args.n_iterations}")
    print(f"- Số Epochs: {args.max_epochs} | Batch size: {args.batch_size} | CG iters: {args.cg_iters}")
    print(f"- Cấu hình Ablation (--ablate): {args.ablate}")
    # [v2] In các công tắc cấu hình để log của mỗi job ghi lại đầy đủ cấu hình đã chạy
    print(
        f"- Công tắc v2: untie_regularizer={args.untie_regularizer} | scan_impl={args.scan_impl} | "
        f"sino_target={args.sino_target} | sino_loss_norm={args.sino_loss_norm} | sino_loss_weight={args.sino_loss_weight}"
    )
    print(
        f"- Công tắc v2: val_metric_range={args.val_metric_range} | cg_curv_guard={args.cg_curv_guard} "
        f"(eta={args.cg_guard_eta}) | no_wd_on_scalars={args.no_wd_on_scalars}"
    )
    print(f"- Hạt giống ngẫu nhiên (seed): {args.seed} (pl.seed_everything)")
    print(f"- Thư mục Checkpoint: {args.output_dir}")
    print("=" * 80)

    # 1. Khởi tạo DataModule Factory
    datamodule = get_datamodule(
        dataset_type=args.dataset_type,
        dicom_dir=args.dicom_dir,
        cache_dir=args.dataset_dir,
        setting_tag=setting_tag,
        start_ang=start_ang,
        end_ang=end_ang,
        num_view=args.num_view,
        num_detectors=args.num_detectors,
        input_size=args.input_size,
        poisson_level=args.poisson_level,
        gaussian_level=args.gaussian_level,
        use_precomputed=args.use_precomputed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_patients=args.train_patients,
        val_patients=args.val_patients,
    )

    # 2. Khởi tạo Mô hình SOLAR_DualMamba
    model = SOLAR_DualMamba_LA(
        n_iterations=args.n_iterations,
        cg_iters=args.cg_iters,
        num_view=args.num_view,
        num_detectors=args.num_detectors,
        start_ang=start_ang,
        end_ang=end_ang,
        input_size=args.input_size,
        feature_dim=args.feature_dim,
        window_size=args.window_size,
        sino_loss_weight=args.sino_loss_weight,
        initial_lr=args.initial_lr,
        final_lr=args.final_lr,
        ablate=args.ablate,
        untie_regularizer=args.untie_regularizer,
        scan_impl=args.scan_impl,
        sino_target=args.sino_target,
        sino_loss_norm=args.sino_loss_norm,
        val_metric_range=args.val_metric_range,
        cg_curv_guard=args.cg_curv_guard,
        cg_guard_eta=args.cg_guard_eta,
        no_wd_on_scalars=args.no_wd_on_scalars,
    )
    # Tổng số tham số học được (in vào log để báo cáo số tham số của từng cấu hình)
    print(f"- Tổng số tham số huấn luyện: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    logger = TensorBoardLogger(
        save_dir=args.log_dir,
        name="SOLAR_DualMamba_LA",
    )
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir,
        filename="solar_dualmamba_la-{epoch:02d}-{val_psnr:.4f}-{val_ssim:.4f}",
        save_top_k=1,
        monitor="val_psnr",
        mode="max",
        save_last=True,
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks = [checkpoint_callback, lr_monitor]
    if args.timing_report:
        # Chỉ thêm callback đo thời gian khi được yêu cầu: chạy bình thường không đổi so với v1
        callbacks.append(StepTimingCallback(warmup=10, steps_per_epoch=8218))

    # 3. Khởi tạo PyTorch Lightning Trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )

    # Kiểm tra nghiêm ngặt số lượng lát cắt tập kiểm định (Validation) trên L110 (Q7)
    datamodule.setup("fit")
    # Kiểm tra nghiêm ngặt số lượng lát cắt AAPM (8218 train / 133 val) theo experiments/split.md (T0.6)
    if args.dataset_type.lower() == "aapm":
        assert_aapm_split_counts(datamodule, "fit", allow_custom_split=args.allow_custom_split)
    val_count = len(datamodule.val_dataset) if hasattr(datamodule, "val_dataset") and datamodule.val_dataset is not None else 0
    print(f"📊 Kiểm tra tập Validation (L110): {val_count} lát cắt được nạp.")
    if val_count == 0:
        raise RuntimeError(
            "CRITICAL ERROR: Tập kiểm định (Validation) tải được 0 lát cắt từ L110! "
            "Dừng ngay lập tức để không lưu checkpoint sai lệch (NO fallback)."
        )

    # 4. Bắt đầu quá trình huấn luyện
    trainer.fit(model, datamodule=datamodule, ckpt_path=args.resume_ckpt)
    
    # Đo và in lượng VRAM lớn nhất đã cấp phát trên GPU (CUDA Peak Memory)
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"🔥 Peak VRAM allocated: {peak_vram_mb:.2f} MB ({peak_vram_mb / 1024:.2f} GB)")

    print("\n🎉 Huấn luyện SOLAR_DualMamba hoàn thành thành công!")


if __name__ == "__main__":
    main()
