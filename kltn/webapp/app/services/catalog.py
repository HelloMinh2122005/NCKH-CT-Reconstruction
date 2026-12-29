"""100 lát có sẵn, nhãn tập của bệnh nhân và thông tin mô hình. Chỉ đọc, nạp một lần lúc khởi động."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath

import yaml

from app.config import Settings

# Câu hiện trên trang kết quả theo nhãn tập
SPLIT_TEXT = {
    "test": "Bệnh nhân này mô hình chưa từng học.",
    "ext40": "Bệnh nhân này mô hình chưa từng học.",
    "train": "Bệnh nhân này đã dùng để huấn luyện, nên kết quả có thể tốt hơn thực tế.",
    "val": "Bệnh nhân này đã dùng để chọn mô hình, nên kết quả có thể tốt hơn thực tế.",
    "unknown": "Chưa rõ lát này thuộc tập nào. Nếu mô hình đã học bệnh nhân này, kết quả có thể tốt hơn thực tế.",
}

METHOD_LABELS = {"fbp": "FBP", "learn": "LEARN", "solar": "SOLAR v2-F"}
# Khóa trong models.yaml → khóa ngắn dùng trong database, tên ảnh và API
METHOD_KEY = {"FBP": "fbp", "LEARN": "learn", "SOLAR_DualMamba": "solar"}


@dataclass(frozen=True)
class Sample:
    sample_id: str        # tên tệp bỏ đuôi, ví dụ L064_0091
    file: str
    patient: str
    slice_no: int         # InstanceNumber của DICOM
    split: str
    series_uid: str
    sha256: str
    index: int            # vị trí trong ảnh ghép thumbs.webp (10 cột × 10 hàng)

    @property
    def label(self) -> str:
        return f"{self.patient} · lát {self.slice_no}"


class Catalog:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.samples: dict[str, Sample] = {}
        manifest = settings.samples_dir / "manifest.csv"
        if manifest.exists():
            with open(manifest, encoding="utf-8") as f:
                for i, r in enumerate(csv.DictReader(f)):
                    sid = Path(r["file"]).stem
                    self.samples[sid] = Sample(sid, r["file"], r["patient"], int(r["instance_number"]),
                                               r["split"], r["series_uid"], r["sha256"], i)
        self._series: dict[str, dict] = {}
        split = settings.samples_dir / "patients_split.json"
        if split.exists():
            self._series = json.loads(split.read_text(encoding="utf-8"))["series"]
        self.models = self._load_models()

    def label_for_series(self, uid: str | None) -> tuple[str | None, str]:
        """(mã bệnh nhân, nhãn tập). Tra theo SeriesInstanceUID, KHÔNG tra theo mã bệnh nhân:
        dữ liệu cuộc thi 2016 có thể dùng cùng kiểu mã L… cho người khác."""
        hit = self._series.get(uid or "")
        return (hit["patient"], hit["split"]) if hit else (None, "unknown")

    def download_files(self) -> dict[str, Path]:
        """Các tệp mẫu cho tải về: 1 tệp .dcm và 2 tệp .npy."""
        files: dict[str, Path] = {}
        first = next(iter(self.samples.values()), None)
        if first:
            files[first.file] = self.settings.samples_dir / "dicom" / first.file
        for angle in (90, 120):
            name = f"L058_00000022_{angle}.npy"
            files[name] = self.settings.upload_examples_dir / name
        return {k: v for k, v in files.items() if v.is_file()}

    def _load_models(self) -> list[dict]:
        """Nguồn gốc mô hình cho cuối trang kết quả: tên checkpoint và mã job huấn luyện."""
        path = self.settings.registry_path
        if not path.exists():
            return []
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return [
            {
                "angle": int(angle),
                "method": METHOD_LABELS[METHOD_KEY[name]],
                "checkpoint": PurePosixPath(m["ckpt"]).name if m.get("ckpt") else "(mô hình giả để kiểm thử)",
                "train_job": m.get("train_job") or "không rõ",
            }
            for angle, methods in raw.get("angles", {}).items() for name, m in methods.items()
        ]
