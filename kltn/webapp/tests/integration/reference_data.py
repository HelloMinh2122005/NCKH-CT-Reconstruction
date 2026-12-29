"""Số tham chiếu. LEGACY là số của khóa luận (hpc-uit:276245); bộ 100 lát chỉ để phát hiện lỗi."""

import csv

from tests.conftest import KLTN, WEBAPP

METHODS = ("FBP", "LEARN", "SOLAR_DualMamba")
# Ngưỡng theo TEST.md, không nới
TOL_PSNR, TOL_SSIM = 0.10, 0.002


def _legacy() -> dict:
    path = KLTN / "demo/config/reference_metrics.csv"
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return {(r["file_stem"], int(r["angle"]), r["demo_method"]): (float(r["psnr"]), float(r["ssim"]))
            for r in csv.DictReader(lines)}


LEGACY = _legacy()


def legacy_stems() -> list[str]:
    return sorted({k[0] for k in LEGACY})


def sample_rows() -> list[dict]:
    path = WEBAPP / "samples/manifest.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def samples_ref() -> dict:
    with open(WEBAPP / "samples/reference_metrics_100.csv", encoding="utf-8") as f:
        return {(r["file"], int(r["angle"]), r["method"]): (float(r["psnr"]), float(r["ssim"]))
                for r in csv.DictReader(f)}
