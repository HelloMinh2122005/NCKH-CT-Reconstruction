"""INT-01, INT-02, INT-03, INT-06, INT-12, INT-13: số liệu phải khớp khóa luận và bộ tham chiếu."""

import csv
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from tests.conftest import KLTN, WEBAPP
from tests.integration.reference_data import (
    LEGACY, METHODS, TOL_PSNR, TOL_SSIM, legacy_stems, sample_rows, samples_ref,
)

pytestmark = pytest.mark.real


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(outputs, expected) -> None:
    """So từng (góc, phương pháp); gom mọi sai lệch rồi mới báo lỗi."""
    seen, bad = set(), []
    for o in outputs:
        assert o.error is None, (o.angle, o.method, o.error)
        ref = expected[o.angle, o.method]
        dp, ds = o.metrics["psnr"] - ref[0], o.metrics["ssim"] - ref[1]
        print(f"DELTA {o.angle} {o.method} dPSNR={dp:+.4f} dSSIM={ds:+.5f}")
        if abs(dp) > TOL_PSNR or abs(ds) > TOL_SSIM:
            bad.append((o.angle, o.method, round(dp, 4), round(ds, 5)))
        seen.add((o.angle, o.method))
    assert seen == set(expected)
    assert not bad, bad


def test_int01_checksums():
    reg = yaml.safe_load((KLTN / "demo/config/models.yaml").read_text(encoding="utf-8"))
    entries = [e for m in reg["angles"].values() for e in m.values()]
    assert len(entries) == 4
    for e in entries:
        assert sha(KLTN / e["ckpt"]) == e["sha256"]
    with open(KLTN / "demo/samples/manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120
    for r in rows:
        assert sha(KLTN / "demo/samples" / r["source_path"]) == r["sha256"]


@pytest.mark.parametrize("stem", legacy_stems())
def test_int02_matches_thesis(engine, stem):
    """Cổng bắt buộc: 20 lát × 2 góc × 3 phương pháp so với số của khóa luận (hpc-uit:276245)."""
    from demo.core.samples import load_sample
    from worker.engine import Case

    outs = []
    for angle in (90, 120):
        gt, sino, _ = load_sample(KLTN / "demo/samples", angle, stem)
        outs += list(engine.run(Case(sinos={angle: sino}, gt=gt)))
    compare(outs, {(a, m): LEGACY[stem, a, m] for a in (90, 120) for m in METHODS})


@pytest.mark.parametrize("angle", [90, 120])
def test_int03_fbp_matches_cache(engine, angle):
    import torch

    from demo.core.samples import load_sample

    for stem in legacy_stems():
        _, sino, fbp = load_sample(KLTN / "demo/samples", angle, stem)
        got = engine.fbp_ops[angle](sino.to(engine.device)).cpu()
        rel = float(torch.linalg.vector_norm(got - fbp) / torch.linalg.vector_norm(fbp))
        assert rel <= 5e-4, (stem, rel)


@pytest.mark.parametrize("name,stem", [("L058_203.dcm", "L058_FD_3_1.CT.00000022"),
                                       ("L058_181.dcm", "L058_FD_3_1.CT.00000105")])
def test_int06_dicom_path(engine, name, stem):
    import torch

    from demo.core.samples import load_sample

    path = WEBAPP / "var/test-dicom" / name
    assert path.exists(), "Chạy scripts/fetch_demo_dicom.py trước"
    case = engine.prepare_dicom(path)
    for angle in (90, 120):
        gt, sino, _ = load_sample(KLTN / "demo/samples", angle, stem)
        assert float((case.gt - gt).abs().max()) <= 1e-6
        rel = float(torch.linalg.vector_norm(case.sinos[angle].cpu() - sino) / torch.linalg.vector_norm(sino))
        print(f"DELTA sino {angle} {rel:.2e}")
        assert rel <= 1e-4
    for o in engine.run(case):
        ref = LEGACY[stem, o.angle, o.method]
        assert abs(o.metrics["psnr"] - ref[0]) <= TOL_PSNR, (o.angle, o.method, o.metrics, ref)


@pytest.mark.parametrize("name", [r["file"] for r in sample_rows()])
def test_int12_hundred_slices(engine, name):
    ref = samples_ref()
    compare(engine.run(engine.prepare_dicom(WEBAPP / "samples/dicom" / name)),
            {(a, m): ref[name, a, m] for a in (90, 120) for m in METHODS})


def test_int13_labels():
    import pydicom

    rows = sample_rows()
    split = json.loads((WEBAPP / "samples/patients_split.json").read_text(encoding="utf-8"))["series"]
    assert len(rows) == 100 and len(split) == 100
    pats = set()
    for r in rows:
        path = WEBAPP / "samples/dicom" / r["file"]
        assert sha(path) == r["sha256"]
        uid = str(pydicom.dcmread(path, stop_before_pixels=True).SeriesInstanceUID)
        assert split[uid]["patient"] == r["patient"] and split[uid]["split"] == r["split"]
        assert r["split"] in ("test", "ext40")
        pats.add(r["patient"])
    assert len(pats) == 44
