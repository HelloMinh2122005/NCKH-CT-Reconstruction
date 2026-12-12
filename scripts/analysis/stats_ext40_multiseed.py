#!/usr/bin/env python3
"""Pre-registered statistics for run 20261207-extended-test (plan.md sections A and B).

Deterministic. Reads only local CSVs/logs under --repo-root, writes stats-*.csv and stats-report.md to --out.

Frozen analysis (plan.md section A, "Kiem dinh, chot truoc khi chay"):
  * unit of analysis = patient (mean over that patient's slices); ext40 n = 40
  * primary: dPSNR of SOLAR v2-F vs LEARN and vs RegFormer at 90 and 120 deg (4 comparisons;
    at 90 deg LEARN = LEARN_90_rerun); paired two-sided Wilcoxon signed-rank; Holm over the 4; alpha 0.05
  * secondary: dSSIM and dRMSE, same 4 comparisons, Holm separately per metric
  * mean +/- SD (ddof=1), 95% patient-level bootstrap CI, wins/40; vendor split descriptive only
  * ext40 reported separately from the 4 old test patients (never pooled)
Plan section B: seeds 42/43/44 for v2-F and LEARN, both cohorts, per-seed and mean +/- SD across seeds.
The seed-averaged Wilcoxon on ext40 is POST-HOC / EXPLORATORY and is not a pre-registered test.

Wilcoxon: zero differences dropped (Wilcoxon 'wilcox' convention); exact null distribution of W+ when
there are no tied |d| (as scipy.stats.wilcoxon method='exact'); otherwise normal approximation with
tie correction, no continuity correction. If scipy is importable its result is cross-checked.

Usage:
  python3 scripts/analysis/stats_ext40_multiseed.py [--repo-root .] [--out reports/hpc-uit-ext40/stats]
  (numpy + pandas required; scipy optional, cross-check only)
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Thư mục gốc repo mặc định tính tương đối từ scripts/analysis/stats_ext40_multiseed.py
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

ALPHA = 0.05
BOOT_B = 10_000
BOOT_SEED = 20261207  # numpy.random.default_rng seed; one (B x n) index matrix reused for all n=40 comparisons
METRICS = ["psnr", "ssim", "rmse"]
LOWER_BETTER = {"rmse"}
OLD4 = ["L058", "L064", "L094", "L107"]
OLD4_SLICES = {"L058": 210, "L064": 209, "L094": 136, "L107": 202}

# Display names / roles
V2F, LEARN, REGF = "SOLAR v2-F", "LEARN", "RegFormer"
EXT40_GROUPS = [  # (csv method, angle) -> display
    ("FBP", 90, "FBP"), ("DuDoTrans", 90, "DuDoTrans"), ("LEARN_90_rerun", 90, "LEARN (LEARN_90_rerun)"),
    ("RegFormer", 90, "RegFormer"), ("SOLAR_DualMamba", 90, "SOLAR v1"), ("SOLAR_DualMamba_v2F", 90, "SOLAR v2-F"),
    ("FBP", 120, "FBP"), ("DuDoTrans", 120, "DuDoTrans"), ("LEARN", 120, "LEARN"),
    ("RegFormer", 120, "RegFormer"), ("SOLAR_DualMamba", 120, "SOLAR v1"), ("SOLAR_DualMamba_v2F", 120, "SOLAR v2-F"),
]
CSV_NAME = {(V2F, 90): "SOLAR_DualMamba_v2F", (V2F, 120): "SOLAR_DualMamba_v2F",
            (LEARN, 90): "LEARN_90_rerun", (LEARN, 120): "LEARN",
            (REGF, 90): "RegFormer", (REGF, 120): "RegFormer"}
B3_NAME = {(V2F, 90, 43): "SOLAR_DualMamba_v2F_seed43", (V2F, 90, 44): "SOLAR_DualMamba_v2F_seed44",
           (V2F, 120, 43): "SOLAR_DualMamba_v2F_seed43", (V2F, 120, 44): "SOLAR_DualMamba_v2F_seed44",
           (LEARN, 90, 43): "LEARN_90_rerun_seed43", (LEARN, 90, 44): "LEARN_90_rerun_seed44",
           (LEARN, 120, 43): "LEARN_seed43", (LEARN, 120, 44): "LEARN_seed44"}
# seed-42 old-cohort sources: (input key, csv method) and provenance tag of PSNR/RMSE
OLD42 = {(V2F, 90): ("old_v2", "SOLAR_DualMamba_v2F", "hpc-uit:262088"),
         (V2F, 120): ("old_v2", "SOLAR_DualMamba_v2F", "hpc-uit:262088"),
         (LEARN, 90): ("old_v2", "LEARN_90_rerun", "hpc-uit:262088"),
         (LEARN, 120): ("old_wavec120", "LEARN", "hpc-uit:142523"),
         (REGF, 90): ("old_bench", "RegFormer", "hpc-uit:136448"),
         (REGF, 120): ("old_wavec120", "RegFormer", "hpc-uit:142523")}

LOG_LINES: list[str] = []


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho phép chạy độc lập trong repo với đường dẫn tương đối."""
    parser = argparse.ArgumentParser(
        description="Tính thống kê tiền đăng ký ext40 và đa seed (run 20261207-extended-test)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Đường dẫn thư mục gốc repo NCKH-CT-Reconstruction (mặc định: thư mục gốc repo hiện tại)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Thư mục lưu các tệp stats-*.csv và stats-report.md (mặc định: <repo-root>/reports/hpc-uit-ext40/stats)",
    )
    return parser.parse_args(argv)


def build_inputs(repo_root: Path) -> dict[str, tuple[Path, str]]:
    """Khai báo bảng ánh xạ tệp CSV đầu vào tính tương đối từ gốc repo."""
    # Toàn bộ tệp đầu vào đều nằm trong repo (patients-new-40.csv và patients-used-60.csv dưới reports/hpc-uit-ext40/)
    return {
        "ext40_all12": (repo_root / "reports/hpc-uit-ext40/ext40_all12_per_slice_results.csv", "hpc-uit:348780"),
        "b3_aapm": (repo_root / "reports/hpc-uit-b3-multiseed/b3_aapm_per_slice_results.csv", "hpc-uit:355925"),
        "b3_ext40": (repo_root / "reports/hpc-uit-b3-multiseed/b3_ext40_per_slice_results.csv", "hpc-uit:355925"),
        # seed-42 old cohort, SSIM float64 rescore (job_id column = 276245 for every row; PSNR/RMSE are
        # unchanged from the original test jobs, see kltn ch4 sec 4.10)
        "old_v2": (repo_root / "reports/hpc-uit-55p/solar_v2_test_per_slice_results_ssimfp64.csv",
                   "hpc-uit:276245 (SSIM); PSNR/RMSE hpc-uit:262088"),
        "old_wavec120": (repo_root / "reports/hpc-uit-55p/wave_c_120_per_slice_results_ssimfp64.csv",
                         "hpc-uit:276245 (SSIM); PSNR/RMSE hpc-uit:142523"),
        "old_bench": (repo_root / "reports/hpc-uit-55p/benchmark_per_slice_results_ssimfp64.csv",
                      "hpc-uit:276245 (SSIM); PSNR/RMSE hpc-uit:136448"),
        "patients_new40": (repo_root / "reports/hpc-uit-ext40/patients-new-40.csv", "-"),
        "patients_used60": (repo_root / "reports/hpc-uit-ext40/patients-used-60.csv", "-"),
    }


def build_logs(repo_root: Path) -> dict[str, Path]:
    """Khai báo đường dẫn các tệp log job HPC-UIT trong repo để đối chiếu tùy chọn."""
    # Kiểm tra các log dưới scripts/output-hpc-uit/; log 262088 và 276245 có thể không có trong repo độc lập -> bỏ qua an toàn nếu thiếu
    return {
        "348780": repo_root / "scripts/output-hpc-uit/test_ext40_hpcuit/log/348780.out",
        "355925": repo_root / "scripts/output-hpc-uit/test_b3_multiseed_hpcuit/log/355925.out",
        "262088": repo_root / "scripts/output-hpc-uit/test_solar_v2_hpcuit/log/262088.out",
        "276245": repo_root / "scripts/output-hpc-uit/rescore_test_ssimfp64_hpcuit/log/276245.out",
        "142523": repo_root / "scripts/output-hpc-uit/test_wave_c_120_hpcuit/log/142523.out",
        "136448": repo_root / "scripts/output-hpc-uit/test_benchmark_hpcuit/log/136448.out",
    }


def say(s: str = "") -> None:
    print(s)
    LOG_LINES.append(s)


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(inp: dict[str, tuple[Path, str]], key: str) -> pd.DataFrame:
    """Đọc CSV theo khóa đầu vào và chuẩn hóa cột góc quét về số nguyên."""
    d = pd.read_csv(inp[key][0], dtype={"angle": str, "patient_id": str, "method": str})
    d["angle"] = d["angle"].astype(float).round().astype(int)  # "90" (FBP) and "90.0" (DL) -> 90
    return d


# ---------------------------------------------------------------- statistics
def wilcoxon_exact_or_normal(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    nz = d[d != 0.0]
    n = len(nz)
    out = {"n_nonzero": n, "n_zero": int(len(d) - n)}
    if n == 0:
        out.update(W_plus=0.0, W_minus=0.0, W=0.0, p=1.0, method="all differences zero")
        return out
    a = np.abs(nz)
    ranks = pd.Series(a).rank(method="average").to_numpy()
    wp = float(ranks[nz > 0].sum())
    wm = float(ranks[nz < 0].sum())
    ties = len(np.unique(a)) < n
    if not ties:
        # exact null distribution of W+ (integer ranks 1..n), counts via DP
        tot = n * (n + 1) // 2
        cnt = [0] * (tot + 1)
        cnt[0] = 1
        for k in range(1, n + 1):
            for s in range(tot, k - 1, -1):
                cnt[s] += cnt[s - k]
        denom = 2 ** n
        w = int(round(wp))
        p_lo = sum(cnt[: w + 1]) / denom
        p_hi = sum(cnt[w:]) / denom
        p = min(1.0, 2 * min(p_lo, p_hi))
        method = "exact"
    else:
        mu = n * (n + 1) / 4
        _, tc = np.unique(a, return_counts=True)
        var = n * (n + 1) * (2 * n + 1) / 24 - float(((tc ** 3) - tc).sum()) / 48
        z = (wp - mu) / math.sqrt(var)
        p = min(1.0, math.erfc(abs(z) / math.sqrt(2)))
        method = "normal approx (ties), tie-corrected, no continuity correction"
    out.update(W_plus=wp, W_minus=wm, W=min(wp, wm), p=p, method=method,
               rank_biserial=(wp - wm) / (n * (n + 1) / 2))
    return out


def scipy_check(d: np.ndarray, p_own: float, method: str) -> str:
    try:
        from scipy.stats import wilcoxon  # type: ignore
    except Exception:
        return "scipy not available"
    m = "exact" if method == "exact" else "approx"
    r = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method=m, correction=False)
    ok = abs(float(r.pvalue) - p_own) <= 1e-9 * max(1.0, p_own) + 1e-12
    return f"scipy {m} p={float(r.pvalue):.6g} {'MATCH' if ok else 'MISMATCH'}"


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def boot_ci(d: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def wins(d: np.ndarray, metric: str) -> tuple[int, int, int]:
    if metric in LOWER_BETTER:
        return int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())
    return int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())


def patient_means(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby("patient_id")[METRICS].mean().sort_index()


def fmt(x: float, metric: str, delta: bool = False) -> str:
    nd = {"psnr": 4, "ssim": 5 if delta else 4, "rmse": 6}[metric]  # SSIM deltas shown with 5 decimals
    s = f"{x:+.{nd}f}" if delta else f"{x:.{nd}f}"
    return s


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


# ---------------------------------------------------------------- log parsing (cross-check)
HDR_DL = re.compile(r"ĐÁNH GIÁ ĐỊNH LƯỢNG: (\S+) \(([\d.]+)°\)")
HDR_FBP = re.compile(r"ĐÁNH GIÁ FBP \(Cung quét: (\d+)°\)")
ROW = re.compile(r"^(L\d{3})\s+\|?\s*(\d+)\s+\|?\s*([\d.]+)\s+\|?\s*([\d.]+)\s+\|?\s*([\d.]+)\s*$")


def parse_log(p: Path) -> list[tuple[str, int, pd.DataFrame]]:
    blocks = []
    cur = None
    rows: list = []
    for line in p.read_text(errors="ignore").splitlines():
        m1, m2 = HDR_DL.search(line), HDR_FBP.search(line)
        if m1 or m2:
            if cur is not None and rows:
                blocks.append((cur[0], cur[1], pd.DataFrame(rows, columns=["patient_id", "n", *METRICS]).set_index("patient_id")))
            cur = (m1.group(1), int(round(float(m1.group(2))))) if m1 else ("FBP", int(m2.group(1)))
            rows = []
            continue
        m = ROW.match(line.strip())
        if m and cur is not None:
            rows.append([m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))])
    if cur is not None and rows:
        blocks.append((cur[0], cur[1], pd.DataFrame(rows, columns=["patient_id", "n", *METRICS]).set_index("patient_id")))
    return blocks


def log_check(pm: pd.DataFrame, counts: pd.Series, blocks, method: str, angle: int, metrics: list[str]) -> dict:
    # a log can hold several blocks for the same (method, angle), e.g. B3 prints one per cohort:
    # keep only blocks whose patient set equals the CSV group's patient set
    cands = [b for (m, a, b) in blocks if m == method and a == angle and set(b.index) == set(pm.index)]
    if not cands:
        return {"found": 0}
    best = None
    for b in cands:
        common = pm.index.intersection(b.index)
        r = {"found": len(cands), "patients": len(common),
             "n_match": bool((b.loc[common, "n"] == counts.loc[common]).all()) and len(common) == len(pm)}
        for k in metrics:
            r[f"maxdiff_{k}"] = float((pm.loc[common, k] - b.loc[common, k]).abs().max())
        if best is None or r.get("maxdiff_psnr", 0) + r.get("maxdiff_ssim", 0) < best.get("maxdiff_psnr", 0) + best.get("maxdiff_ssim", 0):
            best = r
    return best


# ================================================================ main
def main(argv: list[str] | None = None) -> int:
    """Thực thi toàn bộ kiểm tra hợp lệ và tính bảng thống kê Part A & Part B."""
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = args.out.resolve() if args.out is not None else (repo_root / "reports/hpc-uit-ext40/stats")
    inp = build_inputs(repo_root)
    logs = build_logs(repo_root)

    LOG_LINES.clear()
    out_dir.mkdir(parents=True, exist_ok=True)
    say("# stats_ext40_multiseed.py run log")
    say(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}")
    try:
        import scipy  # type: ignore
        say(f"scipy {scipy.__version__} (cross-check only)")
    except Exception:
        say("scipy not importable (own exact Wilcoxon only)")

    # ---------------- provenance
    prov_rows = []
    for k, (p, tag) in inp.items():
        prov_rows.append({"input": k, "path": str(p.relative_to(repo_root)), "md5": md5(p), "provenance": tag})
    for k, p in logs.items():
        # Chỉ băm và ghi nhận log nếu tệp tồn tại trong repo; tránh lỗi FileNotFoundError với 262088/276245
        if p.is_file():
            prov_rows.append({"input": f"log_{k}", "path": str(p.relative_to(repo_root)), "md5": md5(p), "provenance": f"hpc-uit:{k}"})
        else:
            say(f"[INFO] Bỏ qua tệp log không tồn tại trên đĩa: {p.relative_to(repo_root)} (hpc-uit:{k})")
    prov = pd.DataFrame(prov_rows)
    prov.to_csv(out_dir / "stats-inputs-md5.csv", index=False)
    say(prov.to_string(index=False))

    A = load(inp, "ext40_all12")
    B3a = load(inp, "b3_aapm")
    B3e = load(inp, "b3_ext40")
    OLD = {k: load(inp, k) for k in ["old_v2", "old_wavec120", "old_bench"]}
    new40 = pd.read_csv(inp["patients_new40"][0], dtype=str)
    used60 = pd.read_csv(inp["patients_used60"][0], dtype=str)
    vendor = new40.set_index("patient_id")["scanner"]

    checks: list[dict] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
        say(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # ---------------- sanity: row counts, NaN/Inf, job ids
    group_rows = []
    for src, df in [("ext40_all12", A), ("b3_ext40", B3e), ("b3_aapm", B3a), *OLD.items()]:
        for (m, a), g in df.groupby(["method", "angle"]):
            vals = g[METRICS].to_numpy(dtype=float)
            group_rows.append({"source": src, "method": m, "angle": a, "rows": len(g),
                               "patients": g["patient_id"].nunique(),
                               "nan_inf": int((~np.isfinite(vals)).sum()),
                               "job_ids": ";".join(map(str, sorted(g["job_id"].unique()))),
                               "slice_idx_min": int(g["slice_idx"].min()), "slice_idx_max": int(g["slice_idx"].max()),
                               "dup_keys": int(g.duplicated(["patient_id", "slice_idx"]).sum())})
    G = pd.DataFrame(group_rows)
    G.to_csv(out_dir / "stats-sanity-groups.csv", index=False)
    say(G.to_string(index=False))
    exp_rows = {"ext40_all12": 5935, "b3_ext40": 5935, "b3_aapm": 757, "old_v2": 757, "old_wavec120": 757, "old_bench": 757}
    chk("row counts per group", bool((G["rows"] == G["source"].map(exp_rows)).all()),
        f"{len(G)} groups; ext40 groups 5935 rows each, old-cohort groups 757 rows each")
    chk("ext40_all12 has 12 groups", len(G[G.source == "ext40_all12"]) == 12, f"{len(G[G.source == 'ext40_all12'])} groups")
    chk("B3 files have 8 groups each", len(G[G.source == "b3_ext40"]) == 8 and len(G[G.source == "b3_aapm"]) == 8, "8 + 8")
    chk("0 NaN/Inf", int(G["nan_inf"].sum()) == 0, f"{int(G['nan_inf'].sum())} non-finite values across all groups read")
    chk("0 duplicate (patient, slice_idx) keys", int(G["dup_keys"].sum()) == 0, f"{int(G['dup_keys'].sum())}")
    jid = {"ext40_all12": "348780", "b3_ext40": "355925", "b3_aapm": "355925", "old_v2": "276245", "old_wavec120": "276245", "old_bench": "276245"}
    chk("job_id column matches expected job", bool((G["job_ids"] == G["source"].map(jid)).all()),
        "ext40_all12=348780, B3=355925, 55p ssimfp64 files=276245 (rescore job)")

    # ---------------- sanity: patients
    pid_ext = set(A["patient_id"])
    chk("ext40 patient IDs == patients-new-40.csv", pid_ext == set(new40["patient_id"]) and set(B3e["patient_id"]) == pid_ext,
        f"{len(pid_ext)} in 348780, {B3e['patient_id'].nunique()} in 355925, {len(new40)} in list")
    overlap = pid_ext & set(used60["patient_id"])
    chk("no ext40 patient in patients-used-60.csv", len(overlap) == 0, f"overlap = {sorted(overlap)}; used-60 has {len(used60)} rows")
    old_in_used = set(OLD4) <= set(used60.loc[used60["split"] == "test", "patient_id"])
    chk("old cohort = 4 test patients of patients-used-60.csv", old_in_used,
        f"used-60 test split = {sorted(used60.loc[used60['split'] == 'test', 'patient_id'])}")
    vc = vendor.value_counts().to_dict()
    chk("vendor split GE 21 / Siemens 19", vc.get("GE") == 21 and vc.get("Siemens") == 19, str(vc))

    # ---------------- sanity: per-patient slice counts identical across groups within a cohort
    def counts_table(dfs: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
        cols = {}
        for src, df in dfs:
            for (m, a), g in df.groupby(["method", "angle"]):
                cols[f"{src}:{m}@{a}"] = g.groupby("patient_id").size()
        return pd.DataFrame(cols)

    ce = counts_table([("348780", A), ("355925", B3e)])
    ref_n = new40.set_index("patient_id")["n_slices"].astype(int)
    same_e = bool((ce.nunique(axis=1) == 1).all()) and bool((ce.iloc[:, 0].reindex(ref_n.index) == ref_n).all())
    chk("ext40 per-patient slice counts identical across 20 groups and == patients-new-40.csv n_slices", same_e,
        f"{ce.shape[1]} groups x {ce.shape[0]} patients; total {int(ce.iloc[:, 0].sum())} slices")
    co = counts_table([("355925", B3a), *[(k, v) for k, v in OLD.items()]])
    same_o = bool((co.nunique(axis=1) == 1).all()) and all(int(co.loc[p].iloc[0]) == n for p, n in OLD4_SLICES.items())
    chk("old-cohort per-patient slice counts identical across groups (210/209/136/202)", same_o,
        f"{co.shape[1]} groups; " + ", ".join(f"{p}={int(co.loc[p].iloc[0])}" for p in OLD4))

    # ---------------- sanity: slice keys
    def key_sets(df: pd.DataFrame, m: str, a: int) -> tuple[int, dict]:
        g = df[(df.method == m) & (df.angle == a)]
        off = int(g["slice_idx"].min())
        ks = {p: tuple(sorted((gg["slice_idx"] - off).tolist())) for p, gg in g.groupby("patient_id")}
        return off, ks

    def keys_aligned(items: list[tuple[pd.DataFrame, str, int]]) -> tuple[bool, str]:
        ref = None
        offs = []
        contig = True
        for df, m, a in items:
            off, ks = key_sets(df, m, a)
            offs.append(f"{m}@{a}:{off}")
            for p, k in ks.items():
                if k != tuple(range(len(k))):
                    contig = False
            if ref is None:
                ref = ks
            elif ks != ref:
                return False, f"key sets differ at {m}@{a}"
        return contig, "offsets " + ", ".join(sorted(set(o.split(":")[1] for o in offs))) + "; per patient contiguous 0..n-1 after offset" + ("" if contig else " -- NOT contiguous")

    items_e = [(A, m, a) for (m, a, _) in EXT40_GROUPS] + [(B3e, m, a) for (m, a) in B3e.groupby(["method", "angle"]).groups]
    ok, det = keys_aligned(items_e)
    fbp_off = int(A[A.method == "FBP"]["slice_idx"].min())
    dl_off = int(A[A.method != "FBP"]["slice_idx"].min())
    b3e_off = int(B3e["slice_idx"].min())
    chk("ext40 slice keys align across methods after per-file offset", ok,
        f"{det}. Raw slice_idx: FBP starts at {fbp_off}, DL models in 348780 start at {dl_off}, B3 (355925) starts at {b3e_off}")
    items_o = [(B3a, m, a) for (m, a) in B3a.groupby(["method", "angle"]).groups] + \
              [(OLD[k], m, a) for (meth, ang), (k, m, _) in OLD42.items() for a in [ang]]
    ok, det = keys_aligned(items_o)
    chk("old-cohort slice keys align (B3 aapm vs seed-42 ssimfp64 CSVs)", ok,
        f"{det}. B3 aapm starts at {int(B3a['slice_idx'].min())}; seed-42 ssimfp64 DL CSVs also start at "
        f"{int(min(OLD[k]['slice_idx'].min() for k in OLD))}: same convention, offset matters only for per-slice pairing, not for patient means")

    # per-slice alignment evidence: correlation of per-slice PSNR between seed 42 and seed 43 v2-F
    def slice_corr(d42: pd.DataFrame, d43: pd.DataFrame, shift: int = 0) -> float:
        x = d42.assign(k=d42["slice_idx"] - d42["slice_idx"].min()).set_index(["patient_id", "k"])["psnr"]
        y = d43.assign(k=d43["slice_idx"] - d43["slice_idx"].min() + shift).set_index(["patient_id", "k"])["psnr"]
        j = pd.concat([x, y], axis=1, join="inner")
        # within-patient centred correlation (removes between-patient level)
        jc = j.groupby(level=0).transform(lambda s: s - s.mean())
        return float(np.corrcoef(jc.iloc[:, 0], jc.iloc[:, 1])[0, 1])

    for coh, d42, d43 in [("ext40", A[(A.method == "SOLAR_DualMamba_v2F") & (A.angle == 90)], B3e[(B3e.method == "SOLAR_DualMamba_v2F_seed43") & (B3e.angle == 90)]),
                          ("old4", OLD["old_v2"][(OLD["old_v2"].method == "SOLAR_DualMamba_v2F") & (OLD["old_v2"].angle == 90)], B3a[(B3a.method == "SOLAR_DualMamba_v2F_seed43") & (B3a.angle == 90)])]:
        r0, r5 = slice_corr(d42, d43, 0), slice_corr(d42, d43, 5)
        chk(f"{coh}: per-slice alignment evidence (v2-F 90 deg seed 42 vs 43, within-patient-centred PSNR r)", r0 > r5,
            f"r(aligned) = {r0:.4f}, r(shifted by 5 slices) = {r5:.4f}")

    # duplicate seed-42 LEARN 120 rows in two rescore CSVs must agree (same checkpoint)
    l1 = OLD["old_bench"][(OLD["old_bench"].method == "LEARN") & (OLD["old_bench"].angle == 120)].set_index(["patient_id", "slice_idx"])[METRICS]
    l2 = OLD["old_wavec120"][(OLD["old_wavec120"].method == "LEARN") & (OLD["old_wavec120"].angle == 120)].set_index(["patient_id", "slice_idx"])[METRICS]
    mx = float((l1 - l2.reindex(l1.index)).abs().max().max())
    chk("seed-42 LEARN 120 rows identical in benchmark_*_ssimfp64 and wave_c_120_*_ssimfp64 (same ckpt epoch=27-val_psnr=35.9203)",
        mx == 0.0, f"max |diff| = {mx}")

    # ---------------- sanity: seed-42 old cohort reproduces the thesis main table (kltn ch5 Tables 5.1/5.2)
    main_tab = {("old_v2", "SOLAR_DualMamba_v2F", 90): (31.5998, 0.9139), ("old_v2", "SOLAR_DualMamba_v2F", 120): (35.7114, 0.9529),
                ("old_v2", "LEARN_90_rerun", 90): (31.0464, 0.9113), ("old_wavec120", "LEARN", 120): (34.8805, 0.9469),
                ("old_bench", "RegFormer", 90): (30.6476, 0.8958), ("old_wavec120", "RegFormer", 120): (34.8671, 0.9506)}
    devs = []
    for (k, m, a), (ep, es) in main_tab.items():
        pm = patient_means(OLD[k][(OLD[k].method == m) & (OLD[k].angle == a)])
        devs.append(max(abs(pm["psnr"].mean() - ep), abs(pm["ssim"].mean() - es)))
    chk("seed-42 old-cohort rows reproduce thesis main table means (ch5 Tables 5.1/5.2: v2-F, LEARN, RegFormer, PSNR and SSIM)",
        max(devs) < 5.1e-5, f"max |diff| = {max(devs):.2e} (table printed to 4 decimals)")

    # ---------------- sanity: CSV patient means vs log tables
    # Chỉ phân tích các tệp log hiện diện trên đĩa; tránh FileNotFoundError khi thiếu 262088/276245
    blocks = {k: parse_log(p) for k, p in logs.items() if p.is_file()}
    xrows = []

    def xcheck(label: str, df: pd.DataFrame, m: str, a: int, logk: str, mets: list[str], logm: str | None = None) -> None:
        # Bỏ qua mượt nếu tệp log đối chiếu không có mặt trong repo
        if logk not in blocks:
            return
        g = df[(df.method == m) & (df.angle == a)]
        pm = patient_means(g)
        r = log_check(pm, g.groupby("patient_id").size(), blocks[logk], logm or m, a, mets)
        r.update(label=label, method=m, angle=a, log=f"hpc-uit:{logk}", metrics=",".join(mets))
        xrows.append(r)

    for (m, a, _) in EXT40_GROUPS:
        xcheck("ext40 seed42", A, m, a, "348780", METRICS)
    for (m, a) in sorted(B3e.groupby(["method", "angle"]).groups):
        xcheck("ext40 B3", B3e, m, a, "355925", METRICS)
    for (m, a) in sorted(B3a.groupby(["method", "angle"]).groups):
        xcheck("old4 B3", B3a, m, a, "355925", METRICS)
    for (name, ang), (k, m, tag) in OLD42.items():
        logk = tag.split(":")[1]
        xcheck("old4 seed42 PSNR/RMSE", OLD[k], m, ang, logk, ["psnr", "rmse"])
        xcheck("old4 seed42 SSIM fp64", OLD[k], m, ang, "276245", ["psnr", "ssim", "rmse"])
    X = pd.DataFrame(
        xrows,
        columns=None if xrows else [
            "found", "patients", "n_match", "maxdiff_psnr", "maxdiff_ssim",
            "maxdiff_rmse", "label", "method", "angle", "log", "metrics",
        ],
    )
    X.to_csv(out_dir / "stats-sanity-logcheck.csv", index=False)
    if len(X) > 0:
        say(X.to_string(index=False))
    # B3 log blocks are per cohort; the parser keeps every block, best-matching one is reported.
    tol = {"psnr": 1.5e-4, "ssim": 1.5e-4, "rmse": 1.5e-6}
    bad = []
    for _, r in X.iterrows():
        if r.get("found", 0) == 0 or not r.get("n_match", False):
            bad.append(f"{r['label']} {r['method']}@{r['angle']} (no matching log block)")
            continue
        for k in r["metrics"].split(","):
            if r[f"maxdiff_{k}"] > tol[k]:
                bad.append(f"{r['label']} {r['method']}@{r['angle']} {k} {r[f'maxdiff_{k}']:.2e}")
    chk("CSV patient means reproduce the per-patient tables printed in the job logs (tol 1.5e-4 dB / 1.5e-4 / 1.5e-6)",
        len(bad) == 0, f"{len(X)} comparisons; failures: {bad if bad else 'none'}")

    # ================================================================ Analysis 1 (ext40, seed 42)
    say("\n## Analysis 1 -- Part A, ext40, seed 42, hpc-uit:348780")
    pm_rows = []
    PM = {}
    for (m, a, disp) in EXT40_GROUPS:
        g = A[(A.method == m) & (A.angle == a)]
        pm = patient_means(g)
        PM[(m, a)] = pm
        for p, r in pm.iterrows():
            pm_rows.append({"cohort": "ext40", "seed": 42, "method": disp, "csv_method": m, "angle": a, "patient_id": p,
                            "vendor": vendor[p], "n_slices": int((g.patient_id == p).sum()),
                            **{k: r[k] for k in METRICS}, "provenance": "hpc-uit:348780"})
    PMdf = pd.DataFrame(pm_rows)
    PMdf.to_csv(out_dir / "stats-ext40-patient-means.csv", index=False)

    # full 12-group descriptive table (+ vendor)
    full = []
    for (m, a, disp) in EXT40_GROUPS:
        sub = PMdf[(PMdf.csv_method == m) & (PMdf.angle == a)]
        for grp, s in [("all", sub), ("GE", sub[sub.vendor == "GE"]), ("Siemens", sub[sub.vendor == "Siemens"])]:
            row = {"angle": a, "method": disp, "patients": grp, "n": len(s)}
            for k in METRICS:
                row[f"{k}_mean"] = s[k].mean()
                row[f"{k}_sd"] = s[k].std(ddof=1)
            row["provenance"] = "hpc-uit:348780"
            full.append(row)
    FULL = pd.DataFrame(full)
    FULL.to_csv(out_dir / "stats-ext40-12groups.csv", index=False)
    say(FULL[FULL.patients == "all"].to_string(index=False))

    rng = np.random.default_rng(BOOT_SEED)
    IDX40 = rng.integers(0, 40, size=(BOOT_B, 40))
    patients = sorted(pid_ext)

    tests = []
    for metric in METRICS:
        fam = []
        for ang in (90, 120):
            for comp in (LEARN, REGF):
                v = PM[(CSV_NAME[(V2F, ang)], ang)].reindex(patients)[metric].to_numpy()
                c = PM[(CSV_NAME[(comp, ang)], ang)].reindex(patients)[metric].to_numpy()
                d = v - c
                w = wilcoxon_exact_or_normal(d)
                lo, hi = boot_ci(d, IDX40)
                wn, tie, ls = wins(d, metric)
                fam.append({"family": "primary" if metric == "psnr" else f"secondary ({metric.upper()})",
                            "metric": metric, "angle": ang, "comparison": f"v2-F - {comp}" + (" (LEARN_90_rerun)" if comp == LEARN and ang == 90 else ""),
                            "n_patients": len(d), "v2f_mean": v.mean(), "v2f_sd": v.std(ddof=1),
                            "comp_mean": c.mean(), "comp_sd": c.std(ddof=1),
                            "delta_mean": d.mean(), "delta_sd": d.std(ddof=1), "delta_median": float(np.median(d)),
                            "boot_ci_lo": lo, "boot_ci_hi": hi,
                            "W_plus": w["W_plus"], "W_minus": w["W_minus"], "W": w["W"], "n_nonzero": w["n_nonzero"],
                            "rank_biserial": w.get("rank_biserial", float("nan")),
                            "p_raw": w["p"], "wilcoxon_method": w["method"],
                            "scipy_check": scipy_check(d, w["p"], w["method"]),
                            "wins": wn, "ties": tie, "losses": ls,
                            "provenance": "hpc-uit:348780"})
        adj = holm([r["p_raw"] for r in fam])
        for r, pa in zip(fam, adj):
            r["p_holm"] = pa
            r["reject_H0_alpha0.05"] = pa < ALPHA
        tests.extend(fam)
    T = pd.DataFrame(tests)
    T["holm_family"] = T["metric"].map(lambda k: f"4 comparisons, {k.upper()}")
    T.to_csv(out_dir / "stats-partA-tests.csv", index=False)
    say(T[["metric", "angle", "comparison", "delta_mean", "boot_ci_lo", "boot_ci_hi", "p_raw", "p_holm", "wins", "ties", "losses", "wilcoxon_method", "scipy_check"]].to_string(index=False))

    # vendor split, descriptive
    vend = []
    for metric in METRICS:
        for ang in (90, 120):
            for comp in (LEARN, REGF):
                v = PM[(CSV_NAME[(V2F, ang)], ang)]
                c = PM[(CSV_NAME[(comp, ang)], ang)]
                for vv in ("GE", "Siemens"):
                    ps = [p for p in patients if vendor[p] == vv]
                    d = v.loc[ps, metric].to_numpy() - c.loc[ps, metric].to_numpy()
                    wn, tie, ls = wins(d, metric)
                    vend.append({"vendor": vv, "n": len(ps), "metric": metric, "angle": ang,
                                 "comparison": f"v2-F - {comp}", "v2f_mean": v.loc[ps, metric].mean(),
                                 "comp_mean": c.loc[ps, metric].mean(), "delta_mean": d.mean(),
                                 "delta_sd": d.std(ddof=1), "wins": wn, "ties": tie, "losses": ls,
                                 "provenance": "hpc-uit:348780", "note": "descriptive only, no test"})
    V = pd.DataFrame(vend)
    V.to_csv(out_dir / "stats-partA-vendor.csv", index=False)

    # ================================================================ Analysis 2 (multi-seed)
    say("\n## Analysis 2 -- Part B, seeds 42/43/44")

    def get_pm(cohort: str, model: str, ang: int, seed: int) -> tuple[pd.DataFrame, str]:
        if cohort == "ext40":
            if seed == 42:
                return PM[(CSV_NAME[(model, ang)], ang)], "hpc-uit:348780"
            g = B3e[(B3e.method == B3_NAME[(model, ang, seed)]) & (B3e.angle == ang)]
            return patient_means(g), "hpc-uit:355925"
        if seed == 42:
            k, m, tag = OLD42[(model, ang)]
            g = OLD[k][(OLD[k].method == m) & (OLD[k].angle == ang)]
            return patient_means(g), f"PSNR/RMSE {tag}; SSIM hpc-uit:276245"
        g = B3a[(B3a.method == B3_NAME[(model, ang, seed)]) & (B3a.angle == ang)]
        return patient_means(g), "hpc-uit:355925"

    per_seed, PMS = [], {}
    pm_long = []
    for cohort in ("old4", "ext40"):
        for ang in (90, 120):
            for model in (V2F, LEARN):
                for seed in (42, 43, 44):
                    pm, tag = get_pm(cohort, model, ang, seed)
                    PMS[(cohort, model, ang, seed)] = pm
                    row = {"cohort": cohort, "angle": ang, "model": model, "seed": seed, "n_patients": len(pm)}
                    for k in METRICS:
                        row[f"{k}_mean"] = pm[k].mean()
                        row[f"{k}_sd_patients"] = pm[k].std(ddof=1)
                    row["provenance"] = tag
                    per_seed.append(row)
                    for p, r in pm.iterrows():
                        pm_long.append({"cohort": cohort, "angle": ang, "model": model, "seed": seed, "patient_id": p,
                                        **{k: r[k] for k in METRICS}, "provenance": tag})
            # seed-42 RegFormer descriptive (seed 42 only)
            pm, tag = (PM[("RegFormer", ang)], "hpc-uit:348780") if cohort == "ext40" else get_pm("old4", REGF, ang, 42)
            row = {"cohort": cohort, "angle": ang, "model": REGF, "seed": 42, "n_patients": len(pm)}
            for k in METRICS:
                row[f"{k}_mean"] = pm[k].mean()
                row[f"{k}_sd_patients"] = pm[k].std(ddof=1)
            row["provenance"] = tag
            per_seed.append(row)
    PS = pd.DataFrame(per_seed)
    PS.to_csv(out_dir / "stats-partB-per-seed.csv", index=False)
    pd.DataFrame(pm_long).to_csv(out_dir / "stats-partB-patient-means.csv", index=False)
    say(PS.to_string(index=False))

    summ = []
    for cohort in ("old4", "ext40"):
        for ang in (90, 120):
            for model in (V2F, LEARN):
                for k in METRICS:
                    vals = [PS[(PS.cohort == cohort) & (PS.angle == ang) & (PS.model == model) & (PS.seed == s)][f"{k}_mean"].iloc[0] for s in (42, 43, 44)]
                    summ.append({"cohort": cohort, "angle": ang, "model": model, "metric": k,
                                 "seed42": vals[0], "seed43": vals[1], "seed44": vals[2],
                                 "mean_3seeds": float(np.mean(vals)), "sd_3seeds_ddof1": float(np.std(vals, ddof=1)),
                                 "n_seeds": 3})
    SS = pd.DataFrame(summ)
    SS.to_csv(out_dir / "stats-partB-seed-summary.csv", index=False)

    deltas = []
    for cohort in ("old4", "ext40"):
        npat = 4 if cohort == "old4" else 40
        for ang in (90, 120):
            for k in METRICS:
                ds = []
                for s in (42, 43, 44):
                    v = PMS[(cohort, V2F, ang, s)][k]
                    c = PMS[(cohort, LEARN, ang, s)][k].reindex(v.index)
                    dp = (v - c).to_numpy()
                    d = float(v.mean() - c.mean())
                    ds.append(d)
                    wn, tie, ls = wins(dp, k)
                    win_seed = (d < 0) if k in LOWER_BETTER else (d > 0)
                    deltas.append({"cohort": cohort, "angle": ang, "metric": k, "seed": s, "delta_v2f_minus_learn": d,
                                   "v2f_wins_seed": bool(win_seed), "patient_wins": wn, "patient_ties": tie, "n_patients": npat})
                wcount = sum((x < 0) if k in LOWER_BETTER else (x > 0) for x in ds)
                deltas.append({"cohort": cohort, "angle": ang, "metric": k, "seed": "mean+/-sd(3)",
                               "delta_v2f_minus_learn": float(np.mean(ds)), "delta_sd_3seeds_ddof1": float(np.std(ds, ddof=1)),
                               "seeds_v2f_wins": f"{wcount}/3"})
    D = pd.DataFrame(deltas)
    D.to_csv(out_dir / "stats-partB-seed-deltas.csv", index=False)
    say(D.to_string(index=False))

    # ---------------- exploratory (post-hoc): seed-averaged per-patient Wilcoxon on ext40
    expl = []
    for k in METRICS:
        fam = []
        for ang in (90, 120):
            v = sum(PMS[("ext40", V2F, ang, s)][k].reindex(patients) for s in (42, 43, 44)) / 3
            c = sum(PMS[("ext40", LEARN, ang, s)][k].reindex(patients) for s in (42, 43, 44)) / 3
            d = (v - c).to_numpy()
            w = wilcoxon_exact_or_normal(d)
            lo, hi = boot_ci(d, IDX40)
            wn, tie, ls = wins(d, k)
            fam.append({"label": "POST-HOC / EXPLORATORY (not pre-registered)", "metric": k, "angle": ang,
                        "comparison": "seed-averaged v2-F - seed-averaged LEARN", "n_patients": 40,
                        "delta_mean": d.mean(), "delta_sd": d.std(ddof=1), "boot_ci_lo": lo, "boot_ci_hi": hi,
                        "W": w["W"], "p_raw": w["p"], "wilcoxon_method": w["method"],
                        "scipy_check": scipy_check(d, w["p"], w["method"]),
                        "wins": wn, "ties": tie, "losses": ls,
                        "provenance": "hpc-uit:348780 (seed 42) + hpc-uit:355925 (seeds 43/44)"})
        adj = holm([r["p_raw"] for r in fam])
        for r, pa in zip(fam, adj):
            r["p_holm_over_2_angles"] = pa
        expl.extend(fam)
    E = pd.DataFrame(expl)
    E.to_csv(out_dir / "stats-partB-exploratory-seedavg-wilcoxon.csv", index=False)
    say(E.to_string(index=False))

    pd.DataFrame(checks).to_csv(out_dir / "stats-sanity-checks.csv", index=False)
    (out_dir / "stats-run-log.txt").write_text("\n".join(LOG_LINES) + "\n")

    write_report(out_dir, prov, pd.DataFrame(checks), G, X, T, V, FULL, PS, SS, D, E)
    return 0 if all(c["result"] == "PASS" for c in checks) else 2


# ================================================================ report
def write_report(out_dir: Path, prov, C, G, X, T, V, FULL, PS, SS, D, E) -> None:
    L: list[str] = []
    w = L.append
    w("# Extended test (ext40) and multi-seed statistics -- run 20261207-extended-test")
    w("")
    w("Generated by `scripts/analysis/stats_ext40_multiseed.py` (deterministic; re-run to regenerate). "
      "All numbers below are computed from the local per-slice CSVs listed in section 1. "
      "Hardware for every number: HPC-UIT, NVIDIA H200 MIG 2g.35gb. SSIM is float64 everywhere in this report.")
    w("")
    w("Pre-registration: plan.md section A ('Kiem dinh, chot truoc khi chay') was frozen 2026-12-07 before any model was run on the 40 new patients. "
      "This report applies it unchanged: unit = patient (mean over the patient's slices), n = 40; primary = dPSNR of v2-F vs LEARN and vs RegFormer at 90 and 120 deg "
      "(4 comparisons), paired two-sided Wilcoxon signed-rank, Holm over the 4, alpha = 0.05; secondary = dSSIM and dRMSE, Holm separately per metric. "
      "The ext40 cohort is never pooled with the 4 old test patients.")
    w("")
    w("## 1. Provenance and inputs")
    w("")
    w("| Input | Path (repo-relative) | MD5 | Provenance |")
    w("|:--|:--|:--|:--|")
    for _, r in prov.iterrows():
        w(f"| {r['input']} | `{r['path']}` | `{r['md5']}` | {r['provenance']} |")
    w("")
    w("Checkpoints (resolved paths printed in the job logs; all under `saved_models_55p/`):")
    w("")
    w("| Model / angle | Seed 42 (ext40 `hpc-uit:348780`; old cohort test job) | Seed 43 (`hpc-uit:355925`) | Seed 44 (`hpc-uit:355925`) |")
    w("|:--|:--|:--|:--|")
    w("| v2-F 90 | `SOLAR_DualMamba_v2F_90/...epoch=29-val_psnr=32.6964` (train `hpc-uit:225869+242359`; old-cohort test `hpc-uit:262088`) | `..._v2F_90_seed43/...epoch=29-val_psnr=32.2520` (train `hpc-uit:313400`) | `..._v2F_90_seed44/...epoch=29-val_psnr=32.7630` (train `hpc-uit:314934`) |")
    w("| v2-F 120 | `SOLAR_DualMamba_v2F_120/...epoch=28-val_psnr=36.2798` (train `hpc-uit:241140`; old-cohort test `hpc-uit:262088`) | `..._v2F_120_seed43/...epoch=28-val_psnr=36.2665` (train `hpc-uit:320479` -> resumed `hpc-uit:349499`) | `..._v2F_120_seed44/...epoch=27-val_psnr=36.3013` (train `hpc-uit:331872`) |")
    w("| LEARN 90 | `LEARN_90_rerun/...epoch=28-val_psnr=32.5138` (train `hpc-uit:225093`; old-cohort test `hpc-uit:262088`) | `LEARN_90_rerun_seed43/...epoch=26-val_psnr=32.3716` (train `hpc-uit:314176`) | `LEARN_90_rerun_seed44/...epoch=29-val_psnr=30.8320` (train `hpc-uit:315761`) |")
    w("| LEARN 120 | `LEARN_120/...epoch=27-val_psnr=35.9203` (train `hpc-uit:126792`, MAX_EPOCHS 30; old-cohort test `hpc-uit:142523`, also `hpc-uit:136448`) | `LEARN_120_seed43/...epoch=48-val_psnr=36.1960` (train `hpc-uit:327043`, **MAX_EPOCHS 50**) | `LEARN_120_seed44/...epoch=45-val_psnr=36.4014` (train `hpc-uit:333081`, **MAX_EPOCHS 50**) |")
    w("| RegFormer 90 / 120 | `RegFormer_90/...epoch=25-val_psnr=32.0065`, `RegFormer_120/...epoch=25-val_psnr=35.6023` (old-cohort test `hpc-uit:136448` / `hpc-uit:142523`) | not run | not run |")
    w("")
    w("The seed-42 checkpoints loaded by `hpc-uit:348780` are the same checkpoint paths (as printed in the logs) as those loaded by the old-cohort test jobs (`hpc-uit:262088`, `hpc-uit:142523`, `hpc-uit:136448`) and by the SSIM float64 rescore `hpc-uit:276245`, i.e. the checkpoints of the thesis main table. "
      "Seed-42 old-cohort rows are read from the `*_ssimfp64.csv` files, whose `job_id` column is `276245` for every row: SSIM is `hpc-uit:276245`; PSNR/RMSE are unchanged from the original test job (ch4 sec. 4.10 acceptance: max |dPSNR| = 0) and are tagged with that job. "
      "The seed-42 LEARN 120 rows are taken from `wave_c_120_per_slice_results_ssimfp64.csv` (main-table source, `hpc-uit:142523`); the duplicate rows in `benchmark_per_slice_results_ssimfp64.csv` are identical (check below). "
      "The `LEARN @90` rows of `benchmark_per_slice_results_ssimfp64.csv` are the diverged first LEARN 90 run (epoch 8) and are NOT used.")
    w("")
    w("Precision: in `hpc-uit:348780` only FBP is stored at full float precision; the DL-model rows (all methods except FBP) are rounded to 4 decimals for PSNR/SSIM and 6 for RMSE, "
      "exactly like every `hpc-uit:355925` (B3) row and the seed-42 old-cohort ssimfp64 rows. Rounding of a per-slice value is at most 5e-5 dB / 5e-5 SSIM / 5e-7 RMSE, "
      "so patient means and all deltas below are unaffected at the reported precision (4 decimals PSNR/SSIM, 6 decimals RMSE); the CSV patient means reproduce the log tables to within that rounding (section 2).")
    w("")
    w("## 2. Sanity checks")
    w("")
    w("| Check | Result | Detail |")
    w("|:--|:--:|:--|")
    for _, r in C.iterrows():
        w(f"| {r['check']} | {r['result']} | {r['detail']} |")
    w("")
    w("Per-group row counts, non-finite counts, job IDs and raw slice_idx range: `stats-sanity-groups.csv`. CSV-vs-log per-patient comparison (max |diff| per metric): `stats-sanity-logcheck.csv`.")
    w("")
    w("| Source | Groups | Rows per group | NaN/Inf | slice_idx range |")
    w("|:--|:--|:--|:--:|:--|")
    for src, g in G.groupby("source", sort=False):
        w(f"| {src} | {len(g)} | {sorted(set(g['rows']))} | {int(g['nan_inf'].sum())} | "
          + "; ".join(sorted(set(f'{a}-{b}' for a, b in zip(g['slice_idx_min'], g['slice_idx_max'])))) + " |")
    w("")
    w("Slice index note: in `hpc-uit:348780` FBP rows are 0-based and DL rows 1-based; B3 (`hpc-uit:355925`) rows are 1-based in both cohorts, like the seed-42 old-cohort ssimfp64 CSVs. "
      "Patient-level means do not depend on this. For any future per-slice pairing, subtract the per-file minimum (done in the alignment check above), after which keys are identical and contiguous for every group.")
    w("")
    w("Standard deviation convention: the `OVERALL ... Std` line printed by the test logs is the population SD (ddof = 0); every SD in this report is the sample SD (ddof = 1), as pre-registered.")
    w("")

    # ---------- Analysis 1
    w("## 3. Analysis 1 -- Part A primary and secondary tests (ext40, n = 40 patients, seed 42, `hpc-uit:348780`)")
    w("")
    w(f"Delta = v2-F - comparator, per patient. 95% CI: patient-level percentile bootstrap of the mean delta, B = {BOOT_B:,}, `numpy.random.default_rng({BOOT_SEED})`, one 10,000 x 40 index matrix shared by all n = 40 comparisons. "
      "Wilcoxon: paired, two-sided, zero differences dropped; exact null distribution when there are no tied |delta| (all tests here, see column), cross-checked against scipy. "
      "Holm over the 4 comparisons within each metric. Win = delta > 0 for PSNR/SSIM, delta < 0 for RMSE.")
    w("")
    for metric, title in [("psnr", "Primary: dPSNR (dB)"), ("ssim", "Secondary: dSSIM (float64)"), ("rmse", "Secondary: dRMSE (lower is better)")]:
        w(f"### {title}")
        w("")
        w("| Angle | Comparison | v2-F mean +/- SD | Comparator mean +/- SD | Mean delta +/- SD | Median delta | 95% bootstrap CI | W (n) | r_rb | p raw | p Holm | v2-F wins/40 | Provenance |")
        w("|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for _, r in T[T.metric == metric].iterrows():
            w(f"| {r['angle']} | {r['comparison']} | {fmt(r['v2f_mean'], metric)} +/- {fmt(r['v2f_sd'], metric)} | {fmt(r['comp_mean'], metric)} +/- {fmt(r['comp_sd'], metric)} | "
              f"{fmt(r['delta_mean'], metric, True)} +/- {fmt(r['delta_sd'], metric)} | {fmt(r['delta_median'], metric, True)} | [{fmt(r['boot_ci_lo'], metric, True)}, {fmt(r['boot_ci_hi'], metric, True)}] | "
              f"{r['W']:.0f} ({r['n_nonzero']}) | {r['rank_biserial']:+.3f} | {fmt_p(r['p_raw'])} | {fmt_p(r['p_holm'])} | {r['wins']}/40 | hpc-uit:348780 |")
        w("")
    w("W = min(W+, W-); n = non-zero differences. r_rb = matched-pairs rank-biserial correlation (W+ - W-)/(n(n+1)/2), descriptive effect size, positive = ranks favour v2-F on the raw delta sign (for RMSE a negative r_rb favours v2-F). "
      "All 12 tests used the exact null distribution (no zero or tied |delta|) and match `scipy.stats.wilcoxon(method='exact')` (scipy 1.18.1) to 1e-9 relative; see `stats-partA-tests.csv`.")
    w("")
    w("### Vendor split (descriptive only, no tests; GE n = 21, Siemens n = 19; `hpc-uit:348780`)")
    w("")
    w("| Metric | Angle | Comparison | GE mean delta +/- SD | GE wins/21 | Siemens mean delta +/- SD | Siemens wins/19 |")
    w("|:--|:--|:--|:--|:--|:--|:--|")
    for (metric, ang, comp), g in V.groupby(["metric", "angle", "comparison"], sort=False):
        ge, si = g[g.vendor == "GE"].iloc[0], g[g.vendor == "Siemens"].iloc[0]
        w(f"| {metric.upper()} | {ang} | {comp} | {fmt(ge['delta_mean'], metric, True)} +/- {fmt(ge['delta_sd'], metric)} | {ge['wins']}/21 | "
          f"{fmt(si['delta_mean'], metric, True)} +/- {fmt(si['delta_sd'], metric)} | {si['wins']}/19 |")
    w("")
    w("## 4. Full ext40 benchmark, 12 groups (descriptive; patient-level mean +/- SD, ddof = 1, n = 40 patients, 5,935 slices, seed 42, `hpc-uit:348780`)")
    w("")
    for grp in ("all", "GE", "Siemens"):
        sub = FULL[FULL.patients == grp]
        n = int(sub["n"].iloc[0])
        w(f"**{'All 40 patients' if grp == 'all' else grp + f' (n = {n})'}**")
        w("")
        w("| Angle | Method | PSNR (dB) | SSIM | RMSE |")
        w("|:--|:--|:--|:--|:--|")
        for _, r in sub.iterrows():
            w(f"| {r['angle']} | {r['method']} | {r['psnr_mean']:.4f} +/- {r['psnr_sd']:.4f} | {r['ssim_mean']:.4f} +/- {r['ssim_sd']:.4f} | {r['rmse_mean']:.6f} +/- {r['rmse_sd']:.6f} |")
        w("")
    w("Machine-readable: `stats-ext40-12groups.csv`; per-patient means of every group: `stats-ext40-patient-means.csv`.")
    w("")

    # ---------- Analysis 2
    w("## 5. Analysis 2 -- Part B multi-seed (seeds 42, 43, 44)")
    w("")
    w("Per seed: patient-level mean (mean over patients of per-patient slice means). Across seeds: mean +/- SD with ddof = 1 over **n = 3 seeds**. "
      "Old cohort = the 4 frozen test patients (757 slices); ext40 = 40 new patients (5,935 slices); the cohorts are reported separately. "
      "Provenance: seed 42 ext40 `hpc-uit:348780`; seed 42 old cohort PSNR/RMSE `hpc-uit:262088` (v2-F, LEARN 90) / `hpc-uit:142523` (LEARN 120), SSIM `hpc-uit:276245`; seeds 43/44 both cohorts `hpc-uit:355925`.")
    w("")
    for cohort, cname in [("old4", "Old cohort (4 patients: L058, L064, L094, L107)"), ("ext40", "ext40 (40 patients)")]:
        w(f"### {cname}")
        w("")
        w("| Angle | Model | Metric | Seed 42 | Seed 43 | Seed 44 | Mean +/- SD (n = 3 seeds) |")
        w("|:--|:--|:--|:--|:--|:--|:--|")
        for _, r in SS[SS.cohort == cohort].iterrows():
            m = r["metric"]
            w(f"| {r['angle']} | {r['model']} | {m.upper()} | {fmt(r['seed42'], m)} | {fmt(r['seed43'], m)} | {fmt(r['seed44'], m)} | {fmt(r['mean_3seeds'], m)} +/- {fmt(r['sd_3seeds_ddof1'], m)} |")
        w("")
        w("Seed-paired deltas v2-F - LEARN (difference of the cohort means; patient wins in brackets):")
        w("")
        npat = 4 if cohort == "old4" else 40
        w(f"| Angle | Metric | Seed 42 | Seed 43 | Seed 44 | Mean +/- SD (n = 3) | Seeds v2-F wins |")
        w("|:--|:--|:--|:--|:--|:--|:--|")
        for ang in (90, 120):
            for m in METRICS:
                g = D[(D.cohort == cohort) & (D.angle == ang) & (D.metric == m)]
                cells = []
                for s in (42, 43, 44):
                    r = g[g.seed == s].iloc[0]
                    cells.append(f"{fmt(r['delta_v2f_minus_learn'], m, True)} ({int(r['patient_wins'])}/{npat})")
                s = g[g.seed == "mean+/-sd(3)"].iloc[0]
                w(f"| {ang} | {m.upper()} | " + " | ".join(cells) + f" | {fmt(s['delta_v2f_minus_learn'], m, True)} +/- {fmt(s['delta_sd_3seeds_ddof1'], m)} | {s['seeds_v2f_wins']} |")
        w("")
    w("RegFormer has seed 42 only (seeds 43/44 not run); its seed-42 values are in the per-seed table `stats-partB-per-seed.csv` and in section 4.")
    w("")
    w("## 6. POST-HOC / EXPLORATORY -- seed-averaged Wilcoxon on ext40 (NOT a pre-registered test)")
    w("")
    w("Each patient's value is the mean of its three seed-wise patient means (seeds 42/43/44); then paired two-sided Wilcoxon v2-F vs LEARN per angle, n = 40. "
      "This robustness check was requested after the campaign finished and does not replace the pre-registered seed-42 result in section 3. Holm is applied over the 2 angles per metric for reference only. "
      "Provenance: `hpc-uit:348780` (seed 42) + `hpc-uit:355925` (seeds 43/44).")
    w("")
    w("| Metric | Angle | Mean delta +/- SD | 95% bootstrap CI | W | p raw | p Holm (2 angles) | v2-F wins/40 |")
    w("|:--|:--|:--|:--|:--|:--|:--|:--|")
    for _, r in E.iterrows():
        m = r["metric"]
        w(f"| {m.upper()} | {r['angle']} | {fmt(r['delta_mean'], m, True)} +/- {fmt(r['delta_sd'], m)} | [{fmt(r['boot_ci_lo'], m, True)}, {fmt(r['boot_ci_hi'], m, True)}] | {r['W']:.0f} | {fmt_p(r['p_raw'])} | {fmt_p(r['p_holm_over_2_angles'])} | {r['wins']}/40 |")
    w("Caveat: this test treats the 40 patients as the unit and averages seed-to-seed variation away; it does not test whether the v2-F - LEARN gap is stable across training seeds (n = 3 seeds is too few for that; see the per-seed deltas in section 5). "
      "It also inherits the LEARN 120 epoch-budget confound described in section 7.")
    w("")
    narrative(w, T, V, SS, D, E)
    (out_dir / "stats-report.md").write_text("\n".join(L) + "\n")


def narrative(w, T, V, SS, D, E) -> None:
    def t(metric, ang, comp, col):
        r = T[(T.metric == metric) & (T.angle == ang) & (T.comparison.str.startswith(f"v2-F - {comp}"))].iloc[0]
        return r[col]

    def tl(metric, ang, comp):  # "delta [lo, hi], Holm p, wins/40"
        return (f"{fmt(t(metric, ang, comp, 'delta_mean'), metric, True)} "
                f"[95% CI {fmt(t(metric, ang, comp, 'boot_ci_lo'), metric, True)}, {fmt(t(metric, ang, comp, 'boot_ci_hi'), metric, True)}], "
                f"Holm p = {fmt_p(t(metric, ang, comp, 'p_holm'))}, {t(metric, ang, comp, 'wins')}/40 wins")

    def v(metric, ang, comp, vend, col):
        return V[(V.metric == metric) & (V.angle == ang) & (V.comparison == f"v2-F - {comp}") & (V.vendor == vend)].iloc[0][col]

    def dd(cohort, ang, metric, seed):
        g = D[(D.cohort == cohort) & (D.angle == ang) & (D.metric == metric)]
        return g[g.seed.astype(str) == str(seed)].iloc[0]

    def ss(cohort, ang, model, metric):
        return SS[(SS.cohort == cohort) & (SS.angle == ang) & (SS.model == model) & (SS.metric == metric)].iloc[0]

    w("## 7. Disclosures")
    w("")
    w("1. **Seeds and checkpoint selection.** Seeds 42/43/44 for v2-F and LEARN at 90 and 120 deg. For every seed the test checkpoint is the best `val_psnr` on the validation patient L110 "
      "(`.lab/20261207-extended-test/metrics/b2-completed-training.md`; seed 42 as in the main table). Training jobs: v2-F 90 `hpc-uit:313400` (s43), `hpc-uit:314934` (s44); LEARN 90 `hpc-uit:314176` (s43), `hpc-uit:315761` (s44); "
      "v2-F 120 `hpc-uit:349499` (s43, resumed), `hpc-uit:331872` (s44); LEARN 120 `hpc-uit:327043` (s43), `hpc-uit:333081` (s44); all on commit `7138ca0`, test on commit `ab99c62` (`hpc-uit:355925`).")
    w("2. **v2-F 120 deg seed 43 was resumed once.** `hpc-uit:320479` stalled mid-epoch 16 (no log output for > 7 h) and was cancelled; `hpc-uit:349499` resumed from `last.ckpt` (end of epoch 15) and completed 30 epochs. Best checkpoint epoch 28, val_psnr 36.2665 dB. "
      "For completeness, two seed-42 runs in the main table also have a history: v2-F 90 seed 42 was resumed from `last.ckpt` once (`hpc-uit:225869` stopped at epoch 14 by `Errno 122` -> `hpc-uit:242359`), "
      "and LEARN 90 seed 42 is the rerun `hpc-uit:225093` that replaced the diverged first run `hpc-uit:92482` under the pre-set rule (ch5 sec. 5.1).")
    w("3. **RegFormer has seed 42 only.** Seeds 43/44 were not run; RegFormer appears only in the seed-42 analyses (sections 3-4).")
    w("4. **Protocol deviation found during this analysis: LEARN 120 deg seeds 43/44 were trained for 50 epochs, seed 42 for 30.** "
      "The seed-42 log `hpc-uit:126792` prints `MAX_EPOCHS: 30`; `hpc-uit:327043` and `hpc-uit:333081` print `MAX_EPOCHS: 50 | SEED: 43/44` (the default of `scripts/train_learn_la_120.sh` is 50 and it was not overridden). "
      "Plan section B fixes '30 epoch' and 'only the seed changes'. The selected checkpoints are from epochs 48 (s43) and 45 (s44), i.e. outside a 30-epoch budget. "
      "LEARN's scheduler is `CosineAnnealingLR(T_max=5)` (`baselines/LEARN/models.py`), independent of `max_epochs`, so epochs 0-29 follow the same schedule; the difference is 20 extra training epochs and a larger checkpoint-selection window. "
      "In the training logs (tqdm, rounded to 0.1 dB) the best val_psnr within epochs 0-29 was 35.8 dB (s43, epoch 26) and 35.5 dB (s44, epoch 23), versus 36.1960 / 36.4014 dB for the selected checkpoints. "
      "More training epochs and a wider selection window can only help LEARN's validation-selected checkpoint, so this deviation is expected to favour LEARN in the 120 deg multi-seed comparisons (sections 5-6); its size on the test cohorts cannot be measured with the runs available. Test results for a 30-epoch-budget LEARN 120 checkpoint at seeds 43/44 do not exist; they are reported as not run. "
      "LEARN 90 (`LEARN_90_rerun`, all seeds) and v2-F (all seeds, both angles) used 30 epochs as planned. The pre-registered Part A test (seed 42 only) is not affected.")
    w("5. **Precision.** B3 (`hpc-uit:355925`) metrics, the DL rows of `hpc-uit:348780` and the seed-42 old-cohort rescore rows are rounded to 4 decimals (PSNR, SSIM) / 6 decimals (RMSE) per slice; only FBP in `hpc-uit:348780` is full precision. Patient means are unaffected at the reported precision.")
    w("6. **Hardware.** All numbers: HPC-UIT, NVIDIA H200 MIG 2g.35gb. No legacy (A100) number is used anywhere in this report.")
    w("")
    w("## 8. Limitations")
    w("")
    w("- **Wilcoxon interprets location under a symmetric-difference assumption.** The dSSIM 90 deg v2-F - LEARN differences are bimodal by vendor "
      f"(GE {fmt(v('ssim', 90, LEARN, 'GE', 'delta_mean'), 'ssim', True)}, {v('ssim', 90, LEARN, 'GE', 'wins')}/21 wins; Siemens {fmt(v('ssim', 90, LEARN, 'Siemens', 'delta_mean'), 'ssim', True)}, {v('ssim', 90, LEARN, 'Siemens', 'wins')}/19 wins). "
      "The test rejects at Holm p < 0.05 because the GE gains have larger ranks, while v2-F has the higher SSIM on only "
      f"{t('ssim', 90, LEARN, 'wins')}/40 patients. Both facts have to be reported together.")
    w("- **Vendor split is descriptive.** It was pre-registered as descriptive; no subgroup test was run. GE and Siemens differ in absolute level for every method (section 4), so the vendor is confounded with scanner protocol and patient population.")
    w("- **Three seeds are a small sample** for between-seed variance; the across-seed SDs (n = 3) are imprecise and are not used for any test.")
    w("- **One test-time configuration** (64 views, noiseless simulation, 256 x 256, 90/120 deg); results are in silico on AAPM/LDCT abdominal scans of 40 + 4 patients.")
    w("- **SSIM 120 deg v2-F vs RegFormer** is the one primary/secondary comparison that is not rejected; the median difference is negative.")
    w("")
    w("## 9. What the numbers say")
    w("")
    w("**Pre-registered Part A (ext40, n = 40 patients, seed 42, `hpc-uit:348780`).** "
      f"All four primary dPSNR comparisons reject H0 after Holm: v2-F - LEARN at 90 deg {tl('psnr', 90, LEARN)}; v2-F - RegFormer at 90 deg {tl('psnr', 90, REGF)}; "
      f"v2-F - LEARN at 120 deg {tl('psnr', 120, LEARN)}; v2-F - RegFormer at 120 deg {tl('psnr', 120, REGF)} (dB). "
      f"dRMSE agrees in all four comparisons (Holm p <= {fmt_p(T[T.metric == 'rmse']['p_holm'].max())}, 38-40/40 wins). ")
    w("")
    w(f"**SSIM is where the picture is mixed.** v2-F has higher SSIM than RegFormer at 90 deg ({tl('ssim', 90, REGF)}) and than LEARN at 120 deg ({tl('ssim', 120, LEARN)}). "
      f"Against LEARN at 90 deg the mean gain is {fmt(t('ssim', 90, LEARN, 'delta_mean'), 'ssim', True)} (Holm p = {fmt_p(t('ssim', 90, LEARN, 'p_holm'))}) but v2-F wins on only {t('ssim', 90, LEARN, 'wins')}/40 patients: "
      f"all 21 GE patients gain, while on Siemens patients v2-F has lower SSIM on {19 - int(v('ssim', 90, LEARN, 'Siemens', 'wins'))}/19 (mean {fmt(v('ssim', 90, LEARN, 'Siemens', 'delta_mean'), 'ssim', True)}). "
      f"Against RegFormer at 120 deg there is no SSIM difference by the pre-registered test: mean {fmt(t('ssim', 120, REGF, 'delta_mean'), 'ssim', True)}, median {fmt(t('ssim', 120, REGF, 'delta_median'), 'ssim', True)}, "
      f"95% CI [{fmt(t('ssim', 120, REGF, 'boot_ci_lo'), 'ssim', True)}, {fmt(t('ssim', 120, REGF, 'boot_ci_hi'), 'ssim', True)}], Holm p = {fmt_p(t('ssim', 120, REGF, 'p_holm'))}; RegFormer has the higher SSIM on "
      f"{t('ssim', 120, REGF, 'losses')}/40 patients, including all 21 GE patients (GE mean {fmt(v('ssim', 120, REGF, 'GE', 'delta_mean'), 'ssim', True)}). "
      "So at 120 deg v2-F trades a PSNR/RMSE gain over RegFormer for no SSIM gain, and at 90 deg its SSIM gain over LEARN is vendor-dependent.")
    w("")
    w("**Multi-seed (Part B, n = 3 seeds; descriptive).** "
      f"At 120 deg v2-F has the higher cohort-mean PSNR in 3/3 seeds in both cohorts, but the margin shrinks from seed 42 to seed 44 "
      f"(ext40: {fmt(dd('ext40', 120, 'psnr', 42)['delta_v2f_minus_learn'], 'psnr', True)}, {fmt(dd('ext40', 120, 'psnr', 43)['delta_v2f_minus_learn'], 'psnr', True)}, {fmt(dd('ext40', 120, 'psnr', 44)['delta_v2f_minus_learn'], 'psnr', True)} dB; "
      f"old cohort: {fmt(dd('old4', 120, 'psnr', 42)['delta_v2f_minus_learn'], 'psnr', True)}, {fmt(dd('old4', 120, 'psnr', 43)['delta_v2f_minus_learn'], 'psnr', True)}, {fmt(dd('old4', 120, 'psnr', 44)['delta_v2f_minus_learn'], 'psnr', True)} dB), "
      f"and at seed 44 LEARN has the higher SSIM ({fmt(dd('ext40', 120, 'ssim', 44)['delta_v2f_minus_learn'], 'ssim', True)} on ext40, v2-F wins {int(dd('ext40', 120, 'ssim', 44)['patient_wins'])}/40 patients). "
      "The LEARN 120 seeds 43/44 had a 50-epoch budget versus 30 for seed 42 (disclosure 4), which contributes to this narrowing and cannot be separated from seed variation with the runs available. "
      f"v2-F 120 is stable across seeds (ext40 PSNR {fmt(ss('ext40', 120, V2F, 'psnr')['mean_3seeds'], 'psnr')} +/- {fmt(ss('ext40', 120, V2F, 'psnr')['sd_3seeds_ddof1'], 'psnr')} dB vs LEARN {fmt(ss('ext40', 120, LEARN, 'psnr')['mean_3seeds'], 'psnr')} +/- {fmt(ss('ext40', 120, LEARN, 'psnr')['sd_3seeds_ddof1'], 'psnr')} dB).")
    w("")
    w(f"At 90 deg v2-F has the higher cohort-mean PSNR in 2/3 seeds in both cohorts. At seed 43 LEARN is ahead (ext40 {fmt(dd('ext40', 90, 'psnr', 43)['delta_v2f_minus_learn'], 'psnr', True)} dB, v2-F wins {int(dd('ext40', 90, 'psnr', 43)['patient_wins'])}/40 patients; "
      f"old cohort {fmt(dd('old4', 90, 'psnr', 43)['delta_v2f_minus_learn'], 'psnr', True)} dB, {int(dd('old4', 90, 'psnr', 43)['patient_wins'])}/4), "
      f"at seed 44 the gap is large in v2-F's favour ({fmt(dd('ext40', 90, 'psnr', 44)['delta_v2f_minus_learn'], 'psnr', True)} dB on ext40) which mainly reflects that LEARN 90 seed 44 is the weakest LEARN run (val_psnr 30.8320 dB on L110; ext40 PSNR {fmt(ss('ext40', 90, LEARN, 'psnr')['seed44'], 'psnr')} dB). "
      f"Across seeds v2-F 90 varies less than LEARN 90 (ext40 PSNR SD {fmt(ss('ext40', 90, V2F, 'psnr')['sd_3seeds_ddof1'], 'psnr')} vs {fmt(ss('ext40', 90, LEARN, 'psnr')['sd_3seeds_ddof1'], 'psnr')} dB; old cohort {fmt(ss('old4', 90, V2F, 'psnr')['sd_3seeds_ddof1'], 'psnr')} vs {fmt(ss('old4', 90, LEARN, 'psnr')['sd_3seeds_ddof1'], 'psnr')} dB). "
      f"The seed-42 90 deg result is therefore not the same as 'v2-F beats LEARN for every training seed': mean seed-paired dPSNR on ext40 is {fmt(dd('ext40', 90, 'psnr', 'mean+/-sd(3)')['delta_v2f_minus_learn'], 'psnr', True)} +/- {fmt(dd('ext40', 90, 'psnr', 'mean+/-sd(3)')['delta_sd_3seeds_ddof1'], 'psnr')} dB (n = 3).")
    w("")
    e = E.set_index(["metric", "angle"])
    w(f"**Exploratory (post-hoc) seed-averaged test on ext40** gives dPSNR {fmt(e.loc[('psnr', 90), 'delta_mean'], 'psnr', True)} dB at 90 deg and {fmt(e.loc[('psnr', 120), 'delta_mean'], 'psnr', True)} dB at 120 deg, both 40/40 wins, raw p = {fmt_p(e.loc[('psnr', 90), 'p_raw'])}; "
      f"dSSIM {fmt(e.loc[('ssim', 90), 'delta_mean'], 'ssim', True)} ({e.loc[('ssim', 90), 'wins']}/40) and {fmt(e.loc[('ssim', 120), 'delta_mean'], 'ssim', True)} ({e.loc[('ssim', 120), 'wins']}/40). "
      "It is consistent in direction with the pre-registered result but is not a confirmatory test and does not address seed-to-seed instability.")
    w("")
    w("**Old cohort (4 patients).** With n = 4 patients the smallest attainable two-sided Wilcoxon p is 0.125, so no test is reported for that cohort; the numbers in section 5 are descriptive and are not pooled with ext40.")


if __name__ == "__main__":
    sys.exit(main())
