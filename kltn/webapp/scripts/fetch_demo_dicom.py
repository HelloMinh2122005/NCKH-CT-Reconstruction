"""Tải 2 lát DICOM L058 (chỉ để kiểm thử INT-06) từ kho công khai Imaging Data Commons và kiểm SHA-256.

Lưu vào var/test-dicom/, không đưa lên Git. Chạy: python scripts/fetch_demo_dicom.py
"""

import hashlib
from pathlib import Path
import sys
import urllib.request

BASE = "https://idc-open-data.s3.amazonaws.com/d0488d2c-58a2-41c0-b946-b368fd179c75/"
FILES = {
    # tên lưu: (tệp trên kho, SHA-256); 203 và 181 là InstanceNumber
    "L058_203.dcm": ("b43317a1-665a-4fd4-9e10-8dc9ab547c9a.dcm",
                     "b7380602f012b973973862e744ffc1660f22739e2eeb6744e9290ce691b08f1e"),
    "L058_181.dcm": ("5b0af545-18d1-4cf0-80f6-0290888c5048.dcm",
                     "59a947eca58a0e4437590ab92eb7c78cee030585c873e761bf28cf80d51acd4c"),
}
OUT = Path(__file__).resolve().parents[1] / "var" / "test-dicom"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (key, digest) in FILES.items():
        path = OUT / name
        if not (path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest):
            with urllib.request.urlopen(BASE + key, timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != digest:
                print(f"LỖI: {name} sai SHA-256")
                return 1
            path.write_bytes(data)
        print("OK", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
