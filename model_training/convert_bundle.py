"""Chuyển bundle joblib (pickle) sang định dạng zip không pickle, rồi KIỂM TRA dự báo giống hệt trước khi giữ.

    python model_training/convert_bundle.py                       # models_final.joblib -> models_final.zip (cùng thư mục)
    python model_training/convert_bundle.py --src X.joblib --dst Y.zip

Không xoá / sửa file nguồn. Chỉ nạp file joblib do chính mình tạo (joblib = pickle).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import bundle_io  # noqa: E402
import strategy_h1 as st  # noqa: E402


def convert(src: Path, dst: Path, log=print) -> Path:
    warnings.filterwarnings("ignore")
    raw = bundle_io.load_raw(src)
    bundle_io.write_bundle(raw, dst)
    a, b = st.load_bundle(src), st.load_bundle(dst)
    rng = np.random.default_rng(0)
    n = 400
    xt, xd = rng.normal(size=(n, len(a["touch_names"]))), rng.normal(size=(n, len(a["dir_names"])))
    ts = np.arange(n, dtype=np.int64) * 3_600_000_000_000
    pa, pb = st.predict_bundle(a, xt, xd, ts), st.predict_bundle(b, xt, xd, ts)
    err = max(float(np.abs(pa[0] - pb[0]).max()), float(np.abs(pa[1] - pb[1]).max()))
    same_hist = a["history"].reset_index(drop=True).equals(b["history"].reset_index(drop=True))
    if err > 0 or not same_hist or a["config"] != b["config"]:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"bundle zip khác bản gốc (sai số dự báo {err:.2e}, lịch sử trùng {same_hist}) - đã xoá {dst}")
    log(f"{src.name} ({src.stat().st_size / 1e6:.1f} MB) -> {dst.name} ({dst.stat().st_size / 1e6:.1f} MB); "
        f"dự báo giống hệt trên {n} hàng ngẫu nhiên; lịch sử {len(b['history'])} giờ; quý {b['trained_quarter']}")
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/1h_strategy_v2/models_final.joblib")
    ap.add_argument("--dst", default="")
    a = ap.parse_args()
    src = Path(a.src) if Path(a.src).is_absolute() else ROOT / a.src
    convert(src, Path(a.dst) if a.dst else src.with_suffix(".zip"))
