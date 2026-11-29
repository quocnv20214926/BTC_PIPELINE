"""Định dạng bundle KHÔNG dùng pickle (zip): meta.json + history.npz + file XGBoost JSON + ONNX + mảng số của bộ tiền xử lý.

Lý do: joblib/pickle gắn với phiên bản Python / pandas / sklearn (nạp lại ở môi trường khác có thể hỏng hoặc chạy mã tuỳ ý).
Định dạng zip chỉ chứa JSON, mảng numpy (np.load allow_pickle=False), XGBoost JSON và ONNX; bộ tiền xử lý (QuantileTransformer)
được lưu bằng các mảng quantiles / references và dựng lại, cho kết quả giống hệt. write_bundle nhận dict đúng cấu trúc của bundle
joblib cũ (strategy_h1.export_bundle) và read_bundle trả về đúng cấu trúc đó, nên phần còn lại của code không đổi.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CONTAINER = "zip-v1"
_SKIP = ("models", "history")


def is_zip_bundle(path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return "meta.json" in z.namelist()
    except (zipfile.BadZipFile, FileNotFoundError, IsADirectoryError):
        return False


def _npz(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _load_npz(raw: bytes) -> dict:
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _nn_node(z: zipfile.ZipFile, node: dict, base: str) -> dict:
    import nn_models
    if node["kind"] == "bag":
        return {"kind": "bag", "members": [_nn_node(z, m, f"{base}/m{i}") for i, m in enumerate(node["members"])]}
    z.writestr(f"{base}/model.onnx", node["onnx"])
    z.writestr(f"{base}/prep.npz", _npz(nn_models.prep_to_arrays(node["prep"])))
    return {"kind": node["kind"], "params": node["params"], "n_classes": int(node["n_classes"]), "dir": base}


def write_bundle(raw: dict, path) -> Path:
    """raw: dict của bundle (format portable-v2). Ghi nguyên tử (file tạm rồi đổi tên)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    hist = raw["history"]
    meta = {k: v for k, v in raw.items() if k not in _SKIP}
    meta["container"] = CONTAINER
    meta["history_columns"] = list(hist.columns)
    meta["models"] = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for i, m in enumerate(raw["models"]):
            z.writestr(f"models/{i}/touch.json", m["touch_json"])
            z.writestr(f"models/{i}/dir.json", m["dir_json"])
            info = {k: v for k, v in m.items() if k not in ("touch_json", "dir_json", "nn")}
            info["nn"] = {k: _nn_node(z, node, f"models/{i}/nn/{k}") for k, node in m.get("nn", {}).items()}
            meta["models"].append(info)
        z.writestr("history.npz", _npz({c: hist[c].to_numpy() for c in hist.columns}))
        z.writestr("meta.json", json.dumps(meta, ensure_ascii=False, indent=1))
    os.replace(tmp, out)
    return out


def _read_nn(z: zipfile.ZipFile, node: dict) -> dict:
    import nn_models
    if node["kind"] == "bag":
        return {"kind": "bag", "members": [_read_nn(z, m) for m in node["members"]]}
    base = node["dir"]
    return {"kind": node["kind"], "params": node["params"], "n_classes": node["n_classes"],
            "prep": nn_models.prep_from_arrays(_load_npz(z.read(f"{base}/prep.npz"))), "onnx": z.read(f"{base}/model.onnx")}


def read_bundle(path) -> dict:
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("meta.json"))
        if meta.get("container") != CONTAINER:
            raise ValueError(f"{path}: container {meta.get('container')!r} không được hỗ trợ")
        h = _load_npz(z.read("history.npz"))
        raw = {k: v for k, v in meta.items() if k not in ("container", "history_columns", "models")}
        raw["history"] = pd.DataFrame({c: h[c] for c in meta["history_columns"]})
        raw["models"] = []
        for i, info in enumerate(meta["models"]):
            m = {k: v for k, v in info.items() if k != "nn"}
            m["touch_json"], m["dir_json"] = z.read(f"models/{i}/touch.json"), z.read(f"models/{i}/dir.json")
            m["nn"] = {k: _read_nn(z, node) for k, node in info["nn"].items()}
            raw["models"].append(m)
    return raw


def load_raw(path) -> dict:
    """Cấu trúc thô của bundle từ zip hoặc joblib cũ (dùng cho refresh_bundle, chuyển đổi)."""
    if is_zip_bundle(path):
        return read_bundle(path)
    import joblib
    return joblib.load(path)


def save_raw(raw: dict, path) -> Path:
    """Ghi theo đuôi file: .zip -> định dạng không pickle; khác -> joblib (chỉ để tương thích bundle cũ)."""
    if str(path).endswith(".zip"):
        return write_bundle(raw, path)
    import joblib
    joblib.dump(raw, path)
    return Path(path)
