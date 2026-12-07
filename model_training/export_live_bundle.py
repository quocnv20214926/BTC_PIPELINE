"""Re-export the live bundle (models_final.zip) from the CURRENT data files.

Why: the bundle history of the last 7 days before the old data_end was computed from positioning data that was
later revised, so LivePipelineTests no longer matches. Re-exporting recomputes models + history on the current CSVs.

Safe by default: writes models_final.new.zip and prints a parity report against the existing bundle.
With --replace the old bundle is kept as models_final.prev.zip and the new one becomes models_final.zip.

Run from the repo root:   python model_training/export_live_bundle.py [--replace]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_h1 as st  # noqa: E402

ART = Path("artifacts/1h_strategy_v2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace", action="store_true", help="swap the new bundle in (old one kept as .prev.zip)")
    a = ap.parse_args()

    cur, new, prev = ART / "models_final.zip", ART / "models_final.new.zip", ART / "models_final.prev.zip"
    cfg = st.load_locked(str(ART / "config_locked.json"))
    D = st.build(cfg)
    st.export_bundle(D, cfg, str(new))
    nb = st.load_bundle(new)
    print(f"new bundle: quarter {nb['trained_quarter']}, data_end {pd.to_datetime(nb['data_end_ns'], utc=True)}, "
          f"history rows {len(nb['history'])}")

    if cur.exists():
        ob = st.load_bundle(cur)
        h_old, h_new = ob["history"].set_index("t_ns"), nb["history"].set_index("t_ns")
        common = h_old.index.intersection(h_new.index)
        cut = pd.Timestamp("2026-10-28", tz="UTC").value          # start of the revised week
        for name, mask in (("before 2026-10-28", common < cut), ("from 2026-10-28", common >= cut)):
            idx = common[mask]
            if len(idx) == 0:
                continue
            dpu = (h_old.loc[idx, "p_up"] - h_new.loc[idx, "p_up"]).abs()
            dpt = (h_old.loc[idx, "p_touch"] - h_new.loc[idx, "p_touch"]).abs()
            print(f"{name}: {len(idx)} rows | max |dp_up| {dpu.max():.2e} | max |dp_touch| {dpt.max():.2e}")
        print("Expected: tiny differences before 2026-10-28; larger only in the revised week.")

    if a.replace:
        if cur.exists():
            shutil.copy2(cur, prev)
        shutil.copy2(new, cur)
        print(f"replaced {cur} (old kept as {prev})")
    else:
        print(f"not replaced. Re-run with --replace, or copy {new} over {cur} yourself.")


if __name__ == "__main__":
    main()
