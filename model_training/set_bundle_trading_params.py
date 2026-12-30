"""Copy the trading parameters of config_locked.json into the live bundle; models and prediction history stay as they are.
The bundle carries its own copy of the config, and that copy is what the live service uses.

    python model_training/set_bundle_trading_params.py [bundle.zip]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import bundle_io  # noqa: E402
from strategy_h1 import MODEL_FIELDS  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"


def main(path: Path):
    b = bundle_io.load_raw(path)
    new = json.loads((V2 / "config_locked.json").read_text(encoding="utf-8"))["config"]
    trading = [k for k in b["config"] if k in new and k not in MODEL_FIELDS and k not in ("seeds", "output_dir", "locked_from")
               and not k.endswith("_csv") and not k.startswith("csv_")]
    changed = {k: (b["config"][k], new[k]) for k in trading if b["config"][k] != new[k]}
    b["config"].update({k: v for k, (_, v) in changed.items()})
    if changed:
        bundle_io.save_raw(b, path)
    print(f"{path.name}: {changed or 'nothing to change'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else V2 / "models_final.zip")
