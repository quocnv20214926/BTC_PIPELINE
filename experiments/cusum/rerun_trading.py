"""Trading results of the three sampling arms again from the saved predictions (no training), after a change of a trading parameter
in artifacts/1h_strategy_v2/config_locked.json: grid on dev, locked cell, test, comparison.

    python experiments/cusum/rerun_trading.py
"""
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "model_training"), str(ROOT / "experiments" / "cusum")]
import experiment as ex  # noqa: E402
import strategy_h1 as st  # noqa: E402


class AnyKey(str):
    """The saved dev folds stay valid after a data refresh: dev ends in 2024."""
    __eq__ = lambda self, other: True  # noqa: E731
    __hash__ = str.__hash__


def main(levels=(150, 300)):
    arms = ex.build_arms("full")
    st._cache_key = lambda *a: AnyKey("saved")
    for name, arm in arms.items():
        t0, D, out = time.time(), arm.D, arm.out
        res = {"arm": name, "mode": "full", "levels": {}}
        P_dev, P_test = pd.read_pickle(out / "P_dev.pkl"), pd.read_pickle(out / "P_test.pkl")
        with ex.arm_patches(arm):
            P_sel = st.walk_forward(D, arm.cfg, "dev", log=lambda *a: None)[0]
            for lvl in levels:
                c = replace(arm.cfg, min_trades_per_year=lvl)
                G = st.grid_search(D, P_sel, c)
                G.to_csv(out / f"grid_dev_{lvl}.csv", index=False)
                best = st.select_best(G)
                c = st.lock_config(c, best, G, path=str(out / f"config_locked_{lvl}.json"))
                dev, test = st.evaluate(D, P_dev, c, "dev"), st.evaluate(D, P_test, c, "test")
                st.save_result(test, replace(c, output_dir=str(out)), f"test_{lvl}")
                st.seed_table(D, P_test, c, "test").to_csv(out / f"seeds_test_{lvl}.csv")
                pd.to_pickle(ex._seed_trades(D, P_test, c, "test"), out / f"trades_test_{lvl}.pkl")
                res["levels"][lvl] = {"locked": {a: (best[a].item() if hasattr(best[a], "item") else best[a]) for a in st.GRID},
                                      "dev": dev["summary"], "test": test["summary"]}
        res["data"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ex.data_summary(arm).items()}
        ex._save_json(out / "run.json", res)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    for lvl in levels:
        C = ex.compare("full", level=lvl)
        print(f"\n===== at least {lvl} trades per year\n{C['summary'].drop(columns='description').T.to_string()}\n"
              f"{C['verdict'].to_string()}\n{ex.bootstrap_table(C['bootstrap']).to_string()}", flush=True)


if __name__ == "__main__":
    main()
