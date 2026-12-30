"""Compare production p_up / p_touch (2026-12-18..27) with an offline recompute from fresh Binance data, same bundle.

Read-only for the project: nothing outside system_eval/parity/ is written. Run from the repo root:
    python system_eval/parity/parity_check.py
Offline sources: 5m klines and funding from REST, positioning from data.binance.vision daily files.
Control: 2026-12-15 is also recomputed and compared with the history stored in the bundle.
"""
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "model_training"), str(ROOT / "data_collection")]

import collect_positioning as cp  # noqa: E402
import positioning_data as pdm  # noqa: E402
import strategy_h1 as st  # noqa: E402

H1, M5, DAY = 3_600_000, 300_000, 86_400_000
REST = "https://fapi.binance.com"
HISTORY_DAYS = 200                      # same as STRATEGY_HISTORY_DAYS in production


def ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").value // 1_000_000)


def rest(path, **params):
    url = f"{REST}{path}?{urllib.parse.urlencode(params)}"
    return json.loads(cp.download(url))


def fetch_klines(start, end):
    rows, cur = [], start
    while cur < end:
        batch = rest("/fapi/v1/klines", symbol="BTCUSDT", interval="5m", startTime=cur, endTime=end - 1, limit=1500)
        if not batch:
            break
        rows += batch
        cur = int(batch[-1][0]) + M5
        time.sleep(0.2)
    cols = {"open": 1, "high": 2, "low": 3, "close": 4, "volume": 5, "trades": 8, "taker_buy_base_asset_volume": 9}
    out = pd.DataFrame({"open_time_ms": [int(r[0]) for r in rows]})
    for name, i in cols.items():
        out[name] = [float(r[i]) for r in rows]
    return out


def fetch_funding(end):
    rows = rest("/fapi/v1/fundingRate", symbol="BTCUSDT", startTime=end - 300 * DAY, endTime=end, limit=1000)
    return pd.DataFrame({"funding_time_ms": [int(r["fundingTime"]) for r in rows],
                         "funding_rate": [float(r["fundingRate"]) for r in rows]})


def fetch_vision(kind, first: date, last: date):
    fields = cp.METRIC_FIELDS if kind == "metrics" else cp.PREMIUM_FIELDS
    rows, d = [], first
    while d <= last:
        s = d.isoformat()
        part = "metrics/BTCUSDT/BTCUSDT-metrics" if kind == "metrics" else "premiumIndexKlines/BTCUSDT/5m/BTCUSDT-5m"
        blob = cp.download(f"{cp.VISION}/{part}-{s}.zip")
        if blob is None:
            raise SystemExit(f"{kind} {s} is not on data.binance.vision yet; run again later")
        for r in cp.read_zip_csv(blob):
            rows.append([r[0], *r[2:8], s] if kind == "metrics" else [*r[:11], s])
        print(f"  {kind} {s}", flush=True)
        d += timedelta(days=1)
    df = pd.read_csv(io.StringIO(pd.DataFrame(rows, columns=fields).to_csv(index=False)))
    return df


def production_values():
    data = {}
    for line in (HERE / "live_values.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        kind, day, values, total = line.split("|")
        values = [int(v) for v in values.split()]
        assert len(values) == 24 and sum(values) == int(total), f"transcription error: {kind} day {day}"
        for hour, v in enumerate(values):
            data.setdefault(ms(f"2026-12-{int(day):02d}") + hour * H1, {})[kind] = v / 10_000
    return data


def recompute(bundle, hours, c5, funding, metrics, premium, history):
    """hours: open times of the 1h candles. Same inputs and windows as StrategyWorker.run_hour."""
    out = []
    for n, open_ms in enumerate(hours, 1):
        H = open_ms + H1
        c = c5[(c5.open_time_ms >= H - HISTORY_DAYS * DAY) & (c5.open_time_ms < H)].reset_index(drop=True)
        grid = c.open_time_ms[c.open_time_ms >= H - 20 * DAY].to_numpy(np.int64)
        pos = pdm.align(metrics, premium, grid, ref_close=c.set_index("open_time_ms")["close"])
        fund = funding[funding.funding_time_ms <= H + 60_000].tail(200)   # production asks REST for 200 rows
        row = st.predict_live(bundle, st.aggregate_1h(c), pos, fund, history)
        assert row["t_ns"] // 1_000_000 == open_ms, f"missing candle at {pd.to_datetime(open_ms, unit='ms')}"
        out.append(row)
        history = pd.concat([history, pd.DataFrame([{k: row[k] for k in ("t_ns", "p_touch", "p_up")}])])
        if n % 24 == 0:
            print(f"  computed {n}/{len(hours)} hours", flush=True)
    return pd.DataFrame(out)


def describe(name, a, b):
    d = np.abs(a - b)
    return (f"{name}: mean |diff| {d.mean():.4f}, 95% {np.quantile(d, .95):.4f}, max {d.max():.4f}, "
            f"correlation {np.corrcoef(a, b)[0, 1]:.3f}, hours with |diff| > 0.005: {(d > 0.005).sum()}/{len(d)}")


def main():
    bundle = st.load_bundle(ROOT / "artifacts/1h_strategy_v2/models_final.zip")
    cfg = bundle["config"]
    live = production_values()
    hours = sorted(live)
    end = hours[-1] + H1
    control = [ms("2026-12-15") + i * H1 for i in range(24)]

    print("downloading klines and funding ...", flush=True)
    c5 = fetch_klines(control[0] - (HISTORY_DAYS + 1) * DAY, end)
    funding = fetch_funding(end)
    print("downloading positioning ...", flush=True)
    first, last = date(2026, 11, 24), date(2026, 12, 27)
    metrics = pdm.vision_metrics(fetch_vision("metrics", first, last))
    premium = pdm.vision_premium(fetch_vision("premium", first, last))

    print("control: 2026-12-15 against the bundle history ...", flush=True)
    empty = pd.DataFrame(columns=["t_ns", "p_touch", "p_up"])
    ctl = recompute(bundle, control, c5, funding, metrics, premium, empty)
    ref = bundle["history"].set_index("t_ns").loc[ctl.t_ns]
    lines = ["CONTROL (offline recompute vs bundle history, 2026-12-15)",
             "  " + describe("p_up", ctl.p_up.to_numpy(), ref.p_up.to_numpy()),
             "  " + describe("p_touch", ctl.p_touch.to_numpy(), ref.p_touch.to_numpy())]

    print("recomputing 2026-12-18 .. 12-27 ...", flush=True)
    off = recompute(bundle, hours, c5, funding, metrics, premium, empty)
    lp = np.array([live[h]["p_up"] for h in hours])
    lt = np.array([live[h]["p_touch"] for h in hours])
    t_ns = off.t_ns.to_numpy(np.int64)
    past = bundle["history"][bundle["history"].t_ns < t_ns[0]]
    T = np.r_[past.t_ns.to_numpy(np.int64), t_ns]
    idx = np.arange(len(past), len(T))
    TT, TL, TS = st.rolling_thresholds(T, np.r_[past.p_touch.to_numpy(), lt], np.r_[past.p_up.to_numpy(), lp],
                                       idx, cfg, [cfg.touch_top], [cfg.dir_top])
    d = lp - 0.5
    live_sig = (lt >= TT[:, 0, 0]) & st._side_mask(d, TL[:, 0, 0], TS[:, 0, 0])

    lines += ["", f"PRODUCTION vs OFFLINE ({len(hours)} hours, 2026-12-18 .. 12-27)",
              "  " + describe("p_up", lp, off.p_up.to_numpy()),
              "  " + describe("p_touch", lt, off.p_touch.to_numpy()),
              f"  gate 1 (touch) hours: production values {(lt >= TT[:, 0, 0]).sum()}, offline {off.touch_ok.sum()}",
              f"  signals: production values {live_sig.sum()}, offline {off.signal.sum()}"]
    pd.DataFrame({"hour_utc": pd.to_datetime(hours, unit="ms"), "p_up_prod": lp, "p_up_offline": off.p_up,
                  "p_touch_prod": lt, "p_touch_offline": off.p_touch, "thr_long": off.thr_long,
                  "thr_short": off.thr_short, "touch_ok_offline": off.touch_ok,
                  "signal_offline": off.signal}).to_csv(HERE / "result.csv", index=False)
    (HERE / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
