"""Test bộ lọc tin. Chạy từ gốc BTC_PIPELINE:
    python -m unittest discover -s llm_branch/filter -p "test_*.py" -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

UTC = "UTC"


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


def cd_rows(rows):
    """Bảng tin CoinDesk giả theo đúng cột của load_items."""
    out = []
    for i, (title, t, section) in enumerate(rows):
        out.append({"id": f"coindesk:u{i}", "source": "coindesk", "kind": "article", "section": section,
                    "avail_utc": ts(t), "title": title, "text": "", "url": f"u{i}", "speaker_role": None,
                    "series_id": None})
    return pd.DataFrame(out)


def fed_rows(rows):
    out = []
    for i, (title, kind, t) in enumerate(rows):
        out.append({"id": f"fed:f{i}", "source": "fed", "kind": kind, "section": None, "avail_utc": ts(t),
                    "title": title, "text": "x " * 50, "url": f"f{i}", "speaker_role": None, "series_id": None})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- Task 1
class TestItems(unittest.TestCase):
    def test_fed_role(self):
        from items import fed_role
        self.assertEqual(fed_role("Speech by Chair Powell on the economic outlook"), "chair")
        self.assertEqual(fed_role("Testimony by Chair Powell on monetary policy"), "chair")
        self.assertEqual(fed_role("Speech by Vice Chair Jefferson on economic shocks"), "vice_chair")
        self.assertEqual(fed_role("Speech by Vice Chair for Supervision Bowman on banking"), "vice_chair")
        self.assertEqual(fed_role("Speech by Governor Waller on the economic outlook"), "governor")
        self.assertIsNone(fed_role("Federal Reserve issues FOMC statement"))

    def test_clean_drops_coindesk_sections(self):
        from items import clean
        D = cd_rows([("Bitcoin rises on ETF demand", "2024-03-01 10:00", "markets"),
                     ("Why bitcoin will win", "2024-03-01 11:00", "opinion"),
                     ("Consensus panel recap", "2024-03-01 12:00", "consensus-toronto-2025-coverage"),
                     ("CoinDesk 20 Performance Update: SOL leads", "2024-03-01 13:00", "coindesk-indices"),
                     ("CoinDesk 20 Performance Update: XRP gains", "2024-03-01 14:00", "markets")])
        C = clean(D)
        self.assertEqual(list(C.title), ["Bitcoin rises on ETF demand"])

    def test_clean_fed_speech_topics(self):
        from items import clean
        D = fed_rows([("Speech by Governor Waller on the economic outlook", "speech", "2024-03-01 04:59"),
                      ("Speech by Vice Chair for Supervision Bowman on modernizing banking supervision", "speech",
                       "2024-03-02 04:59"),
                      ("Welcoming remarks by Governor Waller at the Fed Challenge", "speech", "2024-03-03 04:59"),
                      ("Federal Reserve issues FOMC statement", "press_monetary", "2024-03-20 18:00")])
        C = clean(D)
        self.assertEqual(sorted(C.title), ["Federal Reserve issues FOMC statement",
                                           "Speech by Governor Waller on the economic outlook"])
        self.assertEqual(C.set_index("title").loc["Speech by Governor Waller on the economic outlook", "speaker_role"],
                         "governor")

    def test_dedupe_within_24h(self):
        from items import clean
        D = cd_rows([("Bitcoin drops to $92,000 as holders sell", "2024-12-30 10:00", "markets"),
                     ("Bitcoin drops to $92,000 as long-term holders sell", "2024-12-30 15:00", "markets")])
        C = clean(D)
        self.assertEqual(len(C), 1)
        self.assertEqual(C.iloc[0].avail_utc, ts("2024-12-30 10:00"))

    def test_dedupe_not_after_24h(self):
        from items import clean
        D = cd_rows([("Bitcoin drops to $92,000 as holders sell", "2024-12-30 10:00", "markets"),
                     ("Bitcoin drops to $92,000 as long-term holders sell", "2024-12-31 16:00", "markets")])
        self.assertEqual(len(clean(D)), 2)

    def test_condense_minutes(self):
        from items import condense
        text = "intro " * 5000 + "Participants' Views on Current Conditions and the Economic Outlook " + "word " * 4000
        out = condense("fomc_minutes", text)
        self.assertTrue(out.startswith("Participants' Views on Current Conditions"))
        self.assertLessEqual(len(out.split()), 2000)
        self.assertEqual(len(condense("speech", "w " * 3000).split()), 800)
        stmt = "The Committee decided " * 100
        self.assertEqual(condense("press_monetary", stmt), stmt)

    def test_fred_line(self):
        from items import fred_line
        self.assertEqual(fred_line("CPI (SA)", "2026-10-01", 337.476, 0.3503, "pct", 0.6485),
                         "CPI (SA) 2026-10: +0.35% so với kỳ trước (kỳ trước: +0.65%)")
        self.assertEqual(fred_line("Unemployment rate (%)", "2026-10-01", 4.1, None, "level", None),
                         "Unemployment rate (%) 2026-10: 4.1")

    def test_jaccard(self):
        from items import jaccard
        self.assertEqual(jaccard("Bitcoin rises", "bitcoin rises"), 1.0)
        self.assertEqual(jaccard("alpha beta", "gamma delta"), 0.0)


# --------------------------------------------------------------------------- Task 2
class TestCategorize(unittest.TestCase):
    def cat(self, D):
        from categorize import categorize
        return list(categorize(D))

    def test_categorize_fed(self):
        D = fed_rows([("Federal Reserve issues FOMC statement", "press_monetary", "2024-03-20 18:00"),
                      ("Minutes of the Federal Open Market Committee", "fomc_minutes", "2024-04-10 18:00"),
                      ("Speech by Chair Powell on the economic outlook", "speech", "2024-04-11 03:59"),
                      ("Speech by Governor Waller on the economic outlook", "speech", "2024-04-12 03:59"),
                      ("Minutes of the Board's discount rate meetings", "press_monetary", "2024-04-13 18:00")])
        from items import fed_role
        D["speaker_role"] = D.title.map(fed_role)
        self.assertEqual(self.cat(D), ["fomc_decision", "fomc_minutes", "fed_speech_chair", "fed_speech_other",
                                       "fed_other"])

    def test_categorize_fred(self):
        D = pd.DataFrame([{"id": f"fred:{s}:2024-01-01", "source": "fred", "kind": "release", "section": None,
                           "avail_utc": ts("2024-02-01 13:30"), "title": s, "text": "", "url": "",
                           "speaker_role": None, "series_id": s} for s in ("CPILFESL", "ICSA", "GDPC1")])
        self.assertEqual(self.cat(D), ["us_inflation", "us_labor", "us_activity"])

    def test_categorize_coindesk(self):
        cases = [("Bitcoin ETFs See $500M Inflows as BlackRock's IBIT Leads", "cd_etf_flows"),
                 ("Powell Signals Rate Cut as Inflation Cools", "cd_macro_fed"),
                 ("SEC Sues Exchange Over Unregistered Securities", "cd_regulation"),
                 ("Trump Tariffs Rattle Crypto Markets", "cd_geopolitics_trade"),
                 ("Strategy Buys 10,000 BTC", "cd_institutional"),
                 ("Bybit Hacked for $1.4B", "cd_exchange_security"),
                 ("Bitcoin Drops to $92,000 as Long-Term Holders Take Profit", "cd_market_report"),
                 ("Bitcoin Funding Rates Flip Negative", "cd_derivatives_onchain"),
                 ("Solana Memecoin Surges 300%", "cd_altcoin_only"),
                 ("Crypto Startup Hires New CMO", "cd_other")]
        D = cd_rows([(t, "2024-05-01 10:00", "markets") for t, _ in cases])
        self.assertEqual(self.cat(D), [c for _, c in cases])

    def test_always_keep(self):
        from categorize import ALWAYS_KEEP
        self.assertEqual(ALWAYS_KEEP, frozenset({"fomc_decision", "fomc_minutes", "fed_speech_chair",
                                                 "fed_speech_other", "us_inflation", "us_labor", "us_activity"}))


# --------------------------------------------------------------------------- Task 3
SIG5 = 0.001                                   # độ lệch chuẩn lợi suất 5m của giá giả
SIG4 = SIG5 * np.sqrt(48)


def fake_prices(days=120, seed=0, start="2024-01-01"):
    idx = pd.date_range(start, periods=days * 288, freq="5min", tz=UTC)
    r = np.random.default_rng(seed).normal(0, SIG5, len(idx))
    return pd.Series(np.cumsum(r), index=idx)


def add_drift(s: pd.Series, t0: pd.Timestamp, hours: float, total: float) -> pd.Series:
    """Cộng dần `total` (log) vào giá trên [t0, t0 + hours): mỗi nến một phần bằng nhau, sau đó giữ mức."""
    s = s.copy()
    n = int(hours * 12)
    i0 = s.index.get_indexer([t0])[0]
    inc = np.zeros(len(s))
    inc[i0:i0 + n] = total / n
    return s + np.cumsum(inc)


def events(cat, times, source="coindesk"):
    return pd.DataFrame({"id": [f"{cat}{i}" for i in range(len(times))], "source": source, "category": cat,
                         "avail_utc": pd.DatetimeIndex(times)})


class TestImpact(unittest.TestCase):
    def test_event_stats_known_jump(self):
        from impact import event_stats
        t = ts("2024-02-01 12:00")
        up = add_drift(fake_prices(40), t, 0.25, 5 * SIG4)
        st = event_stats(up, pd.DatetimeIndex([t]))
        self.assertGreater(st.post.iloc[0], 4)
        pre = add_drift(fake_prices(40), t - pd.Timedelta(minutes=30), 0.25, 5 * SIG4)
        st = event_stats(pre, pd.DatetimeIndex([t]))
        self.assertGreater(st.pre.iloc[0], 4)
        self.assertLess(st.post.iloc[0], 2)

    def test_event_stats_gap_dropped(self):
        from impact import event_stats, group_impact
        t = ts("2024-02-01 12:00")
        s = fake_prices(40)
        s = s.drop(s.index[(s.index > t) & (s.index <= t + pd.Timedelta(hours=1))])
        self.assertTrue(event_stats(s, pd.DatetimeIndex([t])).post.isna().iloc[0])
        T = group_impact(events("cd_other", [t]), s, "2024-01-01", "2025-01-01", n_boot=50)
        self.assertEqual(int(T.set_index("category").loc["cd_other", "dropped"]), 1)

    def test_baseline_same_slot(self):
        from impact import baseline_times
        t = ts("2024-03-06 13:30")                     # thứ Tư
        B = baseline_times(t)
        self.assertEqual(len(B), 8)
        for b in B:
            self.assertEqual((b.dayofweek, b.hour, b.minute), (2, 13, 30))
            self.assertEqual((b - t) % pd.Timedelta(days=7), pd.Timedelta(0))
            self.assertNotEqual(b, t)

    def test_baseline_edge_of_data(self):
        from impact import group_impact
        s = fake_prices(20)                            # 2024-01-01 .. 2024-01-20
        ok = ts("2024-01-10 12:00")                    # -1 tuần thiếu lịch sử sigma, +1 tuần có -> 1 mốc -> bỏ
        T = group_impact(events("cd_other", [ok]), s, "2024-01-01", "2025-01-01", n_boot=50)
        self.assertEqual(int(T.set_index("category").loc["cd_other", "dropped"]), 1)
        s = fake_prices(40)                            # giờ có +1 và +2 tuần -> 2 mốc -> giữ
        T = group_impact(events("cd_other", [ok]), s, "2024-01-01", "2025-01-01", n_boot=50)
        row = T.set_index("category").loc["cd_other"]
        self.assertEqual((int(row["n"]), int(row["dropped"])), (1, 0))

    def test_group_rules(self):
        from impact import group_impact
        s = fake_prices(120, seed=1)
        days = [ts("2024-01-12") + pd.Timedelta(days=2 * k) for k in range(40)]
        news = [d + pd.Timedelta(hours=2) for d in days]
        report = [d + pd.Timedelta(hours=10) for d in days]
        noise = [d + pd.Timedelta(hours=18) for d in days]
        for t in news:
            s = add_drift(s, t, 2, 4 * SIG4)
        for t in report:
            s = add_drift(s, t - pd.Timedelta(hours=3), 3, 5 * SIG4)
            s = add_drift(s, t, 2, 2 * SIG4)
        E = pd.concat([events("cd_etf_flows", news), events("cd_market_report", report),
                       events("cd_other", noise)], ignore_index=True)
        T = group_impact(E, s, "2024-01-01", "2025-01-01", n_boot=300).set_index("category")
        n = T.loc["cd_etf_flows"]
        self.assertTrue(n.keep and not n.reactive and n.ci_lo > 1)
        self.assertAlmostEqual(n.weight, n.impact)
        r = T.loc["cd_market_report"]
        self.assertTrue(r.reactive)
        if r.keep:
            self.assertAlmostEqual(r.weight, 0.5 * r.impact)
        z = T.loc["cd_other"]
        self.assertFalse(z.keep)
        self.assertEqual(z.weight, 0)

    def test_baseline_exclusion_any_time_unit(self):
        """Điểm mốc trùng tin cùng nhóm (+-14 ngày) phải bị bỏ, dù cột thời gian là ns hay us."""
        from impact import group_impact
        s = fake_prices(120, seed=1)
        news = [ts("2024-01-12 02:00") + pd.Timedelta(days=2 * k) for k in range(40)]
        for t in news:
            s = add_drift(s, t, 2, 4 * SIG4)
        for unit in ("ns", "us"):
            E = events("cd_etf_flows", news)
            E["avail_utc"] = E["avail_utc"].astype(f"datetime64[{unit}, UTC]")
            T = group_impact(E, s, "2024-01-01", "2025-01-01", n_boot=50).set_index("category")
            self.assertGreater(T.loc["cd_etf_flows"].impact, 3, unit)

    def test_small_group(self):
        from impact import group_impact
        s = fake_prices(60, seed=2)
        times = [ts("2024-01-15 13:30") + pd.Timedelta(days=2 * k) for k in range(10)]
        E = pd.concat([events("cd_etf_flows", times), events("us_labor", [t + pd.Timedelta(hours=3) for t in times],
                                                             source="fred")], ignore_index=True)
        T = group_impact(E, s, "2024-01-01", "2025-01-01", n_boot=50).set_index("category")
        self.assertFalse(T.loc["cd_etf_flows"].keep)
        self.assertTrue(T.loc["us_labor"].keep)
        self.assertGreaterEqual(T.loc["us_labor"].weight, 1.0)

    def test_weights_roundtrip(self):
        import tempfile
        from impact import load_weights, save_weights
        T = pd.DataFrame({"category": ["a"], "weight": [1.5], "keep": [True], "reactive": [False]})
        p = Path(tempfile.mkdtemp()) / "w.json"
        save_weights(T, p)
        self.assertEqual(load_weights(p), {"a": {"weight": 1.5, "keep": True, "reactive": False}})


# --------------------------------------------------------------------------- Task 4
W = {"cd_etf_flows": {"weight": 2.0, "keep": True, "reactive": False},
     "cd_market_report": {"weight": 1.0, "keep": True, "reactive": True},
     "cd_other": {"weight": 0.0, "keep": False, "reactive": False},
     "us_labor": {"weight": 1.0, "keep": True, "reactive": False},
     "fomc_decision": {"weight": 1.5, "keep": True, "reactive": False}}
for i in range(10):
    W[f"cd_g{i}"] = {"weight": 1.0, "keep": True, "reactive": False}


def digest_items(rows):
    """rows: (category, source, avail, title, text)."""
    return pd.DataFrame([{"id": f"x{i}", "source": src, "kind": "k", "section": None, "avail_utc": ts(t),
                          "title": title, "text": text, "url": "", "speaker_role": None, "series_id": None,
                          "category": cat} for i, (cat, src, t, title, text) in enumerate(rows)])


class TestDigest(unittest.TestCase):
    D = ts("2025-03-10")

    def test_window_excludes_D(self):
        from digest import build_digest
        I = digest_items([("cd_etf_flows", "coindesk", "2025-03-10 00:00", "AT_D", ""),
                          ("cd_etf_flows", "coindesk", "2025-03-09 23:59", "BEFORE_D", ""),
                          ("cd_etf_flows", "coindesk", "2025-03-02 23:59", "TOO_OLD", ""),
                          ("cd_etf_flows", "coindesk", "2025-03-03 00:00", "OLDEST_OK", "")])
        md, sel = build_digest(I, W, self.D)
        self.assertEqual(sorted(sel.title), ["BEFORE_D", "OLDEST_OK"])
        self.assertNotIn("AT_D", md)

    def test_no_coindesk_day(self):
        from digest import build_digest
        I = digest_items([("us_labor", "fred", "2025-03-07 13:30", "Nonfarm payrolls", "NFP +151"),
                          ("fomc_decision", "fed", "2025-03-05 19:00", "FOMC statement", "held rates")])
        md, sel = build_digest(I, W, self.D)
        self.assertIn("## Fed", md)
        self.assertIn("## Số liệu kinh tế Mỹ", md)
        self.assertIn("## Tin crypto (CoinDesk)\n\n(không có tin)", md)
        self.assertEqual(len(sel), 2)

    def test_caps(self):
        from digest import build_digest
        one = digest_items([("cd_etf_flows", "coindesk", f"2025-03-08 {h:02d}:{m:02d}", f"t{h}{m}", "")
                            for h in range(10) for m in range(0, 60, 6)])
        self.assertEqual(len(build_digest(one, W, self.D)[1]), 8)
        many = digest_items([(f"cd_g{g}", "coindesk", f"2025-03-08 {g:02d}:{m:02d}", f"g{g}m{m}", "")
                             for g in range(10) for m in range(10)])
        self.assertEqual(len(build_digest(many, W, self.D)[1]), 40)
        rep = digest_items([("cd_market_report", "coindesk", f"2025-03-08 10:{m:02d}", f"r{m}", "")
                            for m in range(20)])
        self.assertEqual(len(build_digest(rep, W, self.D)[1]), 5)

    def test_weight_zero_excluded(self):
        from digest import build_digest
        I = digest_items([("cd_other", "coindesk", "2025-03-08 10:00", "noise", ""),
                          ("cd_unknown", "coindesk", "2025-03-08 11:00", "unknown group", "")])
        self.assertEqual(len(build_digest(I, W, self.D)[1]), 0)

    def test_budget(self):
        from digest import build_digest
        long = "word " * 2000                                 # ~10k ký tự mỗi tin
        I = digest_items([("fomc_decision", "fed", "2025-03-05 19:00", "FOMC statement", long)]
                         + [("cd_etf_flows", "coindesk", f"2025-03-08 {h:02d}:00", f"c{h}", long) for h in range(8)])
        md, sel = build_digest(I, W, self.D, budget_tokens=6000)
        self.assertLessEqual(len(md) / 4, 6000 * 1.05)
        self.assertIn("FOMC statement", md)

    def test_recency(self):
        from digest import build_digest
        I = digest_items([("cd_etf_flows", "coindesk", "2025-03-09 00:00", "new", ""),
                          ("cd_etf_flows", "coindesk", "2025-03-04 00:00", "old", "")])
        sel = build_digest(I, W, self.D)[1].set_index("title")
        self.assertAlmostEqual(sel.loc["old", "score"] / sel.loc["new", "score"], 0.5 ** (5 / 3))


class TestReviewFixes(unittest.TestCase):
    def test_calibration_never_reads_prices_after_end(self):
        """I1: giá sau calib_end (+ cửa sổ post) không được ảnh hưởng tới kết quả đo."""
        from impact import group_impact
        s = fake_prices(120, seed=3)
        end = "2024-03-01"
        t = [ts("2024-02-27 12:00"), ts("2024-02-20 12:00")]
        cut = s[s.index < ts(end) + pd.Timedelta(hours=4)]
        wild = s.copy()
        late = wild.index >= ts(end) + pd.Timedelta(hours=4)
        wild[late] = wild[late] + np.cumsum(np.random.default_rng(9).normal(0, 50 * SIG5, late.sum()))
        a = group_impact(events("cd_other", t), cut, "2024-01-01", end, n_boot=50).set_index("category")
        b = group_impact(events("cd_other", t), wild, "2024-01-01", end, n_boot=50).set_index("category")
        self.assertAlmostEqual(a.loc["cd_other", "impact"], b.loc["cd_other", "impact"])

    def test_horizon24_measures_speech_from_avail(self):
        """I4: ở khung 24h, phát biểu Fed được đo từ avail_utc (không lùi sang 00:00 ngày D+2)."""
        from impact import group_impact
        s = fake_prices(150, seed=4)
        times = [ts("2024-01-16 04:59") + pd.Timedelta(days=3 * k) for k in range(30)]
        for t in times:
            s = add_drift(s, (t + pd.Timedelta(hours=2)).floor("5min"), 6, 6 * SIG4)
        T = group_impact(events("fed_speech_other", times, "fed"), s, "2024-01-01", "2025-01-01",
                         n_boot=100, horizon_h=24).set_index("category")
        self.assertGreater(T.loc["fed_speech_other", "impact"], 1.5)

    def test_official_group_under_30_kept_if_significant(self):
        """I2 (spec §4): nhóm Fed/FRED ngoài ALWAYS_KEEP dưới 30 tin vẫn giữ nếu ci_lo > 1; CoinDesk thì không."""
        from impact import group_impact
        s = fake_prices(150, seed=5)
        a = [ts("2024-01-12 18:00") + pd.Timedelta(days=4 * k) for k in range(20)]
        b = [t + pd.Timedelta(hours=1) for t in a]
        for t in a + b:
            s = add_drift(s, t, 2, 5 * SIG4)
        E = pd.concat([events("fed_other", a, "fed"), events("cd_etf_flows", b)], ignore_index=True)
        T = group_impact(E, s, "2024-01-01", "2025-01-01", n_boot=200).set_index("category")
        self.assertTrue(T.loc["fed_other", "keep"])
        self.assertFalse(T.loc["cd_etf_flows", "keep"])

    def test_fed_other_overlapping_fomc_not_measured(self):
        """I3: thông cáo Fed khác ra cùng giờ (+-1h) với FOMC không được tính vào tác động của fed_other."""
        from impact import group_impact
        s = fake_prices(60, seed=6)
        f = [ts("2024-01-31 19:00")]
        o = [ts("2024-01-31 19:00"), ts("2024-02-07 15:00"), ts("2024-02-14 15:00")]
        E = pd.concat([events("fomc_decision", f, "fed"), events("fed_other", o, "fed")], ignore_index=True)
        T = group_impact(E, s, "2024-01-01", "2025-01-01", n_boot=50).set_index("category")
        self.assertEqual(int(T.loc["fed_other", "n"]), 2)

    def test_coindesk_edited_late_dropped(self):
        """I7: bài CoinDesk bị sửa muộn mang tiêu đề bản sửa (thông tin tương lai) -> bỏ."""
        from items import clean
        C = cd_rows([("BTC ETF inflows hit record", "2025-01-01 10:00", "markets"),
                     ("Bitcoin price rises after hack news", "2025-01-02 10:00", "markets")])
        C["edited_late"] = [False, True]
        self.assertEqual(list(clean(C).title), ["BTC ETF inflows hit record"])

    def test_fred_line_rate_and_index_changes(self):
        """I6: chuỗi mức (thất nghiệp, chỉ số tâm lý) in thay đổi so với kỳ trước."""
        from items import fred_line
        self.assertIn("+0.10 điểm %", fred_line("Unemployment rate (%)", "2025-01-01", 4.1, 0.1, "pp", -0.1))
        self.assertIn("+1.3", fred_line("UMich sentiment", "2025-01-01", 71.1, 1.3, "diff1", None))


if __name__ == "__main__":
    unittest.main()
