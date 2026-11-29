"""Phân nhóm tin bằng quy tắc dạng dữ liệu (mục 3 của thiết kế). Nhóm đầu tiên khớp được chọn.

Fed theo loại văn bản + chức danh người nói; FRED theo series_id; CoinDesk theo regex trên tiêu đề + 300 ký tự đầu
của mô tả. Muốn thêm bộ quy tắc tiếng Việt (Telegram) thì thêm các dòng RULES với source tương ứng.
"""

from __future__ import annotations

import re

import pandas as pd

ALWAYS_KEEP = frozenset({"fomc_decision", "fomc_minutes", "fed_speech_chair", "fed_speech_other",
                         "us_inflation", "us_labor", "us_activity"})
FRED_GROUPS = {"us_inflation": {"CPIAUCSL", "CPILFESL", "PCEPI", "PCEPILFE", "PPIFIS"},
               "us_labor": {"PAYEMS", "UNRATE", "ICSA", "JTSJOL"},
               "us_activity": {"RSAFS", "GDPC1", "UMCSENT"}}
BTC = r"bitcoin|\bBTC\b|crypto (?:market|prices|stocks)|digital assets?"
ALTS = (r"\bether\b|\bETH\b|ethereum|solana|\bSOL\b|\bXRP\b|ripple|dogecoin|\bDOGE\b|memecoin|meme coin|cardano|"
        r"\bADA\b|avalanche|\bAVAX\b|polkadot|chainlink|\bLINK\b|\bTON\b|toncoin|tron|\bTRX\b|shiba|\bPEPE\b|"
        r"\bSUI\b|aptos|hyperliquid|\bHYPE\b|litecoin|\bLTC\b|\bBNB\b|altcoin|token")
# (nhóm, nguồn, regex) — thứ tự quan trọng: vĩ mô / ETF trước tường thuật giá
RULES: list[tuple[str, str, str]] = [
    ("cd_etf_flows", "coindesk", r"\bETFs?\b|\bETPs?\b|inflows?|outflows?|BlackRock|\bIBIT\b|Grayscale|Fidelity|"
                                 r"spot (?:bitcoin|ether) fund"),
    ("cd_macro_fed", "coindesk", r"\bFed\b|Federal Reserve|FOMC|Powell|rate cuts?|rate hikes?|interest rates?|"
                                 r"inflation|\bCPI\b|\bPCE\b|jobs report|payrolls|treasury yields?|bond yields?|"
                                 r"\bDXY\b|dollar index|recession|\bGDP\b|unemployment|\bBOJ\b|\bECB\b"),
    ("cd_regulation", "coindesk", r"\bSEC\b|\bCFTC\b|regulat|lawmakers?|Congress|Senate|House (?:committee|bill)|"
                                  r"\bbill\b|legislat|\blaw\b|lawsuit|sues?\b|court|judge|Gensler|Atkins|MiCA|"
                                  r"stablecoin (?:bill|law|rules)|GENIUS|CLARITY|executive order|ban\b"),
    ("cd_geopolitics_trade", "coindesk", r"tariffs?|trade war|sanctions?|\bwar\b|Iran|Israel|Russia|Ukraine|"
                                         r"China|geopolit|Trump (?:says|administration|signs|threat)|"
                                         r"shutdown|election"),
    ("cd_exchange_security", "coindesk", r"hack|exploit|stolen|breach|bankrupt|insolven|collapse|"
                                         r"withdrawals? (?:halt|paused)|liquidations?|liquidated"),
    ("cd_institutional", "coindesk", r"\bStrategy\b|MicroStrategy|Saylor|treasury compan|corporate treasury|"
                                     r"buys? [\d,.]+ ?(?:BTC|bitcoin)|adds? [\d,.]+ ?(?:BTC|bitcoin)|"
                                     r"\bbanks?\b|JPMorgan|Goldman|Morgan Stanley|pension|sovereign|"
                                     r"strategic (?:bitcoin )?reserve|Metaplanet|Tesla"),
    ("cd_derivatives_onchain", "coindesk", r"funding rates?|options|open interest|futures|perpetual|basis|"
                                           r"on-?chain|miners?|hashrate|hash rate|difficulty|whales?|"
                                           r"exchange reserves|\bCME\b"),
    ("cd_market_report", "coindesk", r"(?:bitcoin|\bBTC\b|crypto)\b.*\b(?:drops?|falls?|slides?|slumps?|tumbles?|"
                                     r"plunges?|sinks?|rises?|climbs?|jumps?|surges?|rallies|rally|soars?|hits?|"
                                     r"tops?|reclaims?|breaks?|holds?|steadies|rebounds?|price)|Daybook|"
                                     r"First Mover|Asia Morning Briefing|Markets Today|market wrap"),
]


def _cd_category(text: str) -> str:
    for cat, src, rx in RULES:
        if src == "coindesk" and re.search(rx, text, re.I):
            return cat
    if re.search(ALTS, text, re.I) and not re.search(BTC, text, re.I):
        return "cd_altcoin_only"
    return "cd_other"


def _fed_category(r) -> str:
    if r.kind == "fomc_minutes":
        return "fomc_minutes"
    if r.kind == "press_monetary" and "FOMC statement" in str(r.title):
        return "fomc_decision"
    if r.kind in ("speech", "testimony"):
        return "fed_speech_chair" if r.speaker_role == "chair" else "fed_speech_other"
    return "fed_other"


def _fred_category(series_id: str) -> str:
    for cat, ids in FRED_GROUPS.items():
        if series_id in ids:
            return cat
    return "us_other"


def categorize(items: pd.DataFrame) -> pd.Series:
    out = []
    for r in items.itertuples():
        if r.source == "fed":
            out.append(_fed_category(r))
        elif r.source == "fred":
            out.append(_fred_category(r.series_id or str(r.id).split(":")[1]))
        else:
            out.append(_cd_category(f"{r.title} {str(r.text)[:300]}"))
    return pd.Series(out, index=items.index, name="category")
