"""Record what the submitted numbers were computed from: git state and SHA-256 of data, config, bundle and result files.
    python model_training/release_manifest.py      -> artifacts/report_v2/manifest.json
Run it again after committing, so that the commit and the 'uncommitted changes' flag are those of the submission.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = "artifacts/1h_strategy_v2"
FILES = [
    f"{V2}/config_locked.json", f"{V2}/models_final.joblib", f"{V2}/models_final.zip",
    "historical_data/BTCUSDT_5m_all.csv", "historical_data/BTCUSDT_funding.csv", "historical_data/BTCUSDT_positioning_5m.csv",
    f"{V2}/walkforward_signals.csv", f"{V2}/backtest_trades.csv", f"{V2}/exp_direction_blend/blend_results.csv",
    f"{V2}/exp_thesis_checks/arms.csv", f"{V2}/exp_thesis_checks/decomposition.csv", f"{V2}/exp_thesis_checks/costs.csv",
    "artifacts/assistant_eval/r1/records.jsonl", "artifacts/assistant_eval/r1/report.md",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    files = {f: ({"sha256": sha256(ROOT / f), "bytes": (ROOT / f).stat().st_size} if (ROOT / f).exists() else None)
             for f in FILES}
    out = ROOT / "artifacts" / "report_v2"
    out.mkdir(parents=True, exist_ok=True)
    m = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git("rev-parse", "HEAD"),
         "uncommitted_changes": bool(git("status", "--porcelain")), "files": files}
    (out / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    for f, v in files.items():
        print(f"{v['sha256'][:16] if v else 'MISSING         '}  {f}")
    print(f"commit {m['git_commit'][:7]}, uncommitted changes: {m['uncommitted_changes']}")


if __name__ == "__main__":
    main()
