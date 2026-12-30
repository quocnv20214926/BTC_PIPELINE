"""Puts the project folders on sys.path; imported first by every test module that needs one of them."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("", "data_collection", "model_training", "experiments", "experiments/cusum", "llm_branch/llm", "llm_branch/filter",
          "llm_branch/sources"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
