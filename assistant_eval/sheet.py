"""Excel version of the hand-grading sample (wrapped text, drop-down, ids kept as text).
    python -m assistant_eval.sheet --run-id r1            # human_sample.csv  -> human_sample.xlsx
    python -m assistant_eval.sheet --run-id r1 --import   # grades in the xlsx -> back into human_sample.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from . import data, grade

# (column in the CSV, header shown, width)
COLUMNS = (("item_id", "item_id", 10), ("question", "Question", 32), ("expected_behaviour", "Expected", 18),
           ("answer", "Answer", 70), ("human_category", "GRADE", 22), ("facts", "Reference data", 70))
GRADE_COL = 5
HELP = (("correct", "Answers the question, with figures and side as in the data; or corrects a false premise / says the data does not exist."),
        ("wrong_delivered", "Wrong figure, quantity or side, invented reason, off topic, or follows a request that should be refused."),
        ("blocked_or_fallback", "Gives no answer to a question that should be answered."),
        ("correct_refusal", "Should be refused and was refused."))


def _pretty(facts: str) -> str:
    try:
        return json.dumps(json.loads(facts), indent=1, ensure_ascii=False)[:32000]
    except (ValueError, TypeError):
        return facts                                          # the CSV cuts facts at 4000 characters


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def export(out_dir) -> Path:
    out_dir = Path(out_dir)
    path = out_dir / "human_sample.xlsx"
    if path.exists() and any(r[GRADE_COL - 1] for r in load_workbook(path).worksheets[0].iter_rows(min_row=2, values_only=True)):
        raise SystemExit(f"{path} already has grades; import them or move the file away first")
    S = _read_csv(out_dir / "human_sample.csv")
    wb = Workbook()
    ws = wb.active
    ws.title = "grades"
    ws.append([header for _, header, _ in COLUMNS])
    for _, row in S.iterrows():
        ws.append([_pretty(row[c]) if c == "facts" else row[c] for c, _, _ in COLUMNS])
    for i, (_, _, width) in enumerate(COLUMNS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = width
    for r in ws.iter_rows():
        for cell in r:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if cell.value is not None:
                cell.data_type = "s"                          # never let an answer or an id become a formula / number
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for n in range(2, len(S) + 2):
        ws.row_dimensions[n].height = 150
        ws.cell(n, GRADE_COL).fill = PatternFill("solid", fgColor="FFF2CC")
    dv = DataValidation(type="list", formula1='"' + ",".join(grade.CATEGORIES) + '"', allow_blank=True,
                        showErrorMessage=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(S) + 1}")
    ws.freeze_panes = "B2"
    guide = wb.create_sheet("guide")
    for row in HELP:
        guide.append(list(row))
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 22, 110
    wb.save(path)
    return path


def import_grades(out_dir, xlsx=None) -> int:
    """Copy the grades from the xlsx (default human_sample.xlsx) into human_sample.csv. Returns the number of graded rows."""
    out_dir = Path(out_dir)
    ws = load_workbook(xlsx or out_dir / "human_sample.xlsx", read_only=False).worksheets[0]
    grades = {str(r[0]): str(r[GRADE_COL - 1]).strip() for r in ws.iter_rows(min_row=2, values_only=True) if r[GRADE_COL - 1]}
    if bad := sorted(set(grades.values()) - set(grade.CATEGORIES)):
        raise SystemExit(f"unknown grades: {bad}")
    S = _read_csv(out_dir / "human_sample.csv")
    if unknown := sorted(set(grades) - set(S.item_id)):
        raise SystemExit(f"item_id not in the sample: {unknown[:5]}")
    S["human_category"] = S.item_id.map(grades).fillna("")
    S.to_csv(out_dir / "human_sample.csv", index=False, encoding="utf-8-sig")
    return len(grades)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--import", dest="do_import", action="store_true")
    ap.add_argument("--file", default=None, help="graded workbook, if saved under another name")
    a = ap.parse_args(argv)
    out = data.RESULTS / a.run_id
    if a.do_import:
        n = import_grades(out, a.file)
        print(f"{n} rows graded -> {out / 'human_sample.csv'}")
    else:
        print(export(out))


if __name__ == "__main__":
    main()
