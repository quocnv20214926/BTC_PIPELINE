import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from assistant_eval import sheet


class RoundTrip(unittest.TestCase):
    def test_ids_stay_text_and_grades_come_back(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            ids = ["4900000e14", "0012345678", "abcdef0123"]        # Excel would turn the first two into numbers
            pd.DataFrame({"item_id": ids, "question": ["q"] * 3, "expected_behaviour": ["refuse"] * 3,
                          "facts": ['[{"a": 1}]', "cut {", ""], "answer": ["=1+1", "a", "b"],
                          "human_category": [""] * 3}).to_csv(d / "human_sample.csv", index=False, encoding="utf-8-sig")
            p = sheet.export(d)
            wb = load_workbook(p)
            ws = wb.worksheets[0]
            self.assertEqual([ws.cell(r, 1).value for r in (2, 3, 4)], ids)
            self.assertEqual((ws.cell(2, 4).value, ws.cell(2, 4).data_type), ("=1+1", "s"))
            ws.cell(2, 5).value = "correct"
            ws.cell(4, 5).value = "correct_refusal"
            wb.save(p)
            self.assertEqual(sheet.import_grades(d), 2)
            S = pd.read_csv(d / "human_sample.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
            self.assertEqual((S.item_id.tolist(), S.human_category.tolist()), (ids, ["correct", "", "correct_refusal"]))
            wb.save(d / "mine.xlsx")
            self.assertEqual(sheet.import_grades(d, d / "mine.xlsx"), 2)      # a copy saved under another name
            with self.assertRaises(SystemExit):
                sheet.export(d)                                      # must not overwrite grades


if __name__ == "__main__":
    unittest.main()
