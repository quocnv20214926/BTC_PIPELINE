"""build_windows only scans the most recent windows (not O(history) on every writer write) and can be disabled with BUILD_FEATURE_SETS=0.
Needs TEST_DATABASE_URL (empty PostgreSQL)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

M5, DAY = 300_000, 86_400_000
T0 = 1_700_000_000_000 // DAY * DAY            # an arbitrary UTC day boundary
DAYS = 10
NOW = T0 + DAYS * DAY


@unittest.skipUnless(os.getenv('TEST_DATABASE_URL'), 'requires TEST_DATABASE_URL')
class BuildWindowsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['DATABASE_URL'] = os.environ['TEST_DATABASE_URL']
        os.chdir(ROOT)
        from pipeline.core import candle, metric
        from pipeline.storage import connect, init_schema, save_event
        init_schema()
        cls.connect = staticmethod(connect)
        with connect() as db:
            db.execute('TRUNCATE feature_sets, outbox, observations, raw_events CASCADE')
            for s in range(T0, NOW, M5):
                row = [s, 100, 101, 99, 100, 5, s + M5 - 1, 500, 10, 2, 200]
                save_event(db, candle('5m', row, 't', 'live', NOW))
                save_event(db, metric('ratio', '5m', {'timestamp': s + M5, 'longShortRatio': 1.0, 'longAccount': 0.5,
                                                       'shortAccount': 0.5}, 't', 'live', NOW))
                save_event(db, metric('taker', '5m', {'timestamp': s, 'buySellRatio': 1.0, 'buyVol': 1, 'sellVol': 1},
                                      't', 'live', NOW))

    def setUp(self):
        with self.connect() as db:
            db.execute('TRUNCATE feature_sets, outbox CASCADE')

    def ends(self, db):
        return [r['window_end_ms'] for r in db.execute(
            "SELECT window_end_ms FROM feature_sets WHERE timeframe='5m' ORDER BY window_end_ms")]

    def test_only_recent_windows_are_built(self):
        from pipeline.storage import build_windows
        with self.connect() as db:
            build_windows(db, 60, recent_days=2, now_ms=NOW)
            ends = self.ends(db)
        self.assertTrue(ends)
        self.assertGreaterEqual(min(ends), NOW - 2 * DAY)         # no windows older than 2 days are built
        self.assertEqual(max(ends), NOW)
        self.assertEqual(len(ends), len(set(ends)))

    def test_second_call_is_idempotent(self):
        from pipeline.storage import build_windows
        with self.connect() as db:
            first = build_windows(db, 60, recent_days=2, now_ms=NOW)
            second = build_windows(db, 60, recent_days=2, now_ms=NOW)
        self.assertGreater(first, 0)
        self.assertEqual(second, 0)

    def test_window_content_unchanged_vs_full_scan(self):
        """Windows in the most recent range are identical to those from a full scan (same id, same hash)."""
        from pipeline.storage import build_windows
        with self.connect() as db:
            build_windows(db, 60, recent_days=2, now_ms=NOW)
            part = {r['feature_set_id']: r['content_sha256'] for r in db.execute('SELECT feature_set_id,content_sha256 FROM feature_sets')}
            db.execute('TRUNCATE feature_sets, outbox CASCADE')
            build_windows(db, 60, recent_days=None, now_ms=NOW)
            full = {r['feature_set_id']: r['content_sha256'] for r in db.execute('SELECT feature_set_id,content_sha256 FROM feature_sets')}
        self.assertGreater(len(full), len(part))
        for k, v in part.items():
            self.assertEqual(full[k], v)

    def test_can_be_disabled_by_env(self):
        from pipeline.storage import build_windows
        with mock.patch.dict(os.environ, {'BUILD_FEATURE_SETS': '0'}):
            with self.connect() as db:
                self.assertEqual(build_windows(db, 60, now_ms=NOW), 0)
                self.assertEqual(db.execute('SELECT count(*) AS n FROM feature_sets').fetchone()['n'], 0)

    def test_env_default_days(self):
        from pipeline.storage import build_windows
        with mock.patch.dict(os.environ, {'FEATURE_SETS_DAYS': '1'}):
            with self.connect() as db:
                build_windows(db, 60, now_ms=NOW)
                ends = self.ends(db)
        self.assertGreaterEqual(min(ends), NOW - DAY)


if __name__ == '__main__':
    unittest.main()
