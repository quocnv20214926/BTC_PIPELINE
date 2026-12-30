import unittest
from fastapi.testclient import TestClient
from assistant.config import Settings
from assistant.server import create_app
from assistant.store import MemoryStore
from assistant_samples import SIG, TR


class Server(unittest.TestCase):
    def setUp(self):
        self.st = MemoryStore(trades=[TR], signals=[SIG])
        self.c = TestClient(create_app(self.st, Settings(api_key="")))

    def test_health_index_trades(self):
        self.assertTrue(self.c.get("/health").json()["ok"])
        self.assertEqual(self.c.get("/").status_code, 200)
        self.assertEqual(self.c.get("/api/trades").json()[0]["side"], "LONG")

    def test_explain_and_404(self):
        r = self.c.get("/api/trades/latest/explain").json()
        self.assertEqual(r["mode"], "template")
        self.assertIn("LONG", r["text"])
        self.assertEqual(self.c.get("/api/trades/zzzzzz/explain").status_code, 404)

    def test_chat_feedback_roundtrip(self):
        r = self.c.post("/api/chat", json={"question": "overall performance?"}).json()
        self.assertIn(r["mode"], ("template", "blocked"))
        self.assertEqual(self.c.post("/api/feedback", json={"qa_id": r["qa_id"], "value": 1}).status_code, 200)
        self.assertEqual(self.c.post("/api/feedback", json={"qa_id": "x", "value": 1}).status_code, 404)
        self.assertEqual(self.c.post("/api/chat", json={"question": ""}).status_code, 422)

    def test_performance_bad_period(self):
        self.assertEqual(self.c.get("/api/performance?period=abc").status_code, 400)
        self.assertEqual(self.c.get("/api/performance?period=all").status_code, 200)


class ClientIp(unittest.TestCase):
    """X-Forwarded-For is only trusted when a number of trusted proxies is declared; by default the direct connection IP is used."""

    class Req:
        def __init__(self, xff, host="10.0.0.9"):
            self.headers = {"x-forwarded-for": xff} if xff is not None else {}
            self.client = type("C", (), {"host": host})() if host else None

    def test_default_ignores_header(self):
        from assistant.server import client_ip
        self.assertEqual(client_ip(self.Req("1.2.3.4"), 0), "10.0.0.9")

    def test_trusts_rightmost_hop_added_by_proxy(self):
        from assistant.server import client_ip
        # an attacker sends "6.6.6.6"; the proxy appends the real IP -> take the element the proxy added (rightmost)
        self.assertEqual(client_ip(self.Req("6.6.6.6, 7.7.7.7"), 1), "7.7.7.7")
        self.assertEqual(client_ip(self.Req("6.6.6.6, 7.7.7.7, 8.8.8.8"), 2), "7.7.7.7")

    def test_falls_back_when_header_missing_or_short(self):
        from assistant.server import client_ip
        self.assertEqual(client_ip(self.Req(None), 1), "10.0.0.9")
        self.assertEqual(client_ip(self.Req("7.7.7.7"), 2), "10.0.0.9")
        self.assertEqual(client_ip(self.Req(None, host=None), 0), "anon")

    def test_spoofed_header_does_not_bypass_rate_limit(self):
        st = MemoryStore(trades=[TR], signals=[SIG])
        c = TestClient(create_app(st, Settings(api_key="", rate_per_min=2)))
        codes = [c.get("/api/trades/latest/explain", headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(4)]
        self.assertIn(429, codes)


if __name__ == "__main__":
    unittest.main()
