"""Safety checks that need no internet and no real keys. From this folder's parent:
    .venv/bin/python -m unittest discover -s tests"""
import datetime as dt
import io
import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab import bars as B, brokers as BR, convert as CV, features as FE, keystore as K, prices as P, swing_pf as PF  # noqa: E402
from sm import market as M, safe, store  # noqa: E402

IST = M.IST


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def patch(self, obj, name, value):
        p = mock.patch.object(obj, name, value)
        p.start()
        self.addCleanup(p.stop)


def table(times, close=None):
    ix = pd.DatetimeIndex([pd.Timestamp(t, tz=IST) for t in times])
    c = np.arange(1.0, len(ix) + 1) if close is None else np.asarray(close, float)
    return pd.DataFrame({k: c for k in ("open", "high", "low", "close")} | {"volume": 1.0}, index=ix)


class Names(Case):
    def test_only_symbols_become_file_names(self):
        for ok in ("RELIANCE", "m&m", "BAJAJ-AUTO", "360ONE", "^NSEI", "NIFTY_FIN_SERVICE.NS"):
            self.assertEqual(safe.symbol_file(self.d, ok, ".json").parent, self.d)
        for bad in ("../settings", "..", "/etc/x", "a/b", "a\\b", "", ".hidden", "A\nB", "A\0", "C:X", "A" * 60):
            with self.assertRaises(ValueError, msg=bad):
                safe.symbol_file(self.d, bad, ".json")

    def test_links(self):
        self.assertEqual(safe.link("https://a.in/x"), "https://a.in/x")
        for bad in ("javascript:alert(1)", "data:text/html,x", "file:///etc/passwd", "", None, "https://a b"):
            self.assertEqual(safe.link(bad), "https://news.google.com/")

    def test_only_this_computers_pages(self):
        ok = safe.local_request
        self.assertTrue(ok({"Host": "localhost:8810"}, "/api/x"))
        self.assertTrue(ok({"Host": "127.0.0.1:8810", "Sec-Fetch-Site": "same-origin"}, "/api/x"))
        self.assertFalse(ok({"Host": "evil.example:8810"}, "/"))
        self.assertFalse(ok({}, "/"))
        self.assertFalse(ok({"Host": "localhost:8810", "Sec-Fetch-Site": "cross-site"}, "/api/x"))


class Runs:
    """If anything opens this as a pickle the old way, it leaves a file behind."""
    def __init__(self, mark):
        self.mark = mark

    def __reduce__(self):
        return os.system, (f'echo ran > "{self.mark}"',)


class Files(Case):
    def test_round_trip(self):
        t = pd.DataFrame({"sym": ["A", "M&M"], "d_in": [dt.date(2026, 1, 1), dt.date(2026, 1, 2)], "net": [1.5, np.nan], "n": [1, 2], "up": [True, False]})
        store.save(t, self.d / "t.npz")
        pd.testing.assert_frame_equal(store.load(self.d / "t.npz"), t)
        b = table(["2026-12-28 09:15", "2026-12-29 09:15"])
        store.save({"A": b, "IDX:NIFTY 50": b}, self.d / "h.npz")
        self.assertEqual(list(store.load(self.d / "h.npz")), ["A", "IDX:NIFTY 50"])
        pd.testing.assert_frame_equal(store.load(self.d / "h.npz")["A"], b, check_freq=False)

    def test_a_planted_file_is_never_run(self):
        mark, f = self.d / "ran", self.d / "x.npz"
        arr = io.BytesIO()
        np.savez(arr, head=np.array([Runs(str(mark))], dtype=object))
        for raw in (pickle.dumps(Runs(str(mark))), arr.getvalue(), b"", b"PK\x03\x04cut"):
            f.write_bytes(raw)
            with self.assertRaises(store.Damaged):
                store.load(f)
            self.assertIsNone(store.load_or_none(f))
            self.assertFalse(f.exists())                       # set aside
        for bad in (Runs(str(mark)), {"a": Runs(str(mark))}):
            (self.d / "old.pkl").write_bytes(pickle.dumps(bad))
            with self.assertRaises(CV.Refused):
                CV.read(self.d / "old.pkl")
        self.assertFalse(mark.exists())

    def test_old_price_files_can_be_converted(self):
        b = table(["2026-12-28 09:15", "2026-12-29 09:15"])
        b.to_pickle(self.d / "A.pkl")
        pd.testing.assert_frame_equal(CV.read(self.d / "A.pkl"), b, check_freq=False)


class Bars(Case):
    def setUp(self):
        super().setUp()
        self.patch(B, "ROOT", self.d)

    def test_one_row_a_day(self):
        B.save("A", "1d", table(["2026-12-24 09:15", "2026-12-28 10:30:12"], [1, 2]))
        B.save("A", "1d", table(["2026-12-28 09:15", "2026-12-29 09:15"], [3, 4]))
        d = B.load("A", "1d")
        self.assertEqual(list(d.close), [1, 3, 4])
        mixed = table(["2026-12-28 09:15", "2026-12-28 10:30:12", "2026-12-29 11:00:01", "2026-12-29 14:00:01"], [3, 2, 5, 6])
        self.assertEqual(list(B.clean(mixed, "1d").close), [3, 6])    # the finished bar, else the latest reading

    def test_the_last_trade_is_not_a_bar(self):
        x = table(["2026-12-29 09:15", "2026-12-29 09:20", "2026-12-29 09:23:41"])
        self.assertEqual(len(B.clean(x, "5m")), 2)

    def test_an_unfinished_day_is_left_out(self):
        x = table(["2026-12-28 09:15", "2026-12-29 09:15"])
        self.assertEqual(len(B.finished(x, dt.datetime(2026, 12, 29, 11, 0, tzinfo=IST))), 1)
        self.assertEqual(len(B.finished(x, dt.datetime(2026, 12, 29, 15, 45, tzinfo=IST))), 2)
        self.assertEqual(len(B.finished(x, dt.datetime(2026, 12, 30, 8, 0, tzinfo=IST))), 2)

    def test_when_to_download_again(self):
        at = lambda *a: dt.datetime(*a, tzinfo=IST)
        self.assertEqual(B.last_close(at(2026, 12, 29, 15, 44)), at(2026, 12, 28, 15, 45).timestamp())
        self.assertEqual(B.last_close(at(2026, 12, 29, 16, 0)), at(2026, 12, 29, 15, 45).timestamp())
        self.assertEqual(B.last_close(at(2026, 12, 27, 12, 0)), at(2026, 12, 25, 15, 45).timestamp())     # Sunday: Friday's

    def test_today_uses_yesterdays_trend_with_or_without_a_row_for_today(self):
        n = 80
        days = pd.bdate_range("2026-09-01", periods=n)
        dly = table([f"{d.date()} 09:15" for d in days], 100 + np.arange(n))
        five = table([f"{d.date()} {t}" for d in days[-3:] for t in ("09:15", "09:20", "09:25")], np.arange(9) + 100)
        a, b = FE.build(five, dly), FE.build(five, dly.iloc[:-1])
        for k in ("dup", "ddn", "datr_pct", "d_ret5", "nr7"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        self.assertTrue(a["dup"].all())


class Portfolio(Case):
    def test_money_from_a_sale_is_not_spent_before_the_sale(self):
        days = [dt.date(2026, 1, d) for d in (5, 6, 7, 8)]
        O = pd.DataFrame({"A": [100.0] * 4, "B": [100.0] * 4}, index=days)
        C = pd.DataFrame({"A": [100.0, 100, 100, 100], "B": [100.0, 200, 200, 200]}, index=days)
        t = pd.DataFrame({"sym": ["A", "B"], "d_in": [days[0], days[1]], "d_out": [days[1], days[2]], "gross": [10.0, 5.0], "rs63": [1.0, 1.0], "strat": "x"})
        e, log = PF.simulate(t, O, C, k=1)
        self.assertEqual(list(log.sym), ["A"])                 # B's buy was at the open; A was sold later that day


class Fake:
    """Stands in for the Keychain: same limits as the Windows store, which are the tighter ones."""
    def __init__(self):
        self.d, self.broken = {}, False

    def _go(self):
        if self.broken:
            raise RuntimeError("denied")

    def get_password(self, s, u):
        self._go()
        return self.d.get((s, u))

    def set_password(self, s, u, p):
        self._go()
        if len(p.encode("utf-16-le")) > 2560:
            raise ValueError("too long")
        self.d[(s, u)] = p

    def delete_password(self, s, u):
        self._go()
        del self.d[(s, u)]


Fake.__module__ = "keyring.backends.macOS"
KEYS = {f["key"]: f"FAKE-{f['key']}-0123456789" for f in BR.ALL["zerodha"].fields}


class Keys(Case):
    def setUp(self):
        super().setUp()
        self.ring = Fake()
        self.patch(K, "_ring", lambda: self.ring)
        self.patch(K, "_MEM", {"loaded": False, "data": {}, "parts": 0, "error": None})
        self.patch(P, "SETTINGS", self.d / "settings.json")
        self.patch(P, "OLD_SECRETS", self.d / "secrets.json")
        self.patch(P, "_SESSION", {})
        self.patch(P, "_PENDING", {})
        self.patch(P, "STATUS", dict(P.STATUS))

    def disk(self):
        return "".join(p.read_text() for p in self.d.iterdir())

    def restart(self):
        K._MEM.update(loaded=False, data={}, parts=0, error=None)

    def test_keys_are_not_written_to_a_file(self):
        P.save_keys({"broker": "zerodha", **KEYS})
        P._keep("zerodha", {"token": "FAKE-token-" + "x" * 6000})      # some brokers' logins are very long
        self.assertNotIn("FAKE", self.disk())
        self.restart()
        self.assertEqual(P._keys("zerodha"), KEYS)
        self.assertEqual(P._read()["sessions"]["zerodha"]["s"]["token"], "FAKE-token-" + "x" * 6000)
        self.assertNotIn("FAKE", json.dumps(P.public_status()))
        P.forget_keys("zerodha")
        self.restart()
        self.assertFalse(P.saved("zerodha"))
        self.assertNotIn("FAKE", str(self.ring.d))

    def test_old_plain_text_keys_are_moved(self):
        P.SETTINGS.write_text(json.dumps({"mode": "zerodha", "zerodha": KEYS}))
        P.OLD_SECRETS.write_text(json.dumps({"angel": {"api_key": "FAKE-old"}}))
        P.move_old_keys(lambda m: None)
        self.assertNotIn("FAKE", self.disk())
        self.restart()
        self.assertEqual((P.mode(), P._keys("zerodha")), ("zerodha", KEYS))

    def test_nothing_is_lost_when_the_store_says_no(self):
        P.SETTINGS.write_text(json.dumps({"mode": "zerodha", "zerodha": KEYS}))
        self.ring.broken = True
        P.move_old_keys(lambda m: None)
        self.assertIn("FAKE", self.disk())                      # still there, still usable
        self.assertEqual(P._keys("zerodha"), KEYS)
        P.set_mode("free")                                      # and switching off always works
        self.assertEqual(P.mode(), "free")

    def test_new_keys_are_refused_rather_than_put_in_a_file(self):
        self.ring.broken = True
        with self.assertRaises(ValueError):
            P.save_keys({"broker": "zerodha", **KEYS})
        self.assertNotIn("FAKE", self.disk())

    def test_a_login_must_be_the_one_that_was_started(self):
        for bid in ("zerodha", "fyers"):
            keys = {f["key"]: "FAKE-1234" for f in BR.ALL[bid].fields}
            P.save_keys({"broker": bid, **keys})
            url = P.login_url(bid)
            state = P._PENDING[bid][0]
            self.assertIn(state, url)
            with mock.patch.object(type(BR.ALL[bid]), "exchange", lambda *a: {"token": "FAKE"}):
                for q in ({"request_token": "x", "code": "x"}, {"request_token": "x", "code": "x", "state": "other"}, {"code": "x", "state": "é"}):
                    with self.assertRaises(ValueError):
                        P.finish_login(bid, q)
                self.assertEqual(P.finish_login(bid, {"request_token": "x", "code": "x", "state": state}), BR.ALL[bid].name)


if __name__ == "__main__":
    unittest.main()
