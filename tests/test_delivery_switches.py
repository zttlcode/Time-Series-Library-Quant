"""Exercise the real delivery entry point with both SMTP functions mocked."""
import itertools
import json
import tempfile
from datetime import date
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from SQRuns import Run_prd_linux as daily
from SQRuns.risk_mail import FUZZY, TEA, PROFIT, queue_risk


class Switches(TestCase):
    def test_all_combinations(self):
        for flags in itertools.product((False, True), repeat=4):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                day = date.today()
                batch = root / day.isoformat()
                assets = batch / "data/asset_code"
                assets.mkdir(parents=True)
                (assets / "quant_etf.json").write_text('{"510300":"Index","159915":"GEM","512880":"Securities"}')
                (assets / "a800_stocks.csv").write_text('code,code_name\nsz.000001,A\n')
                pref = {TEA:dict(etf=flags[0],stock=flags[1]), FUZZY:dict(etf=flags[2],stock=flags[3])}
                settings = root / ".local/state/quant-daily/notifications.json"
                settings.parent.mkdir(parents=True)
                settings.write_text(json.dumps(pref))
                (batch / "published").touch()
                signals = {s:{"510300":["etf-buy"], "000001":["stock-sell"],"159915":["duplicate"]} for s in pref}
                (batch / "signal_mail.json").write_text(json.dumps(signals))
                items = []
                for s in pref:
                    for c in ("159915","000002","512880","000003"):
                        if s==FUZZY and c in ("512880","000003"):
                            continue
                        items.append(dict(strategy=s,code=c,entryDate="2026-01-05",entryPrice=10,stop=9.5,
                            reason="tea_profit" if c in ("512880","000003") else "atr",
                            trigger=11.4,triggerDate=day.isoformat(),exitDate=day.isoformat(),
                            exitPrice=11.4,peak=12,lastClose=11.3))
                payload=json.dumps(dict(day=day.isoformat(),alerts=items,simulated=items))
                (batch/"exits.json").write_text(payload)
                # Exercise stale outbox entries and idempotency.
                queue_risk(batch,day,prefs={s:dict(stock=True,etf=True) for s in pref})
                with patch.object(Path,"home",return_value=root), patch.object(
                        daily.Message,"build_msg_text_no_entity",side_effect=lambda title,body:body), patch.object(
                        daily.Message,"QQmail",return_value=True) as sender:
                    daily.deliver(batch)
                    daily.deliver(batch)
                    self.assertEqual(sender.call_count,2*int(any(flags[:2]))+int(any(flags[2:])))
                def body(name):
                    f=batch/"outbox"/(name+".sent")
                    return f.read_text(encoding="utf-8") if f.exists() else ""
                for s in pref:
                    self.assertNotIn("duplicate",body(s))
                    self.assertEqual("etf-buy" in body(s),pref[s]["etf"])
                    self.assertEqual("stock-sell" in body(s),pref[s]["stock"])
                    self.assertEqual("159915" in body(s),pref[s]["etf"])
                    self.assertEqual("000002" in body(s),pref[s]["stock"])
                self.assertEqual("512880" in body(PROFIT),flags[0])
                self.assertEqual("000003" in body(PROFIT),flags[1])
                self.assertEqual((batch/"exits.json").read_text(),payload)
                self.assertFalse(list((batch/"outbox").glob("*.ready")))
