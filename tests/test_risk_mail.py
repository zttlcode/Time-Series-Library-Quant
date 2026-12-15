import tempfile
from datetime import date
from pathlib import Path
import json
from unittest import TestCase,main
from SQRuns.risk_mail import queue_risk, TEA, PROFIT


class Mail(TestCase):
    def test_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            f=root/"data/asset_code/a800_stocks.csv"
            f.parent.mkdir(parents=True)
            f.write_text("code,code_name\nsz.000001,测试\n",encoding="utf8")
            (f.parent / "quant_etf.json").write_text('{"510300":"ETF"}')
            prefs={s:{"stock":True,"etf":True} for s in [TEA,"fuzzy_ma"]}
            day=date.today()
            event=dict(strategy=TEA,code="000001",entryDate="2026-01-05",entryPrice=10,stop=9.5,
                       reason="tea_profit",trigger=11.4,triggerDate=day.isoformat(),
                       exitDate=day.isoformat(),exitPrice=11.4,peak=12,lastClose=11.3)
            items=[event,dict(event,code="000002")]
            (root/"exits.json").write_text(json.dumps(dict(day=day.isoformat(),alerts=items,simulated=items)))
            queue_risk(root,day,prefs=prefs)
            queue_risk(root,day,prefs=prefs)
            p=root/"outbox"/(PROFIT+".ready")
            self.assertEqual(len(list(p.parent.iterdir())),1)
            body=p.read_text(encoding='utf8')
            self.assertEqual(body.count("000001"),1)
            self.assertIn("000002",body)
            self.assertIn("11.4000",body)
            p.rename(p.with_suffix(".sent"))
            queue_risk(root,day,prefs=prefs)
            self.assertFalse(p.exists())


if __name__=="__main__":
    main()
