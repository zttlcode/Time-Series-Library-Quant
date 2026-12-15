"""Stage a single daily Tea take-profit email in the existing durable outbox."""
import csv
from html import escape
import json

TEA = "tea_radical_nature"
FUZZY = "fuzzy_ma"
PROFIT = "tea_take_profit"


def describe(event, names):
    symbol = event["code"]
    if event["reason"] == "skipped":
        return f"{escape(symbol)} · 未新开仓 · {escape(event['note'])}"
    kind = {"atr":"ATR 止损", "tea_profit":"Tea 止盈", "model":"Fuzzy 有效卖点"}[event["reason"]]
    source = "策略模拟 · 本标的全部退出 1,000 股或份"
    pieces = [f"<b>{escape(names.get(symbol,''))} {escape(symbol)} · {kind}</b>",
              f"{source}　入场 {escape(event['entryDate'])}　{event['entryPrice']:.4f} 元",
              f"固定止损 {event['stop']:.4f}　持仓最高 {event['peak']:.4f}"]
    if event["reason"] == "tea_profit":
        pieces.append(f"启动价 {event['entryPrice']*1.10:.4f}　回撤 5% 止盈线 {event['trigger']:.4f}")
    pieces.append(f"触发日 {event['triggerDate']}　收盘 {event['lastClose']:.4f}　"
                  f"模拟退出参考价 {event['exitPrice']:.4f}")
    return "<br>".join(pieces)


def delivery_preferences():
    """One atomic read per batch. Unknown switches never count as consent."""
    from pathlib import Path
    path = Path.home() / ".local/state/quant-daily/notifications.json"
    if not path.exists():
        return {s: {"etf": True, "stock": True} for s in (TEA, FUZZY)}
    obj = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(obj, dict) or set(obj) != {TEA, FUZZY}
            or any(not isinstance(row, dict) or set(row) != {"stock", "etf"}
                   or any(type(value) is not bool for value in row.values())
                   for row in obj.values())):
        raise ValueError("Invalid notification preferences")
    return obj


def queue_risk(batch, day, *, prefs=None):
    """Prepare complete messages after settlement. Never change trades or inference."""
    payload = json.loads((batch / "exits.json").read_text(encoding="utf-8"))
    if payload["day"] != day.isoformat():
        raise ValueError("拒绝跨日的退出记录")
    prefs = delivery_preferences() if prefs is None else prefs
    assets = batch / "data/asset_code"
    funds = json.loads((assets / "quant_etf.json").read_text(encoding="utf-8"))
    if not isinstance(funds, dict) or not funds:
        raise ValueError("缺少 ETF 清单")
    names = dict(funds)
    with (assets / "a800_stocks.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            names[row['code'].split('.')[-1]] = row['code_name']
    signals = batch / "signal_mail.json"
    selected = json.loads(signals.read_text(encoding="utf-8")) if signals.exists() else {}
    outbox = batch / "outbox"
    outbox.mkdir(exist_ok=True)
    groups = {TEA: {}, FUZZY: {}, PROFIT: {}}

    def add(strategy, code, text, profit=False):
        kind = "etf" if code in funds else "stock"
        if prefs[strategy][kind]:
            groups[PROFIT if profit else strategy].setdefault(kind, []).append(text)

    # Suppress a second signal for a symbol closed or skipped during settlement.
    excluded = {(e["strategy"], e["code"]) for e in payload["simulated"]}
    for strategy, items in selected.items():
        for code, lines in sorted(items.items()):
            if (strategy, code) not in excluded:
                for line in lines:
                    add(strategy, code, escape(line))

    seen = set()
    for e in payload["alerts"]:
        key = e["strategy"], e["code"]
        if key in seen or e["exitDate"] != payload["day"]:
            raise ValueError("重复或不同交易日的退出记录")
        seen.add(key)
        add(*key, describe(e, names), profit=key[0] == TEA and e["reason"] == "tea_profit")

    note = "收盘后核对日线，未连接券商，未自动下单。模拟参考价不能代替实际成交价。"
    for name, sections in groups.items():
        target = outbox / (name + ".ready")
        if any((outbox / (name + ext)).exists() for ext in (".sending", ".sent")):
            continue
        if not sections:
            target.unlink(missing_ok=True)
            continue
        title = "Tea 策略止盈" if name == PROFIT else ("Tea" if name == TEA else "Fuzzy") + " 策略提醒"
        body = [f'<h3>{title} · {payload["day"]}</h3>']
        for kind, caption in (("etf", "ETF"), ("stock", "股票")):
            if kind in sections:
                body.append(f"<h4>{caption}</h4>" + "<hr>".join(sections[kind]))
        body.append("<br><br>" + note)
        temp = target.with_suffix(".tmp")
        temp.write_text("".join(body), encoding="utf-8")
        temp.replace(target)
