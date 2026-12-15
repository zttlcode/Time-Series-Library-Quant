"""由 RobotMeQ 的收盘任务在 TSLQuant39 环境中调用。"""
import argparse
import csv
import json
from datetime import date
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SQTool import Tools
from SQTool import Message
from SQRuns.risk_mail import PROFIT, queue_risk

STRATEGIES = ("fuzzy_ma", "tea_radical_nature")


def run_batch(batch, day):
    root = batch / "data"
    Tools.set_daily_paths(root)
    from SQRuns import run_live, run_quant
    from SQTool.log_utils import get_logger
    import numpy as np
    import pandas as pd
    import torch
    log = get_logger("TSLQ.Run_prd_linux")
    log.info("推理设备 %s", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    signals = root / "live_to_ts"
    results = root / "inference_live"
    outbox = batch / "outbox"
    outbox.mkdir(exist_ok=True)
    selected = {}
    for strategy in STRATEGIES:
        Tools.set_daily_paths(root, strategy)
        classes = 4 if strategy == "fuzzy_ma" else 2
        pending = list(signals.glob(strategy + "_*.csv"))
        log.info("%s 待处理 %d 条", strategy, len(pending))
        if not pending:
            continue
        symbols = set()
        if any(results.glob("*_prd_*.csv")):
            raise RuntimeError("推理结果目录仍有上一批次的文件")
        for path in pending:
            with path.open(encoding="utf-8-sig", newline="") as f:
                row, = list(csv.reader(f))
            if (len(row) != 9 or row[0][:10] != day.isoformat()
                    or row[8] != "A" or row[5] != "d"
                    or not row[3].isdigit() or len(row[3]) != 6
                    or row[2] not in (("buy", "sell") if classes == 4 else ("buy",))
                    or row[3] in symbols):
                raise ValueError(f"信号日期、市场、类型或代码异常 {path.name}")
            symbols.add(row[3])
        run_live.run_nature_prepare_dataset(strategy)
        run_quant.inference_live("A_d", "160", strategy, "feature_" + strategy,
                                 "A_d_TimesNet_" + strategy, "TimesNet", classes, "buy")
        for code in symbols:
            probs = pd.read_csv(results / f"{code}_prd_prob.csv").to_numpy()
            if (probs.shape != (1, classes) or not np.isfinite(probs).all()
                    or not np.isclose(probs.sum(), 1.0)):
                raise ValueError(f"概率异常 {code}")
            if not (results / f"{code}_prd_result.csv").is_file():
                raise ValueError(f"推理结果缺失 {code}")

        def queue(title, by_code):
            if title != strategy or not set(by_code).issubset(symbols):
                raise ValueError("提醒来源与本次推理不符")
            if by_code:
                selected[title] = by_code

        run_live.run_live_get_pred(strategy, queue=queue, by_symbol=True)
        if any(path.exists() for path in pending):
            raise RuntimeError(f"{strategy} 信号未全部处理")
        log.info("%s 已完成，提醒内容已暂存", strategy)
    if selected:
        (batch / "signal_mail.json").write_text(
            json.dumps(selected, ensure_ascii=False), encoding="utf-8")
    if any(signals.glob("*.csv")):
        raise RuntimeError("本次生成了未能识别的信号")


def deliver(batch):
    """仅处理已落盘批次的提醒。投递状态不明确时不自动重发。"""
    if not (batch / "published").is_file() or batch.name != date.today().isoformat():
        raise ValueError("拒绝投递未完成或跨日的批次")
    outbox = batch / "outbox"
    if os.environ.get("QUANT_REPLAY"):
        raise ValueError("回放不允许投递")
    # Read server switches after publishing, including retries after interruption.
    queue_risk(batch, date.fromisoformat(batch.name))
    errors = []
    for strategy in (PROFIT,) + STRATEGIES:
        ready = outbox / (strategy + ".ready")
        sending = ready.with_suffix(".sending")
        if sending.exists():
            errors.append(f"{strategy} 上一次投递结果未知，请先核对收件箱")
            continue
        if not ready.exists():
            continue
        if ready.with_suffix(".sent").exists():
            raise RuntimeError(f"{strategy} 已投递，不重复发送")
        title = f"Tea 策略止盈 | {batch.name}" if strategy == PROFIT else strategy
        msg = Message.build_msg_text_no_entity(title, ready.read_text(encoding="utf-8"))
        ready.rename(sending)
        if not Message.QQmail(msg, "mail_list_qq_d"):
            errors.append(f"{strategy} 投递未确认，保留 .sending 供核查")
            continue
        sending.rename(ready.with_suffix(".sent"))
        print(strategy, "消息发送成功", flush=True)
    if errors:
        raise RuntimeError(" / ".join(errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inference", "risk", "deliver"])
    p.add_argument("batch", type=Path)
    p.add_argument("day", type=date.fromisoformat)
    args = p.parse_args()
    # run_predict 内部另有一个解析模型参数的 ArgumentParser。
    del sys.argv[1:]
    batch = args.batch.resolve()
    if args.mode == "deliver":
        if batch != Path.home() / ".local/state/quant-daily" / date.today().isoformat():
            p.error("只能投递正式批次")
        deliver(batch)
    elif args.mode == "risk":
        queue_risk(batch, args.day)
    else:
        if os.environ.get("QUANT_REPLAY"):
            logging.getLogger().addHandler(logging.FileHandler(os.devnull))
        run_batch(batch, args.day)
