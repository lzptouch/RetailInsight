"""挽留名单产物（对齐计划 P1-3）：把「高危挽留」从报告文字落成可对接的结构化名单。

**名单口径**：触达名单 = ``churn_prob >= metrics_churn.json 的 action 阈值``
（验证集成本最优、8:1 成本比求得的最激进切点，见 `models/churn.py: tune_thresholds`）。
高危会员（risk_level = 高）是它的子集 —— S1 的「分层触达」据此落地：
概率决定**是否触达**，价值决定**花多少钱挽留**。

**券面额规则表**（`COUPON_RULES`，2 维：风险层 × CLV 档）：
面额跟随「挽回后剩余价值」——CLV 越高券越贵（挽回值得的投入上限越高）。
规则表里的数字是**假设值**（与决策报告 S1 的触达率/挽回率同性质，
上线前须 A/B 验证），改口径只改这张表。

输出：``reports/挽留名单_<数据截止日>.csv``（用数据快照日而非运行日命名 ——
同一份数据反复跑出同一份名单，符合仓库「产物由输入决定」的可复现文化）。
"""
import csv
import json
import logging

import pandas as pd

from retailinsight.io.loader import read_parquet
from retailinsight.settings import (
    DATA_END,
    MART_CHURN,
    MART_PROFILE,
    METRICS_CHURN_JSON,
    REPORTS_DIR,
)

log = logging.getLogger(__name__)

OUTPUT_PATH = REPORTS_DIR / f"挽留名单_{DATA_END}.csv"

#: 建议券面额规则表（元）：行 = 风险层，列 = CLV 档（mart_member_profile.clv_tier）。
#: **假设值** —— 与决策报告 S1 的触达率/挽回率同口径，上线前须 A/B 验证。
#: 注意 action 阈值（0.28）低于 mid 切点（0.47）：触达名单里存在「低风险段」会员
#: （prob ∈ [action, mid]），因此规则表必须覆盖 低 这一行，缺组合会在构造时
#: 以 KeyError 显式失败（ fail-fast，不允许静默漏发券）。
COUPON_RULES = {
    ("高", "高CLV"): 50, ("高", "中高CLV"): 30, ("高", "中低CLV"): 20, ("高", "低CLV"): 10,
    ("中", "高CLV"): 30, ("中", "中高CLV"): 20, ("中", "中低CLV"): 10, ("中", "低CLV"): 5,
    ("低", "高CLV"): 20, ("低", "中高CLV"): 10, ("低", "中低CLV"): 5, ("低", "低CLV"): 3,
}


def build_retention_list(churn: pd.DataFrame, profile: pd.DataFrame,
                         action_threshold: float) -> pd.DataFrame:
    """构造挽留名单（纯函数，可单测）。返回按 churn_prob 降序的名单表。"""
    target = churn[churn["churn_prob"] >= action_threshold][
        ["member_id", "churn_prob", "risk_level"]].copy()
    prof = profile[["member_id", "clv", "clv_tier"]]
    out = target.merge(prof, on="member_id", how="left")
    out["建议券面额_元"] = [
        COUPON_RULES[(r, t)]
        for r, t in zip(out["risk_level"], out["clv_tier"], strict=True)]
    return out.sort_values("churn_prob", ascending=False).reset_index(drop=True)


def run_retention() -> pd.DataFrame:
    """读 marts + metrics 阈值，产出 ``reports/挽留名单_<数据截止日>.csv``。"""
    metrics = json.loads(METRICS_CHURN_JSON.read_text(encoding="utf-8"))
    action = float(metrics["thresholds"]["action"])
    out = build_retention_list(read_parquet(MART_CHURN), read_parquet(MART_PROFILE), action)
    out.to_csv(OUTPUT_PATH, index=False, quoting=csv.QUOTE_MINIMAL)
    n_high = int((out["risk_level"] == "高").sum())
    log.info("[retention] 挽留名单 -> %s（触达 %d 人，其中高危 %d 人，阈值 action=%.2f）",
             OUTPUT_PATH, len(out), n_high, action)
    return out
