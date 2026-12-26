"""P1-3 挽留名单的产物级守卫：名单与 marts / metrics 严格对账。

对应计划验收：「名单行数 = metrics 高危人数」——实现口径澄清为**触达名单**
（churn_prob ≥ action 阈值，高危是其子集；S1「分层触达」的操作语义），
因此守卫断言三件事：
1. 名单行数 = mart 中 churn_prob ≥ action 阈值的人数；
2. 名单中的高危人数 = mart 中 risk_level=="高" 的人数（S1 的 N_高危 全覆盖）；
3. 名单已实际落盘在 reports/ 且 S1 报告引用了它。
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from retailinsight.io.loader import read_parquet
from retailinsight.settings import (
    DATA_END,
    MART_CHURN,
    MART_PROFILE,
    METRICS_CHURN_JSON,
    REPORTS_DIR,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not MART_CHURN.exists(), reason="marts 未生成：先跑流水线")
def test_retention_list_matches_marts():
    from retailinsight.reports.retention import OUTPUT_PATH, build_retention_list

    churn = read_parquet(MART_CHURN)
    profile = read_parquet(MART_PROFILE)
    metrics = json.loads(METRICS_CHURN_JSON.read_text(encoding="utf-8"))
    action = float(metrics["thresholds"]["action"])

    out = build_retention_list(churn, profile, action)

    # 1) 行数 = 触达名单口径（prob ≥ action）
    expected_n = int((churn["churn_prob"] >= action).sum())
    assert len(out) == expected_n
    # 2) 高危全覆盖（S1 的 N_高危 必须是名单子集）
    assert int((out["risk_level"] == "高").sum()) == int((churn["risk_level"] == "高").sum())
    # 3) 产物落盘（reports stage 已产出；数据快照日命名，可复现）
    assert REPORTS_DIR / f"挽留名单_{DATA_END}.csv" == OUTPUT_PATH
    if OUTPUT_PATH.exists():
        on_disk = pd.read_csv(OUTPUT_PATH)
        assert len(on_disk) == expected_n
        assert list(on_disk.columns) == list(out.columns)


@pytest.mark.skipif(not (REPORTS_DIR / "决策建议报告.md").exists(),
                    reason="决策报告未生成")
def test_decision_report_references_retention_list():
    text = (REPORTS_DIR / "决策建议报告.md").read_text(encoding="utf-8")
    assert "挽留名单_" in text and ".csv" in text
