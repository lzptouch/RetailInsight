"""挽留名单的单元测试（对齐计划 P1-3）。

名单口径：触达名单 = churn_prob >= action 阈值（metrics_churn.json），
高危会员（risk_level=高）是其子集 —— S1「分层触达」的结构化落地：
概率决定是否触达，CLV 档决定券面额（COUPON_RULES 规则表驱动）。
"""
import pandas as pd
import pytest

from retailinsight.reports.retention import COUPON_RULES, build_retention_list

ACTION = 0.28


@pytest.fixture()
def churn():
    # 覆盖三种风险层与概率边界（0.28 恰在 action 阈值上，必须入选；
    # 0.30 是「低风险段」——prob ∈ [action, mid)，真实触达名单里存在这类会员）
    return pd.DataFrame({
        "member_id": [1, 2, 3, 4, 5, 6],
        "churn_prob": [0.90, 0.60, 0.28, 0.10, 0.47, 0.30],
        "risk_level": ["高", "高", "中", "低", "中", "低"],
    })


@pytest.fixture()
def profile():
    return pd.DataFrame({
        "member_id": [1, 2, 3, 4, 5, 6],
        "clv": [900.0, 400.0, 100.0, 50.0, 200.0, 80.0],
        "clv_tier": ["高CLV", "中高CLV", "低CLV", "低CLV", "中低CLV", "低CLV"],
    })


def test_list_covers_action_threshold(churn, profile):
    out = build_retention_list(churn, profile, ACTION)
    # 0.10 落选，其余（含恰在阈值上的 0.28、低风险段的 0.30）入选，按概率降序
    assert out["member_id"].tolist() == [1, 2, 5, 6, 3]
    # 降序排列
    assert list(out["churn_prob"]) == sorted(out["churn_prob"], reverse=True)
    # 高危子集完整保留（S1 的 N_高危 必须全在名单里）
    assert set(out.loc[out["risk_level"] == "高", "member_id"]) == {1, 2}


def test_coupon_follows_rule_table(churn, profile):
    out = build_retention_list(churn, profile, ACTION)
    for _, r in out.iterrows():
        assert r["建议券面额_元"] == COUPON_RULES[(r["risk_level"], r["clv_tier"])]
    # 规则表驱动：CLV 越高券越大（同风险层内单调）
    high = out[out["risk_level"] == "高"].sort_values("clv")
    assert list(high["建议券面额_元"]) == sorted(high["建议券面额_元"])
    # 列齐全：member_id / churn_prob / 风险层 / CLV 档 / 面额
    assert {"member_id", "churn_prob", "risk_level", "clv", "clv_tier",
            "建议券面额_元"} <= set(out.columns)
