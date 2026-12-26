"""P1-4 uplift 仿真的守卫测试：产物结构与真实 marts 严格对账。

验收（对齐计划 P1-4）：产出 metrics_uplift.json，回答「挽留增益是测算还是实证」。
守卫点：实验人群 == S1 N_高危 口径、随机分组质量、结论包含 S1 假设区间对标、
埋点隔离（加埋点列不改历史产物）。
"""
import json
import sys
from pathlib import Path

import pytest

from retailinsight.io.loader import read_parquet
from retailinsight.settings import MART_CHURN, METRICS_UPLIFT_JSON

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not METRICS_UPLIFT_JSON.exists(),
                    reason="metrics_uplift.json 未生成：先跑 uplift stage")
def test_uplift_metrics_consistent_with_marts():
    d = json.loads(METRICS_UPLIFT_JSON.read_text(encoding="utf-8"))
    churn = read_parquet(MART_CHURN)

    # 实验人群 = risk_level 高（与 S1 的 N_高危 同口径）
    n_high = int((churn["risk_level"] == "高").sum())
    assert d["result"]["n_population"] == n_high
    # 随机分组质量：两组真实流失率接近（差异悬殊说明种子/分组有 bug）
    assert d["result"]["split_balance_check"] < 0.05
    # 概率常识
    assert 0 <= d["result"]["simulated_save_rate"] <= 1
    assert d["result"]["n_saved"] <= d["result"]["churners_treated"]
    # 结论必须包含与 S1 假设区间的对标（这是本仿真的存在意义）
    lo, hi = d["params"]["s1_save_assumption"]
    assert f"{lo:.0%}~{hi:.0%}" in d["conclusion"]
    # 参数留痕齐全（P0-4 实验留痕文化的延伸）
    for key in ("seed", "population", "split_ratio", "response_prior_source"):
        assert key in d["params"], f"params 缺 {key}"
    # 诚实声明：合成数据仿真不能替代真实 A/B
    assert "不能替代真实 A/B" in d["honest_limit"]


def test_coupon_prior_does_not_touch_main_rng_stream():
    """埋点隔离守卫：加 _coupon_response 采样后，同种子下其余列与
    不加埋点时逐列一致 —— 这是「P1-4 不级联重生成」承诺的根基。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import numpy as np
    from generate_synthetic import generate_members

    plain = generate_members(4000, np.random.default_rng(42))
    buried = generate_members(4000, np.random.default_rng(42),
                              np.random.default_rng(42 + 7919))
    for col in plain.columns:                       # 历史列一个不许变
        assert plain[col].equals(buried[col]), f"埋点污染了主流：{col}"
    assert "_coupon_response" not in plain.columns    # 不传 rng_resp 不出埋点列（向后兼容）
    resp = buried["_coupon_response"]
    assert resp.between(0.02, 0.90).all()
    # 人群级先验生效（促销敏感均值应显著高于沉默流失）
    by_persona = buried.groupby("_persona")["_coupon_response"].mean()
    assert (by_persona["促销敏感"] > by_persona["沉默流失"] > 0).all()


def test_uplift_stage_registered():
    from retailinsight.cli import ALL_STAGES, INTERACTIVE_STAGES, STAGES
    assert "uplift" in STAGES and "uplift" in ALL_STAGES
    assert "uplift" not in INTERACTIVE_STAGES   # 非交互，进 make all
    # 顺序约束：uplift 依赖 mart_churn_score，必须排在 churn 之后
    assert STAGES.index("uplift") > STAGES.index("churn")
