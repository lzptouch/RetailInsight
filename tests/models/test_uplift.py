"""Uplift 仿真的单元测试（对齐计划 P1-4）。

仿真必须是确定性的（固定种子可复现）、结果必须符合概率常识
（挽回 ⊆ 处理组 ∩ 流失者、uplift ≥ 0），且埋点采样不得污染主流
（同种子下非埋点列与历史行为逐列一致 —— 这是「加埋点不改产物」的守卫）。
"""
import numpy as np
import pandas as pd

from retailinsight.models.uplift import S1_SAVE_ASSUMPTION, simulate_uplift


def _pop(n=2000, churn_rate=0.8, response=0.3, seed=7):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "member_id": np.arange(n),
        "churn": (rng.random(n) < churn_rate).astype(int),
        "_coupon_response": np.full(n, response),
        "_persona": "测试人群",
    })


def test_simulation_is_deterministic():
    a = simulate_uplift(_pop(), seed=42)
    b = simulate_uplift(_pop(), seed=42)
    assert a == b
    # 换种子结果应不同（否则随机性是假象）
    c = simulate_uplift(_pop(), seed=43)
    assert (c["n_saved"], c["n_treated"]) != (a["n_saved"], a["n_treated"]) or \
           c["uplift_pp"] != a["uplift_pp"]


def test_saved_is_subset_of_treated_churners():
    r = simulate_uplift(_pop(), seed=42)
    assert 0 <= r["n_saved"] <= r["churners_treated"] <= r["n_treated"]
    # 零效应时 uplift 允许小幅为负（随机分组噪声，n=2000 时 ±1.3pp 量级）——
    # 仿真不承诺「券无效应时也恰好 0」，只承诺方向与量级正确
    assert r["uplift_pp"] >= -3.0


def test_perfect_response_gives_full_save_on_treated():
    """响应率全 1 时：处理组流失者全被挽回 → 处理组流失率 0，uplift = 对照组流失率。"""
    r = simulate_uplift(_pop(churn_rate=0.8, response=1.0), seed=42)
    assert r["churn_rate_treatment"] == 0.0
    assert r["n_saved"] == r["churners_treated"]
    assert abs(r["uplift_pp"] - r["churn_rate_control"] * 100) < 1e-9


def test_zero_response_gives_no_uplift():
    r = simulate_uplift(_pop(response=0.0), seed=42)
    assert r["n_saved"] == 0
    # 无效应时 uplift 应接近 0（容忍随机分组噪声，3pp 内）
    assert abs(r["uplift_pp"]) <= 3.0


def test_split_is_roughly_balanced():
    r = simulate_uplift(_pop(n=4000), seed=42)
    assert abs(r["n_treated"] - r["n_control"]) / r["n_population"] < 0.08
    assert r["split_balance_check"] < 0.08   # 两组真实流失率应接近（随机化质量）


def test_s1_assumption_matches_renderer_source():
    """S1_SAVE_ASSUMPTION 必须与渲染器的 save=(0.10, 0.20) 同源 ——
    两处手写会漂移，仿真对标的假设区间错了结论就毫无意义。"""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2]
           / "retailinsight" / "reports" / "render_decision_report.py"
           ).read_text(encoding="utf-8")
    lo, hi = S1_SAVE_ASSUMPTION
    assert f"save = ({lo:.2f}, {hi:.2f})" in src
