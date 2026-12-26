"""Uplift 仿真（对齐计划 P1-4）：回答「挽留增益是测算还是实证」。

背景：决策报告 S1 的挽回 GMV 区间用的是**假设**挽回率（10%~20%，
需 A/B 验证）。本模块在合成数据上做**仿真实证**：生成器已埋
「券响应率」先验（`_coupon_response`，人群级分布 + 个体差异，
独立 RNG 流不影响历史产物），仿真按先验随机出结果，再与 S1 假设区间对比。

仿真设计（与真实 A/B 同构，可解释、可复现）：
1. **目标人群**：高危会员（``risk_level == "高"``，与 S1 的 N_高危 同口径）；
2. **随机半群分组**：固定种子 50/50 分处理/对照（只分高危人群，
   低中风险不进实验——仿真回答的是「对高危发券值不值」）；
3. **结果生成**：对照组流失者自然流失；处理组流失者以各自埋点响应率
   被挽回（响应率是先验，不是调出来的——这就是实证与测算的区别）；
4. **uplift**：对照流失率 − 处理流失率（百分点）与相对降幅；
5. **对标 S1**：仿真挽回率（挽回人数/触达流失者）与假设区间 10%~20% 对比，
   落在区间内 → S1 测算口径被仿真支持；偏离 → 如实报告偏差方向。

诚实声明：这是**合成数据上的仿真实证**，验证的是「S1 测算公式的参数
合理性」，不能替代真实 A/B（真实世界有疲惫效应、券面额敏感度异质性等
合成数据没有的干扰）。
"""
import json
import logging

import numpy as np
import pandas as pd

from retailinsight.io.loader import read_parquet
from retailinsight.settings import (
    INTERIM_DIR,
    MART_CHURN,
    METRICS_UPLIFT_JSON,
    SEED,
)

log = logging.getLogger(__name__)

#: 仿真参数（确定性可复现；改动即新口径，会全部留痕 metrics 的 params 块）
SPLIT_RATIO = 0.5          # 处理:对照 = 50:50（随机半群发券）
POPULATION = "高"          # 目标人群 = risk_level 高（与 S1 N_高危 同口径）
#: S1 假设挽回率区间（render_decision_report.py 的 save=(0.10, 0.20)），
#: 仿真结果与它对比 —— 两处都写会漂移，这里引用并断言一致性（守卫测试）。
S1_SAVE_ASSUMPTION = (0.10, 0.20)


def simulate_uplift(pop: pd.DataFrame, seed: int = SEED,
                    split_ratio: float = SPLIT_RATIO) -> dict:
    """半群发券仿真（纯函数，可单测）。

    参数
    ----
    pop: 目标人群表，须含 ``churn``（真实流失标签）、``_coupon_response``（埋点响应率）。
    返回 uplift 结果 dict（含逐会员的 saved 标记在 ``pop_annotated`` 不可得时仅返回汇总，
    汇总数字全部由此函数的确定性 RNG 流出）。
    """
    rng = np.random.default_rng(seed)
    treated = rng.random(len(pop)) < split_ratio

    churner = pop["churn"].to_numpy() == 1
    response = pop["_coupon_response"].to_numpy()
    # 处理组流失者以埋点响应率被挽回；对照组无人被挽回（自然流失）
    saved = treated & churner & (rng.random(len(pop)) < response)

    n_t, n_c = int(treated.sum()), int((~treated).sum())
    ch_t, ch_c = int((treated & churner).sum()), int((~treated & churner).sum())
    churn_rate_t = float((treated & churner & ~saved).sum() / max(n_t, 1))
    churn_rate_c = float(ch_c / max(n_c, 1))
    n_saved = int(saved.sum())
    save_rate = n_saved / max(ch_t, 1)   # 仿真挽回率 = 挽回 / 处理组中的流失者

    return {
        "n_population": int(len(pop)),
        "n_treated": n_t, "n_control": n_c,
        "churners_treated": ch_t, "churners_control": ch_c,
        "n_saved": n_saved,
        "churn_rate_treatment": round(churn_rate_t, 4),
        "churn_rate_control": round(churn_rate_c, 4),
        "uplift_pp": round((churn_rate_c - churn_rate_t) * 100, 2),
        "uplift_relative": round(
            (churn_rate_c - churn_rate_t) / max(churn_rate_c, 1e-9), 4),
        "simulated_save_rate": round(save_rate, 4),
        "split_balance_check": abs(ch_t / max(n_t, 1) - ch_c / max(n_c, 1)),
    }


def run_uplift() -> dict:
    """读 marts + 埋点，跑仿真，落盘 metrics_uplift.json。"""
    churn = read_parquet(MART_CHURN)
    members = read_parquet(INTERIM_DIR / "members.parquet")
    if "_coupon_response" not in members.columns:
        raise RuntimeError(
            "members 缺 _coupon_response 埋点列：先跑 gen + etl 重新生成数据（P1-4）")

    pop = (churn[churn["risk_level"] == POPULATION]
           .merge(members[["member_id", "_persona", "_coupon_response"]],
                  on="member_id", how="left"))
    result = simulate_uplift(pop)

    # 人群级明细（可审计：响应率先验是否按人群生效）
    by_persona = (pop.groupby("_persona")
                  .agg(n=("member_id", "count"),
                       response_mean=("_coupon_response", "mean"),
                       churn_rate=("churn", "mean"))
                  .round(4).reset_index().to_dict("records"))

    lo, hi = S1_SAVE_ASSUMPTION
    sr = result["simulated_save_rate"]
    in_range = lo <= sr <= hi
    conclusion = (
        f"仿真挽回率 {sr:.1%} "
        + (f"落在 S1 假设区间 {lo:.0%}~{hi:.0%} 内" if in_range else
           f"{'高于' if sr > hi else '低于'} S1 假设区间 {lo:.0%}~{hi:.0%}")
        + f"；uplift = {result['uplift_pp']:.1f}pp（相对 {result['uplift_relative']:.1%}）"
    )
    out = {
        "params": {
            "seed": SEED,
            "population": f"risk_level == {POPULATION!r}",
            "split_ratio": SPLIT_RATIO,
            "response_prior_source": "members._coupon_response（生成器埋点，独立 RNG 流）",
            "s1_save_assumption": list(S1_SAVE_ASSUMPTION),
            "simulation": "半群发券：处理组流失者按埋点响应率被挽回，对照组自然流失",
        },
        "result": result,
        "by_persona": by_persona,
        "conclusion": conclusion,
        "honest_limit": ("合成数据仿真实证：验证 S1 测算参数合理性，"
                         "不能替代真实 A/B（无疲惫效应/券敏感度异质性等真实干扰）"),
    }
    METRICS_UPLIFT_JSON.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("[uplift] %s（%d 人实验，挽回 %d 人）", conclusion,
             result["n_population"], result["n_saved"])
    return out
