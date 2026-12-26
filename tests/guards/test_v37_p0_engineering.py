"""v3.7 P0 工程基线批次的守卫测试（对齐计划 P0-1 ~ P0-4）。

对应 `docs/analysis/14-功能差距分析与对齐计划.md` §五 P0 表的四项：

1. **P0-1 日志**：cli.py 已接 ``setup_logging``，stage 边界有 INFO 打点；
   降级路径（shap 缺失 / CLV 简化法）走 ``logger.warning`` 而非 print。
2. **P0-2 配置覆盖**：settings 关键常量支持 ``RETAILINSIGHT_*`` env 覆盖，
   且**默认值不变**（reload 后恢复 —— 现有 200 用例就是对「默认行为字节级不变」
   的天然验证）。
3. **P0-3 模型工件**：metrics json 含 ``model_artifact``（file + sha256 +
   train_window 三要素），churn 含 ``train_window`` / ``model_reused``。
4. **P0-4 实验留痕**：三份 metrics json 都含 ``params`` 块（种子、特征、
   成本系数、切分日期）——决策报告引用的每个数字都能回答「什么参数算出来的」。

守卫思路与 v3.6 同族：metrics json 是**入库的交付证据**，结构被改没
（比如重训后忘了写 params）会在 CI 直接红，而不是靠人眼对账。
"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "reports" / "metrics"


@pytest.mark.skipif(not (METRICS / "metrics_churn.json").exists(),
                    reason="metrics 未生成：先跑 churn stage")
def test_churn_metrics_have_artifact_trail():
    m = json.loads((METRICS / "metrics_churn.json").read_text(encoding="utf-8"))
    art = m.get("model_artifact") or {}
    # 三要素缺一不可：文件名（版本）、sha256（内容指纹）、训练窗口（适用范围）
    assert art.get("file", "").startswith("churn_gbdt_")
    assert art.get("file", "").endswith(".pkl")
    assert len(art.get("sha256", "")) == 64
    assert art.get("train_window") == m.get("split", {}).get("train")
    assert "model_reused" in m
    assert "train_window" in m


@pytest.mark.skipif(not (METRICS / "metrics_cluster.json").exists(),
                    reason="metrics 未生成：先跑 cluster stage")
def test_cluster_metrics_have_artifact_trail():
    m = json.loads((METRICS / "metrics_cluster.json").read_text(encoding="utf-8"))
    art = m.get("model_artifact") or {}
    assert art.get("file", "").startswith("cluster_kmeans_")
    assert art.get("file", "").endswith(".pkl")
    assert len(art.get("sha256", "")) == 64
    assert art.get("train_window")


@pytest.mark.parametrize("name,expected_keys", [
    ("metrics_churn.json", {"seed", "features", "obs_window_days", "label_window_days",
                            "train_cohorts", "cost_false_negative", "cost_false_positive",
                            "gbdt_params"}),
    ("metrics_cluster.json", {"seed", "feature_spaces", "selected_features",
                              "silhouette_target", "min_cluster_share"}),
    ("metrics_clv.json", {"backend", "cutoff", "horizon_months", "gross_margin",
                          "backtest_obs_end", "backtest_hold_end"}),
])
def test_metrics_have_params_block(name: str, expected_keys: set[str]):
    path = METRICS / name
    if not path.exists():
        pytest.skip(f"{name} 未生成：先跑对应 stage")
    params = json.loads(path.read_text(encoding="utf-8")).get("params") or {}
    missing = expected_keys - set(params)
    assert not missing, f"{name} 的 params 缺键: {missing}"


def test_cli_wires_logging():
    """AST 级守卫：cli.py 必须初始化 logging 且在 stage 边界打点
    （防止后续重构把 setup_logging 调用删掉后无人发现）。"""
    tree = ast.parse((ROOT / "retailinsight" / "cli.py").read_text(encoding="utf-8"))
    src = ast.unparse(tree)
    assert "setup_logging()" in src
    # 引号风格不做断言（ast.unparse 会归一化引号），只守「打点存在」这一事实
    assert "stage=%s start" in src
    assert "stage=%s done elapsed=" in src


def test_degradation_paths_use_warning_level():
    """降级留痕是计划硬性要求（§四 M1「降级路径 WARNING」）：
    未来有人把 log.warning 改回 print，这里直接红。"""
    for rel, needle in [
        ("retailinsight/models/churn.py", "log.warning(\"[churn] 未安装 shap"),
        ("retailinsight/cli.py", "log.warning(\"[profile] 未安装 lifetimes"),
    ]:
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert needle in src, f"{rel} 的降级告警必须走 logger.warning"


def test_env_override_settings():
    """P0-2：env 覆盖生效，且撤销后默认值逐字节恢复。"""
    import retailinsight.settings as s

    defaults = (s.SEED, s.OBS_WINDOW_DAYS, s.LABEL_WINDOW_DAYS,
                s.TRAIN_COHORTS, s.COST_FALSE_NEGATIVE, s.COST_FALSE_POSITIVE)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RETAILINSIGHT_OBS_WINDOW_DAYS", "180")
        mp.setenv("RETAILINSIGHT_LABEL_WINDOW_DAYS", "60")
        mp.setenv("RETAILINSIGHT_COST_FALSE_NEGATIVE", "5.5")
        importlib.reload(s)
        assert s.OBS_WINDOW_DAYS == 180
        assert s.LABEL_WINDOW_DAYS == 60
        assert s.COST_FALSE_NEGATIVE == 5.5
        # 未覆盖的常量保持默认
        assert defaults[0] == s.SEED
        assert defaults[3] == s.TRAIN_COHORTS
    importlib.reload(s)   # env 撤销后恢复默认，避免污染同进程后续测试
    assert defaults == (s.SEED, s.OBS_WINDOW_DAYS, s.LABEL_WINDOW_DAYS,
            s.TRAIN_COHORTS, s.COST_FALSE_NEGATIVE, s.COST_FALSE_POSITIVE)


def test_joblib_declared_as_direct_dependency():
    """artifacts.py 直接 import joblib → 按 v3.4 纪律必须显式声明（防不可复现）。"""
    import tomllib
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = {d.split(">=")[0].lower() for d in cfg["project"]["dependencies"]}
    assert "joblib" in deps
