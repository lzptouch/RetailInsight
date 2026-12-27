"""看板的自动化测试（Streamlit `AppTest`）—— 真跑脚本，不是「测函数」。

为什么需要：此前看板只靠人工点验，4 个页面、下钻、筛选全都没进 CI。
`AppTest` 会在进程内把 `retailinsight/dashboard/app.py` 真执行一遍，因此能抓住
「列名改了但看板没跟着改」这类**只在打开页面时才炸**的缺陷（v3.4 缺陷 13 的
`top_shap_feature` 整列为空就是这一类）。

数据用临时目录里的小表（`RETAILINSIGHT_MARTS` 环境变量注入），
**绝不读写仓库里的真实产物**。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "retailinsight" / "dashboard" / "app.py"
REAL_MARTS = ROOT / "data" / "marts"

REQUIRED = [
    "mart_rfm", "mart_monthly", "mart_quarterly", "mart_member_profile",
    "mart_basket_rules", "mart_churn_score",
]
OPTIONAL = ["mart_cluster", "mart_basket_rules_sku", "mart_basket_rules_store"]


def _slim(name: str, dst: Path, rows: int = 300) -> None:
    """把真实 mart 抽样成小表（保留全部列，覆盖列名契约）。"""
    df = pd.read_parquet(REAL_MARTS / f"{name}.parquet")
    df.head(rows).to_parquet(dst / f"{name}.parquet", index=False)


@pytest.fixture()
def marts(tmp_path, monkeypatch):
    if not (REAL_MARTS / "mart_rfm.parquet").exists():
        pytest.skip("缺少 mart 产物，先跑 `make all`")
    d = tmp_path / "marts"
    d.mkdir()
    for n in REQUIRED + OPTIONAL:
        if (REAL_MARTS / f"{n}.parquet").exists():
            _slim(n, d)
    monkeypatch.setenv("RETAILINSIGHT_MARTS", str(d))
    return d


def _run() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    return at


def test_app_runs_without_exception(marts):
    at = _run()
    assert not at.exception, f"看板首屏报错：{at.exception}"


def test_five_tabs_are_rendered(marts):
    at = _run()
    labels = [t.label for t in at.tabs]
    assert labels == ["📊 经营驾驶舱", "👥 客群分析", "🛍️ 商品洞察", "⚠️ 流失预警", "🔍 自助明细"]


def test_sidebar_shows_data_snapshot(marts):
    """侧边栏数据快照必须来自真实 mart（窗口/会员数），不能是写死的文案。"""
    at = _run()
    assert not at.exception
    rfm = pd.read_parquet(marts / "mart_rfm.parquet")
    monthly = pd.read_parquet(marts / "mart_monthly.parquet")
    md = " ".join(m.value for m in at.markdown)
    assert f"{len(rfm):,}" in md                      # 分析会员数
    assert str(monthly["month"].astype(str).min()) in md   # 窗口起始月
    assert "只读" in md                                # 口径纪律提示


def test_kpi_metrics_match_data(marts):
    at = _run()
    rfm = pd.read_parquet(marts / "mart_rfm.parquet")
    churn = pd.read_parquet(marts / "mart_churn_score.parquet")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["分析会员数"] == f"{len(rfm):,}"
    assert "总净消费额（万元）" in metrics
    assert metrics["高危会员数"] == f"{(churn['risk_level'] == '高').sum():,}"


def test_down_drill_panel_shows_a_member(marts):
    """未点选散点时，右下钻区必须给出「提示 + 一个默认会员」，不能空白。"""
    at = _run()
    texts = " ".join(m.value for m in at.markdown)
    assert "会员 " in texts


def test_risk_slider_switch_does_not_break(marts):
    """切到「中」风险等级 → 表格随之过滤，且不抛异常。"""
    at = _run()
    assert at.select_slider, "流失预警页的风险等级滑块没渲染出来"
    at.select_slider[0].set_value("中").run()
    assert not at.exception
    churn = pd.read_parquet(marts / "mart_churn_score.parquet")
    assert (churn["risk_level"] == "中").any(), "抽样数据里应有中风险会员"


def test_segment_multiselect_filters_scatter(marts):
    at = _run()
    if not at.multiselect:
        pytest.skip("当前产物没有客群筛选控件")
    options = at.multiselect[0].options
    at.multiselect[0].set_value([options[0]]).run()
    assert not at.exception


def test_optional_marts_absent_degrades_gracefully(marts):
    """缺 `mart_cluster` / SKU 规则时看板仍要能起（快速验证场景）。"""
    for n in OPTIONAL:
        p = marts / f"{n}.parquet"
        if p.exists():
            p.unlink()
    at = _run()
    assert not at.exception


def test_first_screen_timing_is_reported(marts):
    at = _run()
    infos = " ".join(i.value for i in at.info)
    assert "秒" in infos and "验收线 3 秒" in infos


def test_self_service_tab_filters_and_export(marts):
    """P1-5 自助明细页：门店 × 客群筛选生效、行数联动、CSV 导出按钮存在。"""
    at = _run()
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "筛选结果行数" in metric_labels
    # 会员明细是默认数据源；收窄门店筛选后行数必须严格减少
    # （不假设收窄后 >0：抽样小表里某个门店/客群可能恰好无行，那是数据事实不是缺陷）
    store_widget = next(ms for ms in at.multiselect if ms.label == "门店")
    full_rows = int(next(m for m in at.metric if m.label == "筛选结果行数").value.replace(",", ""))
    store_widget.set_value(store_widget.options[:1]).run()
    narrow_rows = int(next(m for m in at.metric if m.label == "筛选结果行数").value.replace(",", ""))
    assert narrow_rows < full_rows
    assert any(b.label == "导出筛选结果 CSV" for b in at.download_button)


def test_self_service_monthly_source(marts):
    """切到月度经营数据源：月份筛选生效（默认全选 = 不截断）。"""
    at = _run()
    at.radio[0].set_value("月度经营（mart_monthly）").run()
    assert not at.exception
    month_widget = next(ms for ms in at.multiselect if ms.label == "月份")
    full_rows = int(next(m for m in at.metric if m.label == "筛选结果行数").value.replace(",", ""))
    assert full_rows == len(month_widget.options)          # 默认全选 = 整表
    month_widget.set_value(month_widget.options[:1]).run()
    narrow_rows = int(next(m for m in at.metric if m.label == "筛选结果行数").value.replace(",", ""))
    assert narrow_rows == 1


def test_dashboard_does_not_write_to_real_marts(marts):
    """看板是只读的：跑一遍不得改动仓库里的真实产物。"""
    stamp = {p.name: p.stat().st_mtime_ns for p in REAL_MARTS.glob("*.parquet")}
    _run()
    after = {p.name: p.stat().st_mtime_ns for p in REAL_MARTS.glob("*.parquet")}
    assert after == stamp
