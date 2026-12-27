"""Streamlit 看板：经营驾驶舱 / 客群分析 / 商品洞察 / 流失预警 / 自助明细。

启动：.venv/bin/streamlit run retailinsight/dashboard/app.py
数据源只读 data/marts/，不在看板里重算指标（口径单一真相源在 retailinsight/features）。

交互设计（计划 §6.2 / §九 / R-4）
--------------------------------
- **plotly 散点（R × M，气泡=频次）**：hover 显示会员摘要
- **点选下钻**：点击任意散点 → 右侧展示该会员完整画像 + 同客群对比
- **客群筛选联动**：左侧筛选客群，散点与明细同步过滤
"""
import os
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
# 允许用环境变量指向另一套产物目录：自动化测试（streamlit AppTest）与
# 「换一份数据看看」都靠它，避免测试去读写仓库里的真实产物。
MARTS = Path(os.environ.get("RETAILINSIGHT_MARTS") or ROOT / "data" / "marts")

# ---- 首屏计时（计划 §11 W5 验收：首屏 < 3 秒）----
# Streamlit 每次交互都会重跑脚本，所以计时口径是「脚本从开始跑到首屏内容
# 渲染完成」的耗时；@st.cache_data 命中缓存时这个值会显著变小。
_T0 = time.perf_counter()

st.set_page_config(page_title="RetailInsight 商超会员画像看板",
                   page_icon="🛒", layout="wide")

# 界面净化：隐藏 Streamlit 托管元素的 MainMenu / Deploy / footer。
# 只藏这三样——数据表格自带的「Download as CSV」工具条是有用功能，不动。
# （选择器按 streamlit 1.67 实测：Deploy = stBaseButton-header，菜单 = stMainMenuButton）
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stBaseButton-header"] {display: none;}
[data-testid="stMainMenuButton"] {display: none;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(MARTS / f"{name}.parquet")


@st.cache_data(ttl=3600)
def load_optional(name: str) -> pd.DataFrame | None:
    """可选产物（不存在时返回 None，让看板在不同产出组合下都能起）。"""
    p = MARTS / f"{name}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)


# 预载驾驶舱所需的两张表（缓存命中，先于侧边栏渲染以便展示真实数据快照）
rfm = load("mart_rfm")
monthly = load("mart_monthly")

st.title("RetailInsight · 商超会员用户画像看板")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 经营驾驶舱", "👥 客群分析", "🛍️ 商品洞察", "⚠️ 流失预警", "🔍 自助明细"])

# ---- 侧边栏：数据快照与口径纪律（计时展示占位在底部统一刷新）----
_st = st.sidebar.empty()
with st.sidebar:
    st.caption("DATA SNAPSHOT")
    _months = monthly["month"].astype(str)
    st.markdown(
        f"**数据窗口**　{_months.min()} ~ {_months.max()}（{len(_months)} 个月）  \n"
        f"**分析会员**　{len(rfm):,} 人")
    st.divider()
    st.caption("口径纪律")
    st.markdown("看板只读 `data/marts/`，指标不在此重算；"
                "口径单一真相源在 `retailinsight/features/`。")

with tab1:
    st.subheader("核心指标")
    churn_kpi = load("mart_churn_score")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("分析会员数", f"{len(rfm):,}")
    c2.metric("总净消费额（万元）", f"{rfm['monetary'].sum() / 1e4:,.1f}")
    c3.metric("人均消费（元）", f"{rfm['monetary'].mean():,.0f}")
    c4.metric("人均消费频次（次）", f"{rfm['frequency'].mean():.1f}")
    c5.metric("高危会员数", f"{(churn_kpi['risk_level'] == '高').sum():,}")

    st.subheader("月度 GMV 趋势（含环比/同比）")
    st.line_chart(monthly.set_index(monthly["month"].astype(str))["gmv"])
    st.dataframe(monthly.assign(month=monthly["month"].astype(str)),
                 width='stretch')

    st.subheader("季度 GMV（含环比/同比）")
    quarterly = load("mart_quarterly")
    st.bar_chart(quarterly.set_index(quarterly["quarter"].astype(str))["gmv"])
    st.dataframe(quarterly.assign(quarter=quarterly["quarter"].astype(str)),
                 width='stretch')

with tab2:
    st.subheader("RFM 客群结构")
    seg = (rfm.groupby("rfm_segment")
           .agg(会员数=("member_id", "count"), 人均净消费=("monetary", "mean"),
                平均未消费天数=("recency_days", "mean"), 人均频次=("frequency", "mean"))
           .round(1).sort_values("会员数", ascending=False))
    st.dataframe(seg, width='stretch')
    st.bar_chart(seg["会员数"])

    # ---------------- 交互散点 + 点选下钻（R-4）----------------
    st.subheader("会员分布交互图（点击散点下钻）")
    profile = load("mart_member_profile")
    cluster = load_optional("mart_cluster")

    left, right = st.columns([3, 2])
    with left:
        seg_filter = st.multiselect(
            "按客群筛选（联动下方散点与明细）",
            sorted(profile["rfm_segment"].dropna().unique()))
        view = profile if not seg_filter else profile[profile["rfm_segment"].isin(seg_filter)]

        plot_df = view.dropna(subset=["recency_days", "monetary", "frequency"]).copy()
        plot_df["客群"] = plot_df["rfm_segment"]
        if cluster is not None and "cluster_name" in cluster.columns:
            plot_df = plot_df.merge(cluster[["member_id", "cluster_name"]],
                                    on="member_id", how="left")
            color_col = "cluster_name"
        else:
            color_col = "客群"

        fig = px.scatter(
            plot_df, x="recency_days", y="monetary", color=color_col,
            size="frequency", hover_name="member_id",
            custom_data=["member_id"],   # 显式声明：选点事件按 member_id 下钻（见 drilldown.py）
            hover_data={"客群": True, "recency_days": ":,.0f",
                        "monetary": ":,.0f", "frequency": ":,.0f"},
            log_y=True,
            title="R 值（距上次消费天数）× M 值（净消费额），气泡大小=消费频次",
            labels={"recency_days": "R 值（距上次消费天数）",
                    "monetary": "M 值（净消费额，元，对数轴）",
                    "frequency": "消费频次", color_col: color_col})
        fig.update_traces(marker={"opacity": 0.65, "line": {"width": 0.5}})
        event = st.plotly_chart(fig, on_select="rerun", selection_mode="points",
                                width='stretch')

        st.dataframe(view.sample(min(500, len(view)), random_state=42),
                     width='stretch')

    with right:
        st.subheader("会员下钻详情")
        from retailinsight.dashboard.drilldown import picked_member_id
        picked = None
        sel = (event or {}).get("selection", {}) if event else {}
        points = sel.get("points", []) if isinstance(sel, dict) else []
        if points:
            mid = picked_member_id(points[0])
            if mid is not None:
                picked = view[view["member_id"] == mid].head(1)

        if picked is None:
            st.info("在上方散点图中**点击任意一个点**，即可查看该会员的完整画像与同客群对比。")
            picked = view.head(1)

        row = picked.iloc[0]
        st.markdown(f"**会员 {int(row['member_id'])}**")
        kv1, kv2 = st.columns(2)
        kv1.metric("客群", str(row.get("rfm_segment", "-")))
        kv2.metric("流失概率", f"{row['churn_prob']:.1%}"
                   if pd.notna(row.get("churn_prob")) else "未覆盖")
        kv1.metric("净消费额（元）", f"{row.get('monetary', 0):,.0f}")
        kv2.metric("消费频次", f"{row.get('frequency', 0):.0f}")
        kv1.metric("距上次消费（天）", f"{row.get('recency_days', 0):.0f}")
        kv2.metric("CLV（元）", f"{row.get('clv', 0):,.0f}"
                   if pd.notna(row.get("clv")) else "-")
        st.caption(f"偏好品类：{row.get('top_categories', '-')}　"
                   f"偏好品牌：{row.get('top_brands', '-')}　"
                   f"折扣敏感度：{row.get('discount_sensitivity', 0):.2f}")

        seg_name = row.get("rfm_segment")
        peers = view[view["rfm_segment"] == seg_name]
        if len(peers) > 1:
            st.markdown(f"**同客群对比**（{seg_name}，{len(peers):,} 人）")
            cmp = pd.DataFrame({
                "指标": ["人均净消费", "人均频次", "平均 R 值"],
                "该会员": [row.get("monetary", 0), row.get("frequency", 0),
                           row.get("recency_days", 0)],
                "客群均值": [peers["monetary"].mean(), peers["frequency"].mean(),
                             peers["recency_days"].mean()],
            }).round(1)
            cmp["差异"] = (cmp["该会员"] / cmp["客群均值"].replace(0, pd.NA) - 1).map(
                lambda x: f"{x:+.1%}" if pd.notna(x) else "-")
            st.dataframe(cmp, width='stretch')

with tab3:
    st.subheader("关联规则 Top 30（品类级）")
    rules = load("mart_basket_rules")
    st.dataframe(rules.head(30), width='stretch')

    sku_rules = load_optional("mart_basket_rules_sku")
    if sku_rules is not None:
        st.subheader("关联规则（SKU 级 · 单品级陈列建议）")
        st.caption(f"共 {len(sku_rules):,} 条，前 10 条按 lift 排序")
        st.dataframe(sku_rules.head(10), width='stretch')

    store_rules = load_optional("mart_basket_rules_store")
    if store_rules is not None:
        st.subheader("分门店关联规则（Top 20）")
        st.dataframe(store_rules.head(20), width='stretch')

    st.subheader("品类结构与时段")
    st.dataframe(monthly.assign(month=monthly["month"].astype(str)),
                 width='stretch')

with tab4:
    st.subheader("流失预警名单")
    churn = load("mart_churn_score")
    st.caption(f"高危会员 {(churn['risk_level'] == '高').sum():,} 人")
    risk = st.select_slider("风险等级", ["低", "中", "高"], value="高")
    cols = ["member_id", "churn_prob", "risk_level", "recency_days", "frequency",
            "monetary", "top_shap_feature"]
    cols = [c for c in cols if c in churn.columns]
    view = churn[churn["risk_level"] == risk].sort_values("churn_prob", ascending=False)
    show = view[cols].head(1000)
    # 概率列色阶：颜色越深风险越高，运营扫一眼就能定位头部名单
    styled = (show.style
              .background_gradient(subset=["churn_prob"], cmap="Reds")
              .format({"churn_prob": "{:.1%}"}))
    st.dataframe(styled, width='stretch')
    st.download_button("导出高危名单 CSV",
                       churn[churn["risk_level"] == "高"][cols].to_csv(index=False),
                       "high_risk_members.csv", "text/csv")

    if "top_shap_feature" in churn.columns:
        st.subheader("归因特征分布（逐会员 Top 归因）")
        dist = churn["top_shap_feature"].value_counts().head(15).rename_axis("特征").reset_index(
            name="会员数")
        st.bar_chart(dist.set_index("特征")["会员数"])

with tab5:
    # P1-5 自助明细：门店 × 月份 × 客群 筛选 mart 明细 + CSV 导出。
    # 口径纪律：只读 marts 不重算；会员级表没有月份维度（月份是月度经营表的轴），
    # 因此按数据源分两套筛选——「自助」的边界是「mart 里有什么就筛什么」。
    st.subheader("自助明细查询")
    st.caption("按门店 / 客群 / 月份筛选 mart 明细，可导出 CSV；数据与 `data/marts` 完全一致（只读不重算）。")
    src = st.radio("数据源", ["会员明细（mart_member_profile）", "月度经营（mart_monthly）"],
                   horizontal=True)
    if src.startswith("会员"):
        prof = load("mart_member_profile")
        stores = sorted(prof["store_id"].dropna().unique())
        segs = sorted(prof["rfm_segment"].dropna().unique())
        f_store = st.multiselect("门店", stores, default=stores)
        f_seg = st.multiselect("客群", segs, default=segs)
        view = prof[prof["store_id"].isin(f_store) & prof["rfm_segment"].isin(f_seg)]
        col_cfg = {
            "monetary": st.column_config.NumberColumn("净消费额（元）", format="¥%d"),
            "clv": st.column_config.NumberColumn("CLV（元）", format="¥%d"),
            "recency_days": st.column_config.NumberColumn("距上次消费（天）", format="%d"),
        }
        if "churn_prob" in prof.columns:
            col_cfg["churn_prob"] = st.column_config.NumberColumn("流失概率", format="%.1%")
    else:
        monthly = load("mart_monthly").assign(month=lambda d: d["month"].astype(str))
        months = monthly["month"].tolist()
        f_month = st.multiselect("月份", months, default=months)
        view = monthly[monthly["month"].isin(f_month)]
        col_cfg = {
            "gmv": st.column_config.NumberColumn("GMV（元）", format="¥%d"),
            "aov": st.column_config.NumberColumn("客单价（元）", format="¥%.1f"),
            "member_penetration": st.column_config.NumberColumn("会员渗透率", format="%.1%"),
        }

    st.metric("筛选结果行数", f"{len(view):,}")
    st.dataframe(view, width='stretch', column_config=col_cfg)
    st.download_button("导出筛选结果 CSV", view.to_csv(index=False),
                       "mart_detail.csv", "text/csv")

# ---- 首屏耗时展示（计划 §11 W5：首屏 < 3 秒）----
_elapsed = time.perf_counter() - _T0
_st.info(f"⏱ 本次脚本执行耗时 **{_elapsed:.2f} 秒**（含缓存命中；验收线 3 秒）")
