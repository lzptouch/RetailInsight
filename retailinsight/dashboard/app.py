"""NiceGUI 看板（v4.1 多页面版：页签 → 左侧栏导航 + 独立路由）。

v4.0 从 Streamlit 重写为 NiceGUI；v4.1 把 5 个页签拆成 5 个独立路由页面
（`/@ui.page`），左侧栏承担页面切换。多页面相对页签的收益：
- URL 可直达/可分享（`/churn` 直接打开流失预警），浏览器前进后退可用；
- 每页只构建自己的组件，首屏更轻；
- 导航栏可扩展（新增页面 = NAV 加一行 + 一个 @ui.page 函数）。

口径纪律不变：只读 `data/marts/`（`RETAILINSIGHT_MARTS` 可重定向），
指标不在看板重算；不引重型前端（NiceGUI + plotly 封顶）。

启动：python -m retailinsight.dashboard.app [--port 8501]
"""
import argparse
import logging
import os
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio
from nicegui import ui

from retailinsight.dashboard.drilldown import picked_member_id

log = logging.getLogger(__name__)

pio.templates.default = "plotly_dark"   # 图表暗色模板，与看板主题一致

ROOT = Path(__file__).resolve().parent.parent.parent
# 允许用环境变量指向另一套产物目录（HTTP 冒烟测试与「换一份数据看看」）
MARTS = Path(os.environ.get("RETAILINSIGHT_MARTS") or ROOT / "data" / "marts")

#: 左侧栏导航表：新增页面在此登记 + 一个 @ui.page 函数
NAV = [
    ("/", "📊", "经营驾驶舱"),
    ("/segments", "👥", "客群分析"),
    ("/products", "🛍️", "商品洞察"),
    ("/churn", "⚠️", "流失预警"),
    ("/explore", "🔍", "自助明细"),
]

# ---------------------------------------------------------------- 数据（启动时只读载入）
DATA: dict[str, pd.DataFrame] = {}


def _load() -> None:
    names = ["mart_rfm", "mart_monthly", "mart_quarterly", "mart_member_profile",
             "mart_basket_rules", "mart_churn_score"]
    optional = ["mart_cluster", "mart_basket_rules_sku", "mart_basket_rules_store"]
    for name in names:
        DATA[name] = pd.read_parquet(MARTS / f"{name}.parquet")
    for name in optional:
        p = MARTS / f"{name}.parquet"
        if p.exists():
            DATA[name] = pd.read_parquet(p)
    log.info("[dashboard] 已载入 %d 张 mart（%s）", len(DATA), MARTS)


# ---------------------------------------------------------------- 图表（模块级缓存，plotly 浏览器端渲染）
FIGS: dict[str, object] = {}


def _build_figs() -> None:
    monthly = DATA["mart_monthly"]
    FIGS["monthly_gmv"] = px.line(
        monthly, x=monthly["month"].astype(str), y="gmv", markers=True,
        labels={"gmv": "GMV（元）", "x": "月份"}, title="月度 GMV 趋势")
    quarterly = DATA["mart_quarterly"]
    FIGS["quarterly_gmv"] = px.bar(
        quarterly, x=quarterly["quarter"].astype(str), y="gmv",
        labels={"gmv": "GMV（元）", "x": "季度"}, title="季度 GMV")

    profile = DATA["mart_member_profile"]
    cluster = DATA.get("mart_cluster")
    plot_df = profile.dropna(subset=["recency_days", "monetary", "frequency"]).copy()
    plot_df["客群"] = plot_df["rfm_segment"]
    color_col = "客群"
    if cluster is not None and "cluster_name" in cluster.columns:
        plot_df = plot_df.merge(cluster[["member_id", "cluster_name"]],
                                on="member_id", how="left")
        color_col = "cluster_name"
    FIGS["scatter"] = px.scatter(
        plot_df, x="recency_days", y="monetary", color=color_col,
        size="frequency", hover_name="member_id",
        custom_data=["member_id"],
        log_y=True, opacity=0.65,
        title="R 值（距上次消费天数）× M 值（净消费额），气泡大小=消费频次",
        labels={"recency_days": "R 值（距上次消费天数）",
                "monetary": "M 值（净消费额，元，对数轴）",
                "frequency": "消费频次", color_col: "聚类"})
    FIGS["churn_hist"] = px.histogram(
        DATA["mart_churn_score"], x="churn_prob", nbins=50,
        labels={"churn_prob": "流失概率"}, title="流失概率分布")


# ---------------------------------------------------------------- UI 组件工厂
def df_table(df: pd.DataFrame, limit: int = 1000, **kwargs) -> ui.table:
    """展示用表格：截断 + float 列保留两位（原始精度保留在数据与导出里）。

    float32 列必须先转 float64 再 round——marts 经 optimize_dtypes 后是
    float32，直接序列化会把 309.4 展开成 309.3999938964844（浏览器实测）。
    """
    view = df.head(limit).reset_index(drop=True)
    for col in view.select_dtypes("float").columns:
        view[col] = view[col].astype("float64").round(2)
    return ui.table.from_pandas(view, **kwargs)


def kpi_card(label: str, value: str) -> None:
    with ui.card().classes("flex flex-col items-center py-3 w-full"):
        ui.label(value).classes("text-2xl font-bold")
        ui.label(label).classes("text-xs text-grey mt-1")


def page_header(title: str, subtitle: str = "") -> None:
    """页内标题区：大标题 + 灰色副标题。"""
    ui.label(title).classes("text-h5")
    if subtitle:
        ui.label(subtitle).classes("text-grey text-sm -mt-2")


# ---------------------------------------------------------------- 布局（头部 + 左侧导航）
@contextmanager
def layout(active: str):
    """共享外壳：头部（品牌 + 当前页 + 暗色开关）+ 左侧导航 + 数据快照。

    ``active`` 为当前路由路径，用于导航项高亮。
    """
    with ui.header().classes("items-center gap-3"):
        ui.button(icon="menu", on_click=lambda: drawer.toggle()).props("flat round dense")
        ui.label("🛒").classes("text-h6")
        with ui.element("div").classes("flex flex-col leading-tight"):
            ui.label("RetailInsight 商超会员画像看板").classes("text-subtitle1 font-bold")
            ui.label("只读决策支持 · 数据 marts T+1").classes(
                "text-caption text-white opacity-80")
        ui.space()
        title_map = {p: t for p, _, t in NAV}
        ui.chip(title_map.get(active, ""), icon="place").classes(
            "bg-white text-primary").props("dense")
        dark = ui.dark_mode(True)
        ui.switch("暗色", value=True).bind_value(dark).props("dense")

    with ui.left_drawer(value=True, bordered=True).classes("p-2 gap-1") as drawer:
        ui.label("导航").classes("text-xs text-grey px-3 pt-2")
        with ui.list():
            for path, icon, label in NAV:
                item = ui.item(on_click=lambda p=path: ui.navigate.to(p))
                with item:
                    with ui.item_section().props("avatar"):
                        ui.icon(icon)
                    ui.item_section(label)
                if path == active:
                    item.classes("bg-blue-600 text-white rounded-borders")
                    item.props("active")
        ui.separator()
        ui.label("DATA SNAPSHOT").classes("text-xs text-grey px-3")
        rfm = DATA["mart_rfm"]
        months = DATA["mart_monthly"]["month"].astype(str)
        ui.markdown(f"**数据窗口**　{months.min()} ~ {months.max()}"
                    f"（{len(months)} 个月）  \n**分析会员**　{len(rfm):,} 人").classes("px-3")
        ui.separator()
        ui.label("口径纪律").classes("text-xs text-grey px-3")
        ui.markdown("看板只读 `data/marts/`，指标不在此重算；"
                    "口径单一真相源在 `retailinsight/features/`。").classes("px-3")

    yield

    ui.separator()
    ui.label(f"数据目录 {MARTS} ｜ 口径单一真相源 retailinsight/features/") \
        .classes("text-xs text-grey p-2")


# ---------------------------------------------------------------- 页面一：经营驾驶舱
@ui.page("/")
def page_dashboard() -> None:
    with layout("/"):
        rfm = DATA["mart_rfm"]
        churn = DATA["mart_churn_score"]
        monthly = DATA["mart_monthly"]
        page_header("经营驾驶舱", "核心经营指标与 GMV 趋势")
        with ui.element("div").classes("grid grid-cols-2 md:grid-cols-5 gap-4 w-full my-4"):
            kpi_card("分析会员数", f"{len(rfm):,}")
            kpi_card("总净消费额（万元）", f"{rfm['monetary'].sum() / 1e4:,.1f}")
            kpi_card("人均消费（元）", f"{rfm['monetary'].mean():,.0f}")
            kpi_card("人均消费频次（次）", f"{rfm['frequency'].mean():.1f}")
            kpi_card("高危会员数", f"{(churn['risk_level'] == '高').sum():,}")
        ui.plotly(FIGS["monthly_gmv"]).classes("w-full")
        df_table(monthly.assign(month=monthly["month"].astype(str)), pagination=12)
        ui.plotly(FIGS["quarterly_gmv"]).classes("w-full")
        df_table(DATA["mart_quarterly"].assign(
            quarter=DATA["mart_quarterly"]["quarter"].astype(str)), pagination=12)


# ---------------------------------------------------------------- 页面二：客群分析
@ui.page("/segments")
def page_segments() -> None:
    with layout("/segments"):
        rfm = DATA["mart_rfm"]
        profile = DATA["mart_member_profile"]
        page_header("客群分析", "RFM 8 群分布 · 点击散点下钻会员画像")
        seg = (rfm.groupby("rfm_segment")
               .agg(会员数=("member_id", "count"), 人均净消费=("monetary", "mean"),
                    平均未消费天数=("recency_days", "mean"), 人均频次=("frequency", "mean"))
               .round(1).sort_values("会员数", ascending=False).reset_index())
        df_table(seg, pagination=12)

        segs = sorted(profile["rfm_segment"].dropna().unique())
        seg_filter = ui.select(segs, value=segs, multiple=True, label="按客群筛选",
                               with_input=True).classes("w-full")
        with ui.row().classes("w-full no-wrap gap-4"):
            scatter = ui.plotly(FIGS["scatter"]).classes("grow")
            with ui.card().classes("w-80 shrink-0"):
                ui.label("会员下钻详情").classes("text-h6")
                drill = ui.column().classes("w-full gap-1")

                def show_member(mid: int | None) -> None:
                    drill.clear()
                    view = profile
                    if seg_filter.value:
                        view = view[view["rfm_segment"].isin(seg_filter.value)]
                    row = (view[view["member_id"] == mid].head(1)
                           if mid is not None else view.head(1))
                    if len(row) == 0:
                        with drill:
                            ui.label("该会员不在当前筛选范围").classes("text-grey")
                        return
                    r = row.iloc[0]
                    with drill:
                        ui.markdown(f"**会员 {int(r['member_id'])}**")
                        ui.markdown(
                            f"客群 {r.get('rfm_segment', '-')} ｜ 流失概率 "
                            f"{r['churn_prob']:.1%}" if pd.notna(r.get("churn_prob"))
                            else f"客群 {r.get('rfm_segment', '-')}")
                        ui.markdown(f"净消费额 **{r.get('monetary', 0):,.0f}** 元 ｜ "
                                    f"频次 **{r.get('frequency', 0):.0f}** ｜ "
                                    f"距上次消费 **{r.get('recency_days', 0):.0f}** 天")
                        clv = r.get("clv")
                        ui.markdown(f"CLV **{clv:,.0f}** 元" if pd.notna(clv) else "CLV 未覆盖")
                        ui.markdown(f"偏好品类：{r.get('top_categories', '-')}  ")
                        peers = view[view["rfm_segment"] == r.get("rfm_segment")]
                        ui.markdown(f"同客群对比（{r.get('rfm_segment')}，{len(peers):,} 人）："
                                    f"人均净消费 {peers['monetary'].mean():,.0f} 元，"
                                    f"人均频次 {peers['frequency'].mean():.1f}")

                # NiceGUI 事件对象是 GenericEventArguments，payload 在 .args
                scatter.on("plotly_click", lambda e: show_member(
                    picked_member_id((e.args.get("points") or [{}])[0])))

                seg_filter.on_value_change(lambda: show_member(None))
                ui.label("在左侧散点图中点击任意一个点，查看该会员画像").classes("text-xs text-grey")
                show_member(None)
        with ui.expansion("会员明细（抽样 500 条）", icon="table"):
            df_table(profile.sample(min(500, len(profile)), random_state=42),
                     pagination=15)


# ---------------------------------------------------------------- 页面三：商品洞察
@ui.page("/products")
def page_products() -> None:
    with layout("/products"):
        monthly = DATA["mart_monthly"]
        page_header("商品洞察", "品类 / SKU / 分门店三级关联规则")
        ui.label("关联规则 Top 30（品类级）").classes("text-h6")
        df_table(DATA["mart_basket_rules"].head(30), pagination=15)
        sku = DATA.get("mart_basket_rules_sku")
        if sku is not None:
            ui.label(f"关联规则（SKU 级，前 10 条，共 {len(sku):,} 条）").classes("text-h6 mt-4")
            df_table(sku.sort_values("lift", ascending=False).head(10), pagination=10)
        store = DATA.get("mart_basket_rules_store")
        if store is not None:
            ui.label("分门店关联规则（Top 20）").classes("text-h6 mt-4")
            df_table(store.sort_values("lift", ascending=False).head(20), pagination=10)
        ui.label("品类结构与时段（月度经营）").classes("text-h6 mt-4")
        df_table(monthly.assign(month=monthly["month"].astype(str)), pagination=12)


# ---------------------------------------------------------------- 页面四：流失预警
@ui.page("/churn")
def page_churn() -> None:
    with layout("/churn"):
        churn = DATA["mart_churn_score"]
        page_header("流失预警", f"高危会员 {(churn['risk_level'] == '高').sum():,} 人")
        risk = ui.toggle(["低", "中", "高"], value="高").classes("my-2")

        cols = ["member_id", "churn_prob", "risk_level", "recency_days",
                "frequency", "monetary", "top_shap_feature"]
        cols = [c for c in cols if c in churn.columns]

        def risk_table() -> ui.table:
            view = (churn[churn["risk_level"] == risk.value]
                    .sort_values("churn_prob", ascending=False))
            tbl = df_table(view[cols], pagination={"rowsPerPage": 20})
            # 概率列：透明度随概率渐变的红色背景 + 百分比格式。
            # 用 Quasar 列插槽（body-cell-*）实现——NiceGUI 4 不再把
            # "function..." 字符串当 JS 转换（v3.x 旧行为已移除）。
            # Vue 对象语法绑定 :style，避免引号嵌套地狱。
            tbl.add_slot(
                "body-cell-churn_prob",
                '<q-td :props="props" :style="{ backgroundColor: '
                "'rgba(198,40,40,' + Math.min(0.15 + props.value * 0.8, 0.95) + ')'"
                ', color: \'#fff\' }">{{ (props.value * 100).toFixed(1) + "%" }}</q-td>')
            return tbl

        risk_holder = ui.column().classes("w-full")
        with risk_holder:
            risk_table()

        def refresh_risk() -> None:
            risk_holder.clear()
            with risk_holder:
                risk_table()

        risk.on_value_change(refresh_risk)

        ui.button("导出高危名单 CSV", icon="download",
                  on_click=lambda: ui.download(
                      churn[churn["risk_level"] == "高"][cols].to_csv(index=False).encode(),
                      "high_risk_members.csv", "text/csv")).classes("mt-2")
        ui.plotly(FIGS["churn_hist"]).classes("w-full mt-4")
        if "top_shap_feature" in churn.columns:
            dist = (churn["top_shap_feature"].value_counts().head(15)
                    .rename_axis("特征").reset_index(name="会员数"))
            ui.label("归因特征分布（逐会员 Top 归因）").classes("text-h6 mt-4")
            df_table(dist, pagination=15)


# ---------------------------------------------------------------- 页面五：自助明细
@ui.page("/explore")
def page_explore() -> None:
    with layout("/explore"):
        monthly = DATA["mart_monthly"]
        months = monthly["month"].astype(str)
        page_header("自助明细查询", "按门店 / 客群 / 月份筛选 mart 明细，可导出 CSV；只读不重算。")
        src = ui.toggle(["会员明细", "月度经营"], value="会员明细").classes("my-2")
        with ui.row().classes("w-full gap-4"):
            filter_box = ui.row().classes("gap-4")
            result = ui.column().classes("w-full gap-2")

        def render_detail() -> None:
            result.clear()
            filter_box.clear()
            if src.value == "会员明细":
                prof = DATA["mart_member_profile"]
                with filter_box:
                    stores = sorted(prof["store_id"].dropna().unique())
                    segs2 = sorted(prof["rfm_segment"].dropna().unique())
                    f_store = ui.select(stores, value=stores, multiple=True,
                                        label="门店", with_input=True)
                    f_seg = ui.select(segs2, value=segs2, multiple=True,
                                      label="客群", with_input=True)
                view = prof[prof["store_id"].isin(f_store.value)
                            & prof["rfm_segment"].isin(f_seg.value)]
                for w in (f_store, f_seg):
                    w.on_value_change(lambda: render_detail())
            else:
                mon = monthly.assign(month_str=months)
                with filter_box:
                    f_month = ui.select(months.tolist(), value=months.tolist(),
                                        multiple=True, label="月份", with_input=True)
                view = mon[mon["month_str"].isin(f_month.value)]
                f_month.on_value_change(lambda: render_detail())
            with result:
                ui.label(f"筛选结果行数：{len(view):,}").classes("text-h6")
                df_table(view.drop(columns=["month_str"], errors="ignore"),
                         pagination=20)
                ui.button("导出筛选结果 CSV", icon="download",
                          on_click=lambda v=view: ui.download(
                              v.to_csv(index=False).encode(),
                              "mart_detail.csv", "text/csv"))

        src.on_value_change(lambda: render_detail())
        render_detail()


def main() -> None:
    parser = argparse.ArgumentParser(prog="retailinsight.dashboard")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    _load()
    _build_figs()
    ui.run(title="RetailInsight 商超会员画像看板", port=args.port,
           show=False, reload=False, favicon="🛒")


if __name__ in {"__main__", "__mp_main__"}:
    main()
