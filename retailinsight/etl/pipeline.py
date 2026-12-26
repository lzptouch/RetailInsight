"""ETL 流水线：raw → 清洗 → interim（dtype 优化后的 parquet，明细按月分区）→ 数据质量报告。

增量模式（``--since YYYY-MM``，对齐计划 P1-1）：只重跑该月及以后的明细/交易分区，
旧分区原样保留。口径保证（守卫测试强制）：**增量跑与全量跑的 interim 产物逐行一致**。

一致性来自两条刻意设计：
1. 去重与 outlier 阈值是**全局操作** —— 跨期重复单、999 分位阈值都必须基于
   全量 raw 计算（这两步的 raw 读取很便宜：交易表远小于明细表）。增量省的是
   旧分区的清洗计算与明细重写，不是全局口径参数。
2. 新切片应用与全量**完全相同**的清洗函数链（flag_returns → handle_missing_members
   → flag_logic_conflicts → clip_outliers），只是输入换成 ``txn_month >= since`` 的行。

已知边界（与全量语义等价，但如实登记）：
- 迟到的早于 ``since`` 的历史数据**不会**被增量模式拾取（须用更早的 since 或全量）；
- 维度表（members/stores/products）每次全量重写：表小、且品类别名归一是全局操作；
- 增量跑完后下游 marts 即过期 —— 打 WARNING 列出受影响产物，须重跑后续 stage。
"""

import logging

import pandas as pd

from retailinsight.etl import clean
from retailinsight.etl.quality import (
    archive_quality_report,
    build_quality_report,
    check_quality_gates,
    missing_rates,
    write_quality_report,
)
from retailinsight.io.loader import (
    derive_txn_month,
    optimize_dtypes,
    read_items,
    read_parquet,
    replace_partitions,
    write_parquet,
    write_partitioned,
)
from retailinsight.settings import (
    INTERIM_DIR,
    ITEMS_DIR,
    ITEMS_FILE,
    QUALITY_DIR,
    RAW_DIR,
    RAW_ITEMS_DIR,
)

log = logging.getLogger(__name__)


def _clean_txn_slice(txn: pd.DataFrame, members: pd.DataFrame,
                     thr: float) -> tuple[pd.DataFrame, dict]:
    """对交易切片应用与全量完全相同的清洗函数链（clip 用预算好的全局阈值）。"""
    out = clean.flag_returns(txn)
    out = clean.handle_missing_members(out)
    out = clean.flag_logic_conflicts(out, members)
    out, _ = clean.clip_outliers(out, thr=thr)
    details = {
        "missing_member": int((out["member_type"] == "非会员").sum()),
        "returns": int(out["is_return"].sum()),
        "logic_errors": int(out["is_logic_error"].sum()),
    }
    return out, details


def run_etl(since: str | None = None) -> dict:
    """跑 ETL。``since`` 为 'YYYY-MM' 时进入增量模式（见模块 docstring）。"""
    raw = {name: read_parquet(RAW_DIR / f"{name}.parquet")
           for name in ["members", "stores", "products", "transactions"]}
    raw_items = read_items(RAW_ITEMS_DIR)
    raw["transaction_items"] = raw_items

    products, alias_fixed = clean.normalize_category(raw["products"])

    # ---- 全局操作：基于全量 raw（增量模式同样如此，是与全量口径一致的前提）----
    txn_all, dedup_removed = clean.dedup_transactions(raw["transactions"])
    pos = txn_all.loc[txn_all["amount"] > 0, "amount"]
    outlier_thr = float(pos.quantile(0.999))

    if since is None:
        txn, details = _clean_txn_slice(txn_all, raw["members"], outlier_thr)
        items = raw_items[raw_items["txn_id"].isin(txn["txn_id"])]
        items = derive_txn_month(items, txn)
        before = {k: len(v) for k, v in raw.items()}
        after = {"members": len(raw["members"]), "stores": len(raw["stores"]),
                 "products": len(products), "transactions": len(txn),
                 "transaction_items": len(items)}
        cleaned = {"members": raw["members"], "stores": raw["stores"], "products": products,
                   "transactions": txn}
        missing_before = missing_rates(raw)
        missing_after = missing_rates(cleaned)
    else:
        # ---- 增量模式：txn_month >= since 的切片重清洗，旧分区原样保留 ----
        month_all = txn_all["txn_ts"].dt.strftime("%Y-%m")
        txn_new, details = _clean_txn_slice(txn_all[month_all >= since], raw["members"],
                                            outlier_thr)
        # 增量口径下去重数 = 切片内被剔掉的行数（含跨期重复单的第二次出现）
        details["dedup_removed"] = int((month_all >= since).sum() - len(txn_new))

        items_new = raw_items[raw_items["txn_id"].isin(txn_new["txn_id"])]
        items_new = derive_txn_month(items_new, txn_all)   # 月份映射与全量用同一 txn 全集

        txn_old = read_parquet(INTERIM_DIR / "transactions.parquet")
        old_month = txn_old["txn_ts"].dt.strftime("%Y-%m")
        txn_old = txn_old[old_month < since]
        txn = optimize_dtypes(pd.concat([txn_old, txn_new], ignore_index=True))

        # 质量报告的 before/after 只描述**本次切片**（details 里显式标 incremental_since）；
        # 写入独立文件、不覆盖全量报告（见文末 write_quality_report 的 path 参数）
        txn_raw_new = raw["transactions"][
            raw["transactions"]["txn_ts"].dt.strftime("%Y-%m") >= since]
        items_raw_new = raw_items[raw_items["txn_id"].isin(txn_raw_new["txn_id"])]
        before = {"members": len(raw["members"]), "stores": len(raw["stores"]),
                  "products": len(products), "transactions": len(txn_raw_new),
                  "transaction_items": len(items_raw_new)}
        after = {"members": len(raw["members"]), "stores": len(raw["stores"]),
                 "products": len(products), "transactions": len(txn_new),
                 "transaction_items": len(items_new)}
        raw_slice = dict(raw, transactions=txn_raw_new, transaction_items=items_raw_new)
        missing_before = missing_rates(raw_slice)
        missing_after = missing_rates(
            {"members": raw["members"], "stores": raw["stores"], "products": products,
             "transactions": txn_new, "transaction_items": items_new})
        details["incremental_since"] = since

    details.update({
        "dedup_removed": details.get("dedup_removed", dedup_removed),
        "alias_fixed": alias_fixed,
        "outlier_threshold": outlier_thr,
        # 清洗前 / 清洗后各记一份：缺失在原始数据里是哨兵值（member_id = -1），
        # 只在清洗后统计必然全为 0，会让「缺失率」这一节永远空表（v3.4 缺陷）。
        "missing_rates": missing_before,
        "missing_rates_after": missing_after,
    })

    # ---- 落盘：维度表 + 交易表单文件每次全写；明细分区全量清空重写 / 增量只换受影响分区 ----
    cleaned = {"members": raw["members"], "stores": raw["stores"], "products": products,
               "transactions": txn}
    for name, df in cleaned.items():
        write_parquet(optimize_dtypes(df), INTERIM_DIR / f"{name}.parquet")
    if since is None:
        write_partitioned(optimize_dtypes(items), ITEMS_DIR, "txn_month")
    else:
        # 待重写分区 = 新数据里的月份 ∪ 盘上已有且 >= since 的月份（后者在新数据
        # 里已无行时会被删除，与全量跑「不产出空分区」的语义保持一致）
        on_disk = {p.name.split("=", 1)[1] for p in ITEMS_DIR.iterdir() if p.is_dir()}
        new_months = sorted(set(items_new["txn_month"].astype(str)) | on_disk)
        new_months = [m for m in new_months if m >= since]
        replace_partitions(optimize_dtypes(items_new), ITEMS_DIR, "txn_month", new_months)
        log.warning("[etl] 增量模式（since=%s）完成，下游 marts 已过期，须重跑 rfm 及后续 stage",
                    since)
    # 清掉旧的单文件产物，避免与分区目录形成两个真相源
    for legacy in (ITEMS_FILE,):
        if legacy.exists():
            legacy.unlink()

    report = build_quality_report(before, after, details)
    # 增量报告写独立文件（数据质量报告_增量_<since>.md/json/html）：
    # 它只描述本次切片，覆盖全量报告会让缺失率表退化成单行（守卫测试 v3.4 会红）。
    # 路径显式传入（不依赖 write_quality_report 的默认参数）——沙盒测试只需
    # patch 本模块的 QUALITY_DIR，行为即可完全隔离。
    out_path = ((QUALITY_DIR / f"数据质量报告_增量_{since}.md") if since
                else (QUALITY_DIR / "数据质量报告.md"))
    path = write_quality_report(report, path=out_path)
    # P1-2 质量门禁：低于可交付下限即抛 QualityGateError（etl 非零退出）。
    # 顺序刻意是「先写报告、再归档、最后卡门禁」——报告与历史快照是事故排查
    # 证据（失败的批次同样归档），必须留下来。
    archived = archive_quality_report(report, quality_dir=QUALITY_DIR)
    log.info("[etl] 质量报告已归档 -> %s", archived)
    check_quality_gates(report)
    log.info("[etl] 质量门禁通过")
    log.info("[etl] before=%s", before)
    log.info("[etl] after=%s", after)
    log.info("[etl] 明细分区目录 -> %s", ITEMS_DIR)
    log.info("[etl] quality report -> %s", path)
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--since", default=None, help="YYYY-MM：只重跑该月及以后分区（增量模式）")
    run_etl(since=p.parse_args().since)
