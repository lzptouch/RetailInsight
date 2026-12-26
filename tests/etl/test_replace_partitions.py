"""replace_partitions 的单元测试（P1-1 增量 ETL 的写入原语）。

守卫的是「只重写指定分区、其余分区原样」这一语义 —— 增量 ETL 的正确性
取决于旧分区**不被波及**（守卫测试再断言增量与全量逐行一致）。
"""
import pandas as pd

from retailinsight.io.loader import read_items, replace_partitions, write_partitioned


def _items(months: list[str]) -> pd.DataFrame:
    rows = [(f"txn-{m}-1", m) for m in months]
    return pd.DataFrame(rows, columns=["txn_id", "txn_month"])


def test_replace_only_touched_partitions(tmp_path):
    d = tmp_path / "items"
    write_partitioned(_items(["2022-01", "2022-02", "2022-03"]), d, "txn_month")

    replace_partitions(_items(["2022-03", "2022-04"]), d, "txn_month",
                       ["2022-03", "2022-04"])

    got = read_items(d)
    months = sorted(got["txn_month"].astype(str).unique())
    # 2022-01/02 原样保留；2022-03 被重写；2022-04 新增
    assert months == ["2022-01", "2022-02", "2022-03", "2022-04"]
    # 重写分区不残留旧行：2022-03 只剩新数据的一条
    assert (got["txn_month"].astype(str) == "2022-03").sum() == 1


def test_replace_removes_empty_month(tmp_path):
    """数据里已不存在的月份分区被删除 —— 与全量跑「不产出空分区」的语义一致。"""
    d = tmp_path / "items"
    write_partitioned(_items(["2022-01", "2022-02"]), d, "txn_month")

    replace_partitions(_items(["2022-01"]), d, "txn_month", ["2022-02"])

    got = read_items(d)
    assert sorted(got["txn_month"].astype(str).unique()) == ["2022-01"]
