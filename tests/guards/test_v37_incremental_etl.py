"""P1-1 增量 ETL 的守卫测试：增量跑与全量跑的 interim 产物**逐行一致**。

对齐计划 P1-1 的验收线：「增量跑与全量跑的 marts 一致（守卫测试断言）」。
这里直接对 etl 产物（interim transactions + 明细分区）断言 —— marts 由后续
stage 从 interim 纯函数式派生，interim 一致则 marts 必然一致。

测试在 tmp 沙盒里跑两份完整 etl（全量 → 快照 → 增量），不触碰工作区
data/interim 产物；原始数据只读。缺 raw 数据（如 CI 上没跑过 gen）时跳过。
"""
from pathlib import Path

import pandas as pd
import pytest

from retailinsight.io.loader import read_items, read_parquet

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

SINCE = "2022-01"   # 数据末期前的任一月：覆盖「重写部分分区 + 保留部分分区」


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(list(df.columns)).reset_index(drop=True)


@pytest.mark.skipif(not (RAW / "transactions.parquet").exists(),
                    reason="raw 数据未生成：先跑 gen stage")
def test_incremental_etl_matches_full(tmp_path, monkeypatch):
    import retailinsight.etl.pipeline as pipe

    interim = tmp_path / "interim"
    interim.mkdir()
    monkeypatch.setattr(pipe, "INTERIM_DIR", interim)
    monkeypatch.setattr(pipe, "ITEMS_DIR", tmp_path / "items")
    monkeypatch.setattr(pipe, "ITEMS_FILE", tmp_path / "transaction_items.parquet")
    monkeypatch.setattr(pipe, "QUALITY_DIR", tmp_path / "quality")

    pipe.run_etl()                      # 全量（基线）
    txn_full = read_parquet(interim / "transactions.parquet")
    items_full = read_items(tmp_path / "items")

    report = pipe.run_etl(since=SINCE)  # 增量：只重跑 2022-01 及以后
    txn_inc = read_parquet(interim / "transactions.parquet")
    items_inc = read_items(tmp_path / "items")

    # 行集合 + 取值逐行一致（顺序不做断言：全量按 raw 序、增量按 旧+新 序）
    pd.testing.assert_frame_equal(_sorted(txn_full), _sorted(txn_inc))
    pd.testing.assert_frame_equal(_sorted(items_full), _sorted(items_inc))
    # 增量确实只动了 since 起的分区：之前的月份在盘上原样
    kept = {p.name for p in (tmp_path / "items").iterdir()}
    assert "txn_month=2021-12" in kept and f"txn_month={SINCE}" in kept

    # 质量报告如实标注增量口径
    assert report["details"]["incremental_since"] == SINCE
    # 增量报告只描述本次切片，不是全量
    assert report["after"]["transactions"] < len(txn_full)


def test_since_format_validated():
    """CLI 契约：--since 必须是合法的 YYYY-MM 月份，非法值直接拒绝（非静默忽略）。"""
    import subprocess
    import sys

    for bad in ("202201", "2022-13", "2022-00"):
        r = subprocess.run(
            [sys.executable, "-m", "retailinsight.cli", "run", "--stage", "etl",
             "--since", bad], capture_output=True, text=True)
        assert r.returncode != 0, f"--since {bad} 应被拒绝"
        assert "YYYY-MM" in r.stderr
