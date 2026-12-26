"""P1-2 质量门禁的集成守卫：注入批次级脏数据时，etl 必须**显式非零退出**。

对应「数据验证从测试层进入流水线层」：以前数据烂了是测试红，
现在 etl 自己拒绝产出。测试在 tmp 沙盒里复制真实 raw、注入 member_id
缺失泛滥（10% > 5% 门槛），断言 run_etl 抛 QualityGateError 且
质量报告仍被写出（报告是事故排查证据，顺序：先写报告、再卡门禁）。
"""
import shutil
from pathlib import Path

import pytest

from retailinsight.io.loader import read_parquet, write_parquet

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


@pytest.mark.skipif(not (RAW / "transactions.parquet").exists(),
                    reason="raw 数据未生成：先跑 gen stage")
def test_etl_fails_explicitly_on_dirty_batch(tmp_path, monkeypatch):
    import retailinsight.etl.pipeline as pipe
    from retailinsight.etl.quality import QualityGateError

    # 沙盒：复制真实 raw，再注入 10% member_id 哨兵缺失（> 5% 门槛）
    raw_copy = tmp_path / "raw"
    shutil.copytree(RAW, raw_copy)
    txn = read_parquet(raw_copy / "transactions.parquet")
    inject = txn.sample(frac=0.10, random_state=0).index
    txn.loc[inject, "member_id"] = -1
    write_parquet(txn, raw_copy / "transactions.parquet")

    interim = tmp_path / "interim"
    interim.mkdir()
    monkeypatch.setattr(pipe, "RAW_DIR", raw_copy)
    monkeypatch.setattr(pipe, "RAW_ITEMS_DIR", raw_copy / "transaction_items")
    monkeypatch.setattr(pipe, "INTERIM_DIR", interim)
    monkeypatch.setattr(pipe, "ITEMS_DIR", tmp_path / "items")
    monkeypatch.setattr(pipe, "ITEMS_FILE", tmp_path / "transaction_items.parquet")
    monkeypatch.setattr(pipe, "QUALITY_DIR", tmp_path / "quality")

    with pytest.raises(QualityGateError, match="非会员"):
        pipe.run_etl()

    # 报告先落盘留证（排查事故的入口），门禁再炸 —— 两者顺序是刻意设计
    assert (tmp_path / "quality" / "数据质量报告.json").exists()
    # 失败的批次也归档（事故证据比成功记录更有价值）
    assert list((tmp_path / "quality" / "history").glob("数据质量报告_*.json"))
