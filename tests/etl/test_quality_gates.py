"""质量门禁与历史归档的单元测试（对齐计划 P1-2）。

- check_quality_gates：正常报告通过；三条门槛（保留率 / 非会员占比 / 逻辑冲突率）
  各自被突破时显式抛 QualityGateError；
- archive_quality_report：按时间戳落盘 history/，内容可回读（质量趋势可回溯的前提）。
"""
import json

import pytest

from retailinsight.etl.quality import (
    QUALITY_GATES,
    QualityGateError,
    archive_quality_report,
    check_quality_gates,
)

#: 与当前真实数据同量级、但留足余量的「正常报告」
_GOOD = {
    "before": {"transactions": 315_139, "transaction_items": 2_200_000},
    "after": {"transactions": 308_956, "transaction_items": 2_174_049},
    "details": {"missing_member": 9_354, "logic_errors": 1_511, "dedup_removed": 1_568},
}


def _mutate(**details):
    import copy
    r = copy.deepcopy(_GOOD)
    r["details"].update(details)
    return r


def test_gates_pass_on_healthy_report():
    check_quality_gates(_GOOD)   # 不抛即通过


@pytest.mark.parametrize("report,which", [
    # 去重/异常剔除 10% —— 远超 5% 上限（raw 损坏类事故）
    ({"before": {"transactions": 100_000}, "after": {"transactions": 90_000},
      "details": {"missing_member": 100, "logic_errors": 50}}, "保留率"),
    # 非会员占比 10% —— member_id 缺失泛滥
    (_mutate(missing_member=30_000), "非会员"),
    # 逻辑冲突率 5% —— 时间戳/注册时间矛盾成灾
    (_mutate(logic_errors=16_000), "逻辑冲突"),
])
def test_gates_fail_on_dirty_report(report, which):
    with pytest.raises(QualityGateError, match=which):
        check_quality_gates(report)


def test_gate_thresholds_are_documented_safety_margins():
    """门槛必须显著松于当前实测值（保留率 98.0% / 3.0% / 0.5%），
    防止把「正常波动」卡成事故 —— 门禁抓的是批次级烂数据，不是噪声。"""
    healthy = {
        "before": {"transactions": 100_000},
        "after": {"transactions": 98_000},
        "details": {"missing_member": 3_000, "logic_errors": 500},
    }
    check_quality_gates(healthy)
    assert QUALITY_GATES["txn_retention_min"] < 0.98
    assert QUALITY_GATES["non_member_rate_max"] > 0.03
    assert QUALITY_GATES["logic_error_rate_max"] > 0.005


def test_archive_quality_report(tmp_path, monkeypatch):
    import retailinsight.etl.quality as quality

    monkeypatch.setattr(quality, "QUALITY_DIR", tmp_path)
    path = archive_quality_report(_GOOD, ts="20261226_120000")

    assert path.parent.name == "history"
    assert path.name == "数据质量报告_20261226_120000.json"
    assert json.loads(path.read_text(encoding="utf-8"))["after"] == _GOOD["after"]
