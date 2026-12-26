"""下钻选点解析的单元测试（回归 2026-12-27 浏览器实测抓到的崩溃）。

事故：真实浏览器点击散点后 plotly 返回的 ``customdata`` 是数组
（实测 2 元素），旧代码 ``view["member_id"] == mid`` 按标量比较直接
``ValueError: Lengths must match``，整个会员下钻详情面板崩溃。
AppTest 注入不了 plotly 选点事件，这类缺陷只能靠真实浏览器 + 本单测守住。
"""
from retailinsight.dashboard.drilldown import picked_member_id


def test_scalar_customdata():
    assert picked_member_id({"customdata": 18494}) == 18494
    assert picked_member_id({"customdata": "18494"}) == 18494   # 字符串也兜住


def test_array_customdata_takes_first():
    """实测崩溃 payload：customdata 为数组。取首元素（显式声明的唯一自定义列）。"""
    assert picked_member_id({"customdata": [18494, "沉睡流失"]}) == 18494
    assert picked_member_id({"customdata": [18494]}) == 18494


def test_falls_back_to_hovertext():
    assert picked_member_id({"hovertext": 29020}) == 29020
    assert picked_member_id({"customdata": [], "hovertext": 1273}) == 1273


def test_dirty_inputs_return_none_instead_of_raising():
    """脏输入一律 None：下钻是增强体验，任何情况下都不许崩整页。"""
    assert picked_member_id({}) is None
    assert picked_member_id({"customdata": None}) is None
    assert picked_member_id({"customdata": []}) is None
    assert picked_member_id({"customdata": [None]}) is None
    assert picked_member_id({"customdata": ["abc"]}) is None
