"""看板下钻的选点解析（独立小模块以便单测）。

为什么独立成文件：``app.py`` 在 import 时就会执行 streamlit 命令，
无法被普通 pytest 导入；而选点事件的 payload 结构只能靠**真实浏览器**
验证（AppTest 注入不了 plotly 选点事件）—— 2026-12-27 浏览器实测抓到：
``customdata`` 在 plotly 里恒为数组（本次点击返回 2 元素数组），
旧代码按标量用直接 ``ValueError: Lengths must match``。
"""


def picked_member_id(point: dict) -> int | None:
    """从 plotly 选点事件（``points[i]``）解析 member_id，失败返回 None。

    解析顺序：``customdata``（显式传入的自定义列，数组取首元素）→
    ``hovertext``（hover_name=member_id 时的回退）→ None。
    任何脏输入都返回 None 而不是抛异常 —— 下钻是增强体验，崩整页不可接受。
    """
    mid = point.get("customdata")
    if isinstance(mid, (list, tuple)):
        mid = mid[0] if mid else None
    if mid is None:
        mid = point.get("hovertext")
    try:
        return int(mid)
    except (TypeError, ValueError):
        return None
