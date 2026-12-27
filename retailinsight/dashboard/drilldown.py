"""看板下钻的选点解析（独立小模块以便单测）。

为什么独立成文件：``app.py`` 在 import 时就会注册 NiceGUI 页面，
普通 pytest 无法安全导入；而选点事件的 payload 结构只能靠**真实浏览器**
验证。实测抓过三类事件形态：

1. **Streamlit 时代（v3.7 修）**：plotly 的 ``customdata`` 恒为数组
   （2 元素），按标量比较直接 ``ValueError`` 崩整面板；
2. **NiceGUI 事件，numpy 整列**：被序列化为 ``{"dtype","bdata"}``
   （URL-safe base64，可能缺填充），须按 ``pointIndex`` 解码；
3. **NiceGUI 事件，按点值**：顶层 ``customdata`` 已被 NiceGUI 解码为
   ``{"0": member_id}`` 字典（v4.0 真实浏览器实测的最终形态）。
"""

import base64

import numpy as np


def _decode_bdata(payload: dict) -> np.ndarray | None:
    """解码 NiceGUI 事件的二进制数组负载（{'dtype','bdata'}）。

    NiceGUI 序列化用的是 URL-safe base64 且可能缺填充，标准 b64decode
    遇到 ``-``/``_`` 会抛异常——两种解码都试，并补填充。
    """
    raw_b64 = payload["bdata"]
    padded = raw_b64 + "=" * (-len(raw_b64) % 4)
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded)
            return np.frombuffer(raw, dtype=np.dtype(payload["dtype"]))
        except Exception:  # noqa: BLE001
            continue
    return None


def picked_member_id(point: dict) -> int | None:
    """从 plotly 选点事件（``points[i]``）解析 member_id，失败返回 None。

    解析顺序（全部来自真实浏览器实测）：
    1. 顶层 ``customdata`` 已按点解码为 ``{'0': 值}`` 字典 → 直接取值；
    2. 二进制列负载 ``{'dtype','bdata'}``（顶层或 ``data`` 下）→ 按
       ``pointIndex`` 解码（numpy 整列的序列化形态）；
    3. 标量 / 数组取首元素 / ``hovertext`` 回退（历史形态兼容）。
    任何脏输入都返回 None 而不是抛异常 —— 下钻是增强体验，崩整页不可接受。
    """
    cd = point.get("customdata")
    if isinstance(cd, dict):
        if "bdata" not in cd:
            # NiceGUI 已按点解码的形态：{'0': member_id}（单自定义列）
            for v in cd.values():
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return None
            return None
        arr = _decode_bdata(cd)
        idx = int(point.get("pointIndex", -1))
        return int(arr[idx]) if arr is not None and 0 <= idx < len(arr) else None
    if cd is None:
        # 二进制列负载挂在 trace 数据下（多 trace 散点的实测形态）
        dcd = point.get("data", {}).get("customdata")
        if isinstance(dcd, dict) and "bdata" in dcd:
            arr = _decode_bdata(dcd)
            idx = int(point.get("pointIndex", -1))
            return int(arr[idx]) if arr is not None and 0 <= idx < len(arr) else None
    if isinstance(cd, (list, tuple)):
        cd = cd[0] if cd else None
    if cd is None:
        cd = point.get("hovertext")
    try:
        return int(cd)
    except (TypeError, ValueError):
        return None
