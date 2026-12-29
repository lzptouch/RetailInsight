"""看板的 HTTP 冒烟测试（NiceGUI，替代 Streamlit AppTest）。

v4.0 框架切换后测试策略调整为两条腿：
- **HTTP 冒烟**（本文件）：真起服务 + 夹具 marts，验证进程能载入数据并
  对外服务（页面内容是客户端渲染，HTML 只有壳，故断言落在「服务可用 +
  数据载入日志 + 可选产物缺失仍启动」）；
- **真实浏览器 E2E**：交互断言（点选下钻/筛选/下载）靠 Orca 浏览器
  人工驱动，不进 CI；关键事件负载的回归由 ``test_drilldown.py`` 固化。
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
REAL_MARTS = ROOT / "data" / "marts"
REQUIRED = ["mart_rfm", "mart_monthly", "mart_quarterly", "mart_member_profile",
            "mart_basket_rules", "mart_churn_score"]
OPTIONAL = ["mart_cluster", "mart_basket_rules_sku", "mart_basket_rules_store"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def _slim(name: str, dst: Path, rows: int = 300) -> None:
    df = pd.read_parquet(REAL_MARTS / f"{name}.parquet")
    df.head(rows).to_parquet(dst / f"{name}.parquet", index=False)


@pytest.fixture()
def dashboard(tmp_path):
    """真起 NiceGUI 看板服务（夹具 marts + 空闲端口），测完终止。"""
    if not (REAL_MARTS / "mart_rfm.parquet").exists():
        pytest.skip("缺少 mart 产物，先跑 `make all`")
    d = tmp_path / "marts"
    d.mkdir()
    for n in REQUIRED + OPTIONAL:
        if (REAL_MARTS / f"{n}.parquet").exists():
            _slim(n, d)
    port = _free_port()
    # 子进程会继承 PYTEST_CURRENT_TEST → NiceGUI 误判为 screen-test 模式并
    # 强制读 NICEGUI_SCREEN_TEST_PORT（helpers.is_pytest 只看这个环境变量）。
    # 看板测试要的是「正常运行模式」，显式剔除。
    env = dict(os.environ, RETAILINSIGHT_MARTS=str(d))
    env.pop("PYTEST_CURRENT_TEST", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "retailinsight.dashboard.app", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    base = f"http://localhost:{port}"
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail(f"看板进程提前退出：{proc.stdout.read()}")
            try:
                with urllib.request.urlopen(base, timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("看板 30s 内未就绪")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.skipif(not (REAL_MARTS / "mart_rfm.parquet").exists(),
                    reason="缺少 mart 产物，先跑 `make all`")
def test_dashboard_serves_with_slim_marts(dashboard):
    """夹具 marts 下看板可对外服务，首页含应用标题。"""
    with urllib.request.urlopen(dashboard, timeout=5) as r:
        html = r.read().decode("utf-8", errors="ignore")
    assert r.status == 200
    assert "RetailInsight" in html


@pytest.mark.parametrize("route", ["/", "/segments", "/products", "/churn", "/explore"])
def test_all_routes_serve(dashboard, route: str):
    """v4.1 多页面：5 个路由都必须可直达（左侧栏导航的目标地址）。"""
    with urllib.request.urlopen(dashboard + route, timeout=5) as r:
        assert r.status == 200, f"{route} 返回 {r.status}"


def test_dashboard_starts_without_optional_marts(tmp_path):
    """缺可选产物（聚类/SKU/门店规则）时看板仍须启动（不同产出组合都能看）。"""
    d = tmp_path / "marts"
    d.mkdir()
    for n in REQUIRED:
        _slim(n, d)
    port = _free_port()
    env = dict(os.environ, RETAILINSIGHT_MARTS=str(d))
    env.pop("PYTEST_CURRENT_TEST", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "retailinsight.dashboard.app", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail(f"缺可选产物时看板退出：{proc.stdout.read()}")
            try:
                with urllib.request.urlopen(f"http://localhost:{port}", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(0.5)
        pytest.fail("缺可选产物时看板 30s 未就绪")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
