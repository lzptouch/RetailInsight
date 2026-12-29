# docs/images —— README 看板截图

本目录只保存 README 实际引用的看板截图，确保克隆仓库后可以直接预览最新前端界面。
截图来自真实 NiceGUI 页面，不是设计稿，也不由 `make all` 自动生成。

| 文件 | 页面 | 路由 |
| --- | --- | --- |
| `dashboard_overview.png` | 经营驾驶舱 | `/` |
| `dashboard_segments.png` | 客群分析 | `/segments` |
| `dashboard_products.png` | 商品洞察 | `/products` |
| `dashboard_churn.png` | 流失预警 | `/churn` |
| `dashboard_explore.png` | 自助明细 | `/explore` |

## 更新规则

1. 先运行 `make all` 生成最新 mart，再运行 `make dashboard` 启动看板。
2. 使用桌面浏览器、1440 × 1000 视口和默认暗色主题逐页检查并截图。
3. 前端布局、路由、指标口径或数据基线变化后，同步更新对应截图与 README 描述。
4. 只保留 README 实际引用的图片，避免旧截图继续造成误导。

`reports/figures/` 仍是离线分析图的构建产物，与本目录的看板截图用途不同；两者不要混用。
