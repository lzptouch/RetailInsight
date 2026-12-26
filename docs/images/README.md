# docs/images —— 仓库内唯一受跟踪的图表快照

本目录的 PNG 是 `reports/figures/` 生成图表的**入库快照**，仅供 `README.md` 与文档内嵌展示：

- `reports/figures/` 是**构建产物**（gitignore，由 `viz/charts.py` 经 `make all` 重新生成），不入库；
- 本目录是**交付证据**（入库，保证 clone 后 README 有图）。

## 同步规则

重跑流水线后若图表内容变化，把新图从 `reports/figures/` 覆盖到本目录（仅同步 README/文档实际引用的图，当前 4 张）：

```bash
cp reports/figures/01_gmv_trend.png reports/figures/05_segment_bar.png \
   reports/figures/07_lift_curve.png reports/figures/12_rule_network.png docs/images/
```

新增文档插图时：优先直接引用本目录；不要往 `reports/figures/` 手工塞图（会被 `make all` 覆盖）。
