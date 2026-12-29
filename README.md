# RetailInsight

连锁商超会员画像与决策支持系统

从合成数据生成与质量治理，到 RFM 分群、K-Means 聚类、流失预测、CLV 与关联规则，
最终产出**含量化测算**的门店级运营建议、会员挽留名单和交互式决策看板。

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![239 test cases](https://img.shields.io/badge/tests-239%20cases-brightgreen)
![coverage 77.91%](https://img.shields.io/badge/coverage-77.91%25-green)
![ruff clean](https://img.shields.io/badge/lint-ruff%20clean-blue)

[项目亮点](#项目亮点) · [快速开始](#快速开始) · [核心结果](#核心结果) · [系统架构](#系统架构) · [交付物](#交付物) · [文档导航](#文档导航)

![RetailInsight 经营驾驶舱](docs/images/dashboard_overview.png)

经营驾驶舱：核心 KPI、月度 GMV 趋势与经营明细；截图来自当前代码启动的真实 NiceGUI 页面。

> **重要说明：** 本项目全部使用算法生成的合成数据，不含真实个人信息。文中指标用于验证分析方法和工程链路，不代表真实业务表现；uplift 结果来自仿真，不能替代真实 A/B 实验。

## 项目亮点

RetailInsight 不是彼此独立的分析脚本，而是一条**可复现、可验证、可交付**的数据分析流水线：

- **完整业务闭环**：数据生成 → ETL 与质量门禁 → 会员分群 → 流失与 CLV 建模 → 商品关联分析 → 决策报告与看板。
- **结论可验证**：利用先验人群、强关联组合和脏数据埋点验收算法；通过时间外回测、pandas/DuckDB 双实现和模型对照验证结果。
- **建议可执行**：8 条决策建议均含量化测算，并输出高危会员触达名单、规则化券面额和门店级商品规则。
- **工程可复现**：统一 CLI 编排 15 个离线 stage，固定随机种子，模型工件与参数留痕，支持增量 ETL、模型复用和显式降级。
- **交互可下钻**：NiceGUI + Plotly 五页看板，支持独立路由、客群筛选、会员画像下钻、自助明细查询与 CSV 导出。

## 快速开始

### 环境要求

- Python **3.11+**，开发与 CI 基线为 **3.13**。
- 推荐使用 `venv + pip`；仓库也提供 `uv.lock`，可使用 `uv sync --extra dev --frozen`。
- 以下命令均在仓库根目录执行；`make all` 会重新生成并覆盖对应数据产物。

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
make install                  # 等价于 python -m pip install -e ".[dev]"
```

LightGBM 为可选依赖；不安装时会显式降级为 sklearn HistGB，并在 `reports/metrics/metrics_churn.json` 的 `backend` 字段留痕。主模型仍按预设规则在候选模型中选择。

```bash
# 可选：安装 LightGBM
python -m pip install -e ".[lgbm]"

# 仅当 macOS 上 LightGBM 报 libomp 缺失时执行
python scripts/fix_lightgbm_dylib.py
```

### 2. 一键运行全链路

```bash
make all
# 等价于：python -m retailinsight.cli run --stage all --scale 0.3
```

默认以 `scale=0.3`、`seed=42` 运行 15 个离线 stage；当前开发基线下约需 2.5 分钟。交互式 `dashboard` 不包含在 `all` 中。

### 3. 启动看板

```bash
make dashboard
# 浏览器访问 http://localhost:8501；Ctrl+C 停止

# 自定义端口
make dashboard PORT=8502
```

看板只读取 `data/marts/` 中的既有产物，不会在页面内重算指标，因此需先完成全链路或准备相应的 mart 文件。

### 4. 验证代码质量

```bash
make test                     # 全量测试 + 覆盖率门禁（≥60%）
make cov                      # 输出覆盖率明细
make lint                     # Ruff 静态检查
```

GitHub Actions 会在干净检出中执行 Ruff 和 pytest；数据产物不入库，因此依赖真实数据的用例在 CI 中会显式跳过。

## 核心结果

以下结果对应当前仓库的 `seed=42`、`scale=0.3` 交付基线。修改生成参数、分析窗口或依赖后端后，应重新运行流水线并以 `reports/metrics/` 中的最新产物为准。

### 数据概览

| 维度 | 规模 |
| --- | --- |
| 会员 | 36,000（注册口径），其中 17,937 人有重复购买 |
| 门店 / SKU / 品类 | 15 家 / 5,000 / 60 |
| 交易 / 明细 | 315,139 → 清洗后 313,571 笔 / 2,174,049 行 |
| 有效分析窗口 | 2020-01 ~ 2022-07，共 31 个月、308,956 笔有效交易 |

### 会员分群与价值

| 指标 | 结果 |
| --- | --- |
| RFM 8 类客群 | 重要价值客户 6,531 人（18.3%）贡献 **42.5% GMV**，人均净消费 2,784.4 元；叠加次大客群后 36.6% 会员贡献 77.8% GMV |
| 风险侧 | 流失风险客户 13,485 人（37.8%），平均 **305 天**未消费，仅贡献 9.8% GMV；模型标记高危会员 5,014 人 |
| 会员漏斗 | 注册→首购 99.0%，首购→复购 71.5%，复购→高频 39.2%；「有复购未达高频」的 15,494 人是最大可运营池 |
| K-Means 聚类 | 4 簇（高价值活跃 / 一般维持 / 低频低额 / 沉睡流失），轮廓系数 **0.4165**（验收线 0.35） |
| CLV 分层 | 4 档，主口径 **BG/NBD + Gamma-Gamma**，预测未来 12 个月期望毛利 |

### 模型与验证

| 指标 | 结果 |
| --- | --- |
| 流失主模型 | **RandomForest AUC 0.830**，较 LR 基线 0.7995 提升 **0.0305**，达到 +0.03 选型门槛 |
| 排序能力 | 标准 KS **0.4936**；Top 20% 名单捕获 **46.77%** 真实流失者，lift 2.34，达到理论上限 2.72 的 86% |
| GBDT 对照 | LightGBM AUC 0.8179，较 LR 提升 0.0184，未达到选型门槛；保留 6 组敏感性实验作为对照证据 |
| CLV 时间外回测 | 91 天：金额 MAE **229.3 vs 270.8**（降低 15.3%），偏差由 +74.4 元改善至 **−1.4 元** |
| 聚类选型 | K-Means 0.4165 / GMM 0.2536（碎群 0.7%）/ DBSCAN 0.0422（噪声 5.2%），由规则化准则选型 |
| 挽留增益仿真 | 高危会员半群发券：模拟挽回率 **12.9%**，uplift **12.2pp**；仅验证 S1 假设区间合理性，不替代真实 A/B |

### 商品与关联

| 指标 | 结果 |
| --- | --- |
| 品类级规则 | **177 条**（lift > 1.5），4 组预埋组合全部回收；最强规则「洗发水 → 护发素」lift **8.30** |
| SKU 级规则 | **48 条**，均为「单品 A → 单品 B」，lift 中位数 46.4 |
| 分门店规则 | **1,092 条**，覆盖全部 15 家门店 |
| 品类集中度 | Top 5 品类贡献 **63.1% GMV**；A 类品类 6/60 |
| 时段特征 | 高峰为 10 / 9 / 11 点，周末订单占比 29.7% |

### 工程基线

| 指标 | 结果 |
| --- | --- |
| 分块流式生成 | 20 万会员 / 1,200 万明细 **5.2 秒**完成，峰值内存约 1.0 GB，落盘 108 MB |
| DuckDB 星型模型 | SQL 版 RFM 与 pandas 版 **35,650 行零差异** |
| 明细分区 | 按月分区，读取最近 3 个月仅扫描全量的 **20.2%** |
| 自动化验证 | **239 个自动化用例 / 覆盖率 77.91%**（238 passed，1 skipped）；看板另有 HTTP 冒烟与版本节点人工执行的真实浏览器 E2E |
| 看板 | NiceGUI（Vue/Quasar）五页应用：左侧导航、独立路由、Plotly 点选下钻、自助明细与暗色主题 |

## 看板预览

以下截图均来自当前前端代码和 `scale=0.3` 数据基线，点击图片可查看原尺寸。

| 客群分析 | 商品洞察 |
| --- | --- |
| [![客群分析页面](docs/images/dashboard_segments.png)](docs/images/dashboard_segments.png) | [![商品洞察页面](docs/images/dashboard_products.png)](docs/images/dashboard_products.png) |
| RFM 8 群汇总、客群筛选、聚类散点与会员画像下钻 | 品类、SKU、分门店三级关联规则与经营明细 |
| **流失预警** | **自助明细** |
| [![流失预警页面](docs/images/dashboard_churn.png)](docs/images/dashboard_churn.png) | [![自助明细页面](docs/images/dashboard_explore.png)](docs/images/dashboard_explore.png) |
| 风险等级切换、概率色阶、SHAP 归因与高危名单导出 | 门店 / 客群 / 月份组合筛选与 CSV 导出 |

## 系统架构

项目采用**单体 Python 批处理流水线 + 只读交互看板**：stage 间通过 Parquet、JSON 和 DuckDB 文件产物通信，无常驻数据库或后端 API。

### Stage 编排

```text
gen → etl → rfm → cluster → rules → rules_sku → rules_store → churn
    → uplift → profile → warehouse → reports → report → cards → segment_compare

dashboard：独立启动，只读 data/marts/，不进入 --stage all
```

- `cluster` 依赖 RFM；`uplift` 依赖流失得分与生成器券响应埋点；`profile` 合并 RFM、流失得分并计算 CLV。
- `warehouse` 构建 DuckDB 星型模型，并断言 SQL / pandas 两种 RFM 实现一致。
- `reports → report → cards → segment_compare` 从 mart 和 metrics 回填数字，避免报告与产物漂移。
- 单阶段可重复执行并覆盖自身产物，但运行前必须确保上游依赖已经存在。

### 技术栈

| 层次 | 主要实现 |
| --- | --- |
| 数据处理 | Python、pandas、NumPy、PyArrow、Parquet |
| 特征与建模 | scikit-learn、LightGBM（可选）、lifetimes、SHAP、mlxtend |
| 存储与验证 | Parquet 分层、DuckDB 星型模型、SQL / pandas 一致性校验 |
| 可视化与交付 | NiceGUI、Plotly、Matplotlib、OpenPyXL、Jupyter Notebook |
| 工程质量 | pytest、pytest-cov、Ruff、GitHub Actions、Makefile |

### 目录结构

```text
RetailInsight/
├── retailinsight/
│   ├── cli.py                 # 统一 CLI 与 stage 顺序编排
│   ├── settings.py            # 路径、随机种子、窗口与成本参数
│   ├── etl/                   # 清洗、质量门禁、增量 ETL、DuckDB 数仓
│   ├── features/              # RFM、行为特征、画像标签（指标口径真相源）
│   ├── models/                # 聚类、流失、CLV、uplift、关联规则
│   ├── reports/               # Excel、决策报告、画像卡片、挽留名单
│   ├── viz/                   # 分析图表
│   ├── dashboard/             # NiceGUI 五页看板与会员下钻
│   └── io/                    # canonical schema 与 Parquet 分区读写
├── scripts/                   # 数据生成、Notebook 构建、压测与环境修复
├── tests/                     # 单元、集成、HTTP 冒烟及回归守卫测试
├── notebooks/                 # 5 个已执行的分析 Notebook
├── data/                      # raw / interim / marts / models（运行产物）
├── reports/                   # 报告、图表、指标、质量报告与挽留名单
└── docs/images/               # README 使用的五页看板截图
```

## 常用操作

### 分阶段运行

```bash
# 查看完整参数
python -m retailinsight.cli run --help

# 重跑单个 stage（需已有上游产物）
python -m retailinsight.cli run --stage churn
python -m retailinsight.cli run --stage report

# 指定数据规模与随机种子
python -m retailinsight.cli run --stage all --scale 0.3 --seed 42

# 分块生成大规模数据
python -m retailinsight.cli run --stage gen --members 200000 --chunk-size 20000

# 流失训练窗口不变时复用已落盘模型工件
python -m retailinsight.cli run --stage churn --reuse-model
```

### 增量 ETL

```bash
python -m retailinsight.cli run --stage etl --since 2022-01
```

仅重跑指定月份及之后的明细分区；与全量结果的一致性由回归测试保证。**执行后还需依次重跑 `rfm` 及其下游 stage**，否则看板和报告仍会读取旧 mart。

### 配置覆盖

关键参数可通过环境变量覆盖，默认值不变；环境变量在进程启动时读取。

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `RETAILINSIGHT_OBS_WINDOW_DAYS` | `270` | 流失特征观察窗天数 |
| `RETAILINSIGHT_LABEL_WINDOW_DAYS` | `90` | 流失标签窗天数 |
| `RETAILINSIGHT_TRAIN_COHORTS` | `3` | 训练 cohort 数 |
| `RETAILINSIGHT_VALID_COHORTS` | `1` | 验证 cohort 数 |
| `RETAILINSIGHT_COST_FALSE_NEGATIVE` | `8.0` | 漏判流失会员的业务成本 |
| `RETAILINSIGHT_COST_FALSE_POSITIVE` | `1.0` | 误触正常会员的业务成本 |
| `RETAILINSIGHT_LOG_LEVEL` | `INFO` | 日志级别，可设为 `DEBUG` |
| `RETAILINSIGHT_MARTS` | `data/marts` | 看板读取的 mart 目录，仅影响看板进程 |

```bash
RETAILINSIGHT_LOG_LEVEL=DEBUG python -m retailinsight.cli run --stage churn
RETAILINSIGHT_MARTS=/path/to/other/marts make dashboard
```

完整参数定义见 [`retailinsight/settings.py`](retailinsight/settings.py)。
CLI 参数与 stage 顺序见 [`retailinsight/cli.py`](retailinsight/cli.py)。

### Notebook 与性能压测

```bash
# 查看已有 Notebook（JupyterLab 需单独安装）
python -m pip install jupyterlab
jupyter lab notebooks/

# 从代码模板重新生成 Notebook 骨架（会覆盖现有 Notebook）
python scripts/build_notebooks.py

# scale=5 压测：逐 stage 记录墙钟耗时、峰值内存与容量边界
python scripts/exp_scale5.py --scale 5
```

## 交付物

| 类型 | 位置 / 内容 |
| --- | --- |
| 决策建议 | [`reports/决策建议报告.md`](reports/决策建议报告.md)：S1~S8，均含量化测算 |
| 会员画像 | [`reports/客群画像.md`](reports/客群画像.md)：8 类客群画像与规则化触达建议 |
| 挽留名单 | `reports/挽留名单_<数据截止日>.csv`：高危会员、触达优先级与券面额 |
| Excel 报表 | `reports/retailinsight_报表_*.xlsx`：6 个 sheet |
| 分析图表 | `reports/figures/`：由流水线生成 13 张离线分析图，不作为看板截图使用 |
| 看板截图 | [`docs/images/`](docs/images/)：五个真实页面的 README 预览图与更新说明 |
| 模型指标 | `reports/metrics/`：churn / cluster / clv / uplift 四份 JSON，含参数与工件追溯信息 |
| 数据质量 | `reports/quality/`：Markdown、JSON、自包含 HTML、增量报告与 history 归档 |
| 分析过程 | `notebooks/`：EDA、RFM、聚类、关联规则、流失预测 5 个 Notebook |
| 性能报告 | [`reports/性能报告.md`](reports/性能报告.md)：scale 5 压测、耗时与容量边界 |
| 模型工件 | `data/models/`：聚类与流失模型；churn 支持窗口匹配后的复用 |

## 数据说明与边界

- **数据来源**：全部由 [`scripts/generate_synthetic.py`](scripts/generate_synthetic.py) 生成，直接产出 canonical 列名，不依赖外部个人信息或第三方数据下载器。
- **可验证埋点**：8 类先验人群、4 组购物篮强关联、5 类脏数据及券响应率先验，用于验证分群、规则、清洗和 uplift 仿真。
- **时间口径**：原始数据覆盖 2010-01-01 ~ 2022-07-31，其中故意注入 1,511 行时间乱序数据并标记剔除；有效分析窗口为 2020-01-01 ~ 2022-07-31。
- **确定性**：`chunk_size=0` 保持历史生成路径；同机可通过固定种子复现，但不承诺跨 NumPy/BLAS 平台的字节级一致性。
- **外推限制**：门店级品类结构差异度实测 0.0502（最高 0.1244），处于真实商超参考区间下沿；客群级品类偏好仍为弱差异，门店建议方向可验证但量级偏保守。
- **业务假设**：CLV 毛利率取 30%，真实应用时需重新估计；所有模型阈值和成本参数也应按真实业务重校准。
- **系统边界**：当前为单机、单用户、只读看板，无鉴权、多租户、写回和跨机调度；增量 ETL 已具备，跨 stage 定时编排未实现。

## 文档导航

| 入口 | 内容 |
| --- | --- |
| [统一 CLI](retailinsight/cli.py) | 16 个 stage 的参数、依赖顺序与执行入口 |
| [全局配置](retailinsight/settings.py) | 数据路径、随机种子、建模窗口与业务成本参数 |
| [指标口径](retailinsight/features/) | RFM、行为特征和画像标签的单一实现 |
| [模型实现](retailinsight/models/) | 聚类、流失、CLV、uplift 与关联规则 |
| [看板实现](retailinsight/dashboard/app.py) | 五个独立路由、筛选下钻、风险色阶与 CSV 导出 |
| [自动化测试](tests/) | 单元、集成、HTTP 冒烟与回归守卫用例 |
| [决策建议报告](reports/决策建议报告.md) | S1~S8 业务建议、量化测算与适用边界 |
| [数据质量报告](reports/quality/数据质量报告.md) | 清洗规则、质量门禁与清洗前后对比 |
| [性能报告](reports/性能报告.md) | 分块生成、逐 stage 压测与容量边界 |

## License

本项目许可证见 [LICENSE](LICENSE)。
