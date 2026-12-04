# P12 · 从一行股票数据读到一张论文表

这是 FINM 32800 小组对 Gu、Kelly 和 Xiu（2020）的复现。把某只股票在月末能观察到的信息记为一行。程序从这行信息预测次月超额收益，再把许多股票、许多月份的预测汇总成表和图。你可以只用文本编辑器顺着本页读。

## 先认三个入口

| 从哪里进 | 接下来读哪个文件 | 这个入口负责什么 |
| --- | --- | --- |
| [dodo.py](dodo.py) | [src/run_gkx.py](src/run_gkx.py) → [gkx/__main__.py](src/gkx/__main__.py) | 老师从仓库根目录启动的 PyDoit 构建。默认跑测试，并生成模拟数据的报告和网站。 |
| [gkx/pipeline/__init__.py](src/gkx/pipeline/__init__.py) | `execute`、`_experiment`、`_years` | 科研命令共用的分派入口。选择数据、年份、模型、参数网格和输出目录。`run` 依次准备、训练、报告。`report` 直接读已完成的预测。 |
| [src/settings.py](src/settings.py) | `START_DATE`、`END_DATE`、`FIRST_OOS_YEAR`、`run_dirs` | 基准样本为 1957-03 至 2016-12，首个样本外年份为 1987。默认 WRDS 用户是 `jiaruifeng`。运行者可配置数据和输出目录。 |

下图的箭头表示任务依赖。默认构建同时要求 `tests` 和 `site`。报告产出后，编译 PDF 和检查统计结果是两项独立任务，网站依赖两者成功。

```mermaid
flowchart TD
  D["dodo.py · 默认目标"]
  U["tests · pytest"]
  A["config · 创建目录"]
  B["prepare · 面板快照"]
  C["train · 年度预测"]
  R["report · 统计与展品"]
  P["pdf · 编译 LaTeX"]
  V["audit · 核验容差"]
  S["site · ChartBook 网站"]
  D --> U
  D --> A
  A --> B
  B --> C
  C --> R
  R --> P
  R --> V
  P --> S
  V --> S
```

## 跟着 1987 年的预测读源码

| 顺序 | 打开文件与函数 | 输入 → 操作 → 磁盘产物 |
| --- | --- | --- |
| 1 · 取数 | [data.py](src/gkx/data.py) 的 `prepare_data`、`_real_batches`、`_RawCache` | `debug` 用固定种子生成小面板。`real` 读取 CRSP、Compustat、CCM 链接、Goyal 宏观数据、French 因子等授权或公开输入。缺少的输入按代码配置获取；已缓存的 WRDS 查询按 SQL 指纹和年份复用。 |
| 2 · 构造特征 | [accounting.py](src/gkx/accounting.py)、[market_features.py](src/gkx/market_features.py)、[features.py](src/gkx/features.py) | 会计数据按披露时点和有效证券链接对齐；日、周、月交易历史给出市场特征。先统计可得覆盖率，再做月内截面排序和缺失填补。写出 `panel.parquet`、`monthly.parquet`、`coverage.parquet`、`manifest.json`。 |
| 3 · 切分窗口 | [pipeline/annual.py](src/gkx/pipeline/annual.py) 的 `run_annual_jobs` → [training.py](src/gkx/training.py) 的 `split`、`Design.matrix` | 按收益实现月切分。1987 年这一折使用 1957–1974 做训练，1975–1986 做验证，1987 做样本外预测。下一折的训练终点和 12 年验证窗各向前推进一年。生成 94 个特征、94×8 个交互项以及训练中出现的行业虚拟变量。 |
| 4 · 拟合和选择 | [models.py](src/gkx/models.py) 的 `model_grid`、`fit_best`、`train_network` | 对 OLS、OLS-3、PLS、PCR、ENet、GLM、RF、GBRT、NN1–NN5，用训练窗拟合，用验证窗 MSE 选择候选。所选参数、验证分数和 NN 训练历史写进每个模型的 `fit.json`。 |
| 5 · 预测和消融 | [training.py](src/gkx/training.py) 的 `model_artifacts` → [pipeline/annual.py](src/gkx/pipeline/annual.py) | 每个模型预测 1987 的股票收益，写入 `predictions.csv`；适用模型在训练窗把特征组置零，写入 `importance.csv`。同目录保存 `checkpoint.pkl`，该年所有模型齐全后才发布 `complete.json`。 |
| 6 · 跨年汇总 | [pipeline/report.py](src/gkx/pipeline/report.py) 的 `build_report`、`_write_forecast_scores` | 读取所选年份的完成标记、预测和重要性，将预测与快照中的实际收益和形成市值匹配。产生 `model_summary.csv` 和 `forecast_periods.csv`。完整 13 模型继续生成下面所有展品。 |
| 7 · 编译和发布 | [validation.py](src/gkx/validation.py)、[publication/__init__.py](src/gkx/publication/__init__.py)、[publication/site.py](src/gkx/publication/site.py) | 写出 `validation.csv`、报告、Notebook 和展品索引；PyDoit 再调用 `pdflatex` 编译课程 PDF，执行审计，并用 ChartBook 发布列入清单的聚合文件。 |

模拟样本默认只演示 2003 年这个预测年，验证窗为一年。真实数据始终按上表的 12 年验证窗运行。实际配置应分别看 `--data debug|real` 和 `--profile midway|strict`。后者控制网格与集成规模，在哪台机器执行由调用入口决定。

## 每张表和图共用什么

```mermaid
flowchart TD
  Y["年度模型产物"]
  F["predictions.csv · 个股预测"]
  I["importance.csv · 分组损失变化"]
  M["快照 · 实际收益、市值、市场因子"]
  Q["个股预测误差"]
  H["固定分组组合"]
  K["预测排序组合与换手"]
  T["表 1、3"]
  B["表 5"]
  Z["表 7、8；图 9；交易成本"]
  V["表 4；图 4、5"]
  Y --> F
  Y --> I
  F --> Q
  M --> Q
  F --> H
  M --> H
  F --> K
  M --> K
  Q --> T
  H --> B
  K --> Z
  I --> V
```

| 展品 | 从哪里看计算 | 论文数值对应的文件 |
| --- | --- | --- |
| 表 1 · 个股预测 | [tables/__init__.py](src/gkx/tables/__init__.py) 的 `accuracy`：比较全样本、市值最大和最小各 1,000 只股票的样本外 R²，零预测为基准。 | `table_01.csv` |
| 表 3 · 两模型的预测误差 | 同一文件的 `comparison`：按月计算截面损失差，再做 Diebold–Mariano 检验。 | `table_03.csv` |
| 表 4 · 宏观变量重要性 | 同一文件的 `macro_importance`：用训练窗消融统计衡量八组宏观交互项的相对贡献。 | `table_04.csv` |
| 表 5 · 固定组合预测 | [portfolios.py](src/gkx/portfolios.py) 的 `fixed_portfolio_returns` 先计算组合实际收益和预测，`fixed_accuracy` 给出 30 个固定组合的样本外 R²。 | `fixed_portfolio_monthly.csv` → `table_05.csv` |
| 表 7、8 · 预测排序组合 | [portfolios.py](src/gkx/portfolios.py) 的 `decile_returns` 每月分十组，并跟踪漂移后的权重和换手。`performance` 写市值加权十组表现，`risk_analysis` 写多空回撤、换手和因子风险统计。 | `table_07.csv`、`table_08.csv` |
| 图 4、5 · 股票特征重要性 | [figures/importance.py](src/gkx/figures/importance.py) 分别计算跨年平均损失变化、以及先年内排名再跨年平均的特征排名。 | `figure_04.csv`、`figure_05.csv` |
| 图 9 · 累计收益 | [figures/returns.py](src/gkx/figures/returns.py) 的 `cumulative_paths` 汇总预测分组的多头和空头腿、市场比较序列和衰退区间。 | `figure_09.csv` |
| 覆盖率、交易成本 | [figures/coverage.py](src/gkx/figures/coverage.py) 从填补前覆盖率汇总；[costs.py](src/gkx/costs.py) 复用预测组合的交易量，比较 0、5、10、25、50 bp 情景。 | `table_coverage.csv`、`figure_coverage.csv`、`cost_monthly.csv`、`cost_summary.csv` 等 |

[tables/layout.py](src/gkx/tables/layout.py) 把表格统计量排成论文版式。[figures/__init__.py](src/gkx/figures/__init__.py) 调用各图并导出 PNG 和 PDF，[figures/style.py](src/gkx/figures/style.py) 定义共享字体、画布和标签。统计量和图片同名，便于回查某个单元格或图中的某条线。[tests/test_research.py](tests/test_research.py) 中可以直接阅读日期边界、图表尺寸和标签的已有断言。

## 在哪个目录看到结果

| 目录（相对项目或实验根目录） | 该目录的作用 |
| --- | --- |
| `_data/inputs/`、`_data/inputs/wrds/` | 真实原始输入和查询缓存。模拟分支不需要 WRDS。 |
| `_data/<debug或real>/<起月>_<止月>_<指纹>/` | 可以被多个模型及计算预算共用的快照。快照记录数据、覆盖率和来源清单。 |
| `_output/<数据>/<预算>/years/<预测年>/<模型>/` | 每个模型自己的参数、权重、预测和消融数据。`complete.json` 位于上一级年份目录。自定义模型集合、网格或种子另建 `spec-…/`。 |
| `_output/<数据>/<预算>/exhibits/` | 全模型、全预测期的基准展品；子年份报告写在 `periods/…/exhibits/`，自定义成本网格使用单独的 `cost_scenarios/…/`。只选部分模型时会写预测摘要和清单。 |
| `_output/report.pdf`、`docs/results/index.html` | 默认模拟课程构建的最终 PDF 与展品页面。其他数据或预算组合在自己的运行目录下生成 `report.pdf`、`site/`。 |

## 想改某一块时打开哪里

| 想理解或调整 | 文件 | 作用和边界 |
| --- | --- | --- |
| Slurm 与本地调用的关系 | [scripts/midway.sbatch](scripts/midway.sbatch)、[model_tasks.py](src/gkx/pipeline/model_tasks.py) | 数组下标对应本次清单中的一行预测年和模型。各任务独立读取快照并保存结果。重提时只调度缺项。报告在汇齐匹配的模型结果后发布年度目录与展品。 |
| 已有权重和断点 | [pipeline/artifacts.py](src/gkx/pipeline/artifacts.py)、[pipeline/annual.py](src/gkx/pipeline/annual.py) | 临时目录、原子替换和年度锁保护写入；`replay` 从已匹配的 checkpoint 重新计算预测及消融，`report` 从年度 CSV 直接汇总。六个参与指纹计算的科学模块沿用原路径和源内容。 |
| 浏览器实验终端 | [terminal/__init__.py](src/gkx/terminal/__init__.py)、[terminal/jobs.py](src/gkx/terminal/jobs.py)、[terminal/index.html](src/gkx/terminal/index.html) | `serve` 提供本机 HTTP 接口。页面提交参数，后端启动同一研究 CLI、记录状态，并从允许的目录展示文件。这与正在阅读的静态源码指南是两个入口。 |
| 课程报告、数据导览和网站 | [publication/manuscript.py](src/gkx/publication/manuscript.py)、[publication/notebook.py](src/gkx/publication/notebook.py)、[publication/site.py](src/gkx/publication/site.py) | 分别填充 [LaTeX 模板](reports/replication.tex)、生成带计算输出的 Notebook、根据 [ChartBook 清单](chartbook.toml) 组装网站。[CI 配置](.github/workflows/python_tests.yml) 使用默认 PyDoit 入口。 |
| 时间更新和交易成本扩展 | [settings.py](src/settings.py)、[costs.py](src/gkx/costs.py) | 核实共同覆盖月份后在代码中更新截止日，2017 年起进入更新期。交易成本使用同一组毛收益与交易量，无需重新估计模型。 |
| 模板、测试和旧路径 | [模板配置入口](examples/chartbook/course_config.py)、[pytest 配置](pyproject.toml)、[test_accounting.py](tests/test_accounting.py)、[test_costs.py](tests/test_costs.py) | 原课程示例脚本位于 `examples/chartbook/`，和 GKX 科研代码分开。旧的 `gkx.course_site`、`gkx.table_layout` 导入仍可使用。 |

## 用一台 RTX PRO 6000 估工期

以一个年份一个进程、真实数据、默认网格及 1987–2016 的 30 次预测为例。下面的数量由 [模型定义](src/gkx/models.py) 和 [年度训练](src/gkx/training.py) 得出。网格比较共享中间计算，候选数量不能直接当成完整重训次数。

| 训练工作 | midway 全期 | strict 全期 |
| --- | --- | --- |
| GBRT 实际逐棵训练 | 30 × 2 条路径 × 250 = 15,000 棵 | 30 × 4 条路径 × 1,000 = 120,000 棵 |
| 随机森林实际逐棵训练 | 30 × 4 组 × 100 = 12,000 棵 | 30 × 54 组 × 300 = 486,000 棵 |
| NN1–NN5 独立成员训练 | 30 × 5 层深配置 × 2 个候选 × 2 个种子 = 600 次 | 30 × 5 层深配置 × 10 个候选 × 10 个种子 = 15,000 次 |

若所有年份加权平均每棵 GBRT 树训练耗时 1 分钟，则仅 GBRT 拟合就要 10.4 或 83.3 天；若为 3 分钟，则为 31.3 或 250 天。这个假设便于估量成本，实际单树耗时、WRDS 下载、样本行数、CPU 型号和磁盘速度都未在目标机器上测量。验证和变量消融还会增加耗时。RF 当前设置 `n_jobs=1`，GBRT 使用经典 sklearn boosting。CUDA 加速每个神经网络成员的拟合，保存后的 NN 预测和消融走 NumPy。

主存可以从矩阵形状估计。若晚期某折有 300 万条训练记录、920 列，以十进制 GB 计，float32 的训练矩阵约 11.0 GB，GLM 的四项样条基约 44.2 GB。两者在 GLM 拟合时并存，另外还要放验证矩阵、面板、临时数组和操作系统。110 GB 主存应先按一次一个年份规划。

GPU 作业还需要显式选择 CUDA。仓库默认设备是 CPU。`torch==2.5.1` 锁定版本早于 PyTorch 官方为 Blackwell 发布的 CUDA 12.8 预编译支持。若在该卡上实测，需要先具备经过验证的兼容驱动和 CUDA 版 PyTorch。 [PyTorch 官方说明](https://pytorch.org/blog/pytorch-2-7/)

课程评分要求从干净仓库用 PyDoit 复现、单独组织清洗与分析、自动生成论文统计量，并发布 ChartBook 和数据导览。仓库入口和数据日期按此组织。 [FINM 32800 评分细则](https://finm-32800.github.io/FinalProject/final_project_rubric.html)
