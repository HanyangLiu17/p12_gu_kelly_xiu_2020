# 在 Midway 更新和运行 GKX

默认使用你的 `model-year-v1/repo` 工作树、`midway` 网格、13 个模型、随机种子 32800 和 CPU。每个 Slurm 训练作业负责一个预测年份的一个模型。第一次启动时，程序冻结芝加哥当天的日期、科学代码和运行脚本。集群给作业分配资源后才开始计时。

## 1　从 Git 工作树查看已有结果

在 Midway 登录节点进入含有本指南的仓库工作树，然后在 Bash 运行以下命令。若原工作树正在给 Slurm 作业使用，可以在另一目录克隆同一分支来运行这些工具。

```bash
export GKX_ROOT="/project/finm32800/$USER/p12-gkx"
export GKX_RUN="$GKX_ROOT/latest-run"
KIT="$(git rev-parse --show-toplevel)/scripts/midway_latest/gkx.sh"
bash "$KIT" audit
bash "$KIT" result 1990 RF
```

`audit` 读取队列并检查旧实验、`model-year-v1` 和新实验的输出。它核对年份、模型名和四个非空文件，在每个实验内将同一个模型的单模型目录与年度汇总去重。`result` 显示验证过的目录、训练/验证/测试日期、选中的超参数和前三行预测。日志中的 `fitting` 或一个 `.lock` 文件只说明这一阶段启动过。

## 2　初始化并启动

```bash
export WRDS_USER=jiaruifeng
export GKX_PYTHON="$HOME/envs/gkx-p12/bin/python"
bash "$KIT" init
bash "$KIT" limits
bash "$KIT" start
bash "$KIT" attach
```

按 tmux 窗口的提示输入 WRDS 密码并批准 WRDS Duo。也可用你自己的、权限为 600 的 libpq passfile，启动前导出 `PGPASSFILE` 指向它。计算节点只读离线数据。若已完成全部传输，再次启动会跳过认证阶段。用 **Ctrl+B**，松开，再按 **D** 脱离 tmux。记下 `start` 打印的登录节点。关闭 SSH 后可在任一登录节点查看共享文件上的状态，重新附着到原来的 tmux 需要连回它所在的节点。

`init` 会复制 Midway 工作树中实际使用的源码、报告模板和资产，保留未提交的研究代码修改，并在 `code/source.json` 写下 HEAD、工作树状态和逐文件 SHA-256。找不到含 `model_tasks.py` 的工作树时，才使用仓库分支的已验证提交 `e2b1978d48ac1859ccf79903b5a8a407761dc6a6`。如果工作树在其他目录，可在首次初始化前导出 `GKX_REPO=/绝对路径/repo`。该目录须支持单模型任务。运行状态和数据直接存到 `$GKX_RUN`。旧目录、旧作业和 GitHub 分支由你独立管理。对 Python 工作环境的要求与原项目一致，包含 psycopg 3、PyArrow、openpyxl、PyTorch、scikit-learn、pypdf 和 filelock。已附 2016–2026 的 NYSE 月末交易日；在 2027 年及以后拓展到该区间以外时，环境还需项目声明的 pandas-market-calendars。

## 3　这次能更新到哪个月

2026-12-07 读取公开数据得到下表。逐序列日期和原文件哈希见 `public-coverage-2026-12-07.csv`。运行时重新从作者主页定位 Goyal 工作簿，读取 French 的三个 ZIP 和 FRED 的两个文件，并用 WRDS 账号读取 CRSP、CCM 和 Compustat。代码按读到的数值判断截止月，日期字段只用于限制可用窗口。

| 数据 | 本次检查或规则 | 在程序中的用途 |
|---|---|---|
| Goyal 八个宏观量 | 全部到 2025-12。DP、EP、BM、NTIS、TBL、TMS、DFY、SVAR 逐列验证 | 形成月 t 的信号预测 t+1；2025-12 支持尝试 2026-01 |
| French FF3、FF5、Momentum | 下载的三个文件到 2026-09 | 目标月 RF 用于超额收益；FF5 和 MOM 用于因子比较 |
| Goyal S&P 500 收益 `crsp_spvw` | 到 2025-12 | 与同月组合比较，完整图表上限为 2025-12 |
| CPIAUCNS 与 USREC | 实读分别到 2026-10、2026-11 | CPI 用于财年所在月的组织资本平减；USREC 用于报告的衰退区间 |
| CRSP 月收益、日股票和 EW 指数 | 取账号收到的实际覆盖。要求目标月有上市股票收益、形成月已收盘，近期股票与 EW 交易日吻合 | 以一条完整的 EW 指数为准；不会把不同指数拼接成一条 |
| Compustat 年度、季度和 CCM | 逐个股票匹配有效 CCM 链接。年报延后 6 个月，季报延后 4 个月并尊重更迟的 RDQ；有效窗口分别到财期后 18 和 10 个月 | 宏观和收益缺失月不会被向前填充。个股特征沿用项目的截面处理，报告有原始覆盖率 |

过去完整月份以芝加哥的日历月为界。程序记录每个目标月的缺失项，遇到历史区间中断会给出错误，防止把中间缺口当成正常的样本结束。课程原样本要求连续覆盖到 2016-12。跨来源数据按本次实际获取的修订版本计算；历史回溯可能受到供应商补录和修订影响。原始 COPY 的观测截止日、提取时间、SQL 和 SHA-256 都有记录。

默认重新提取历史至冻结日的可读数据，以纳入历史修订；同一运行内每完成一个源表年份就落盘，重连后从缺失分片继续。原始数据的终点可以晚于训练终点。所有特征、收益和基准共用一个新版本目录。以后要更新新版，给 `GKX_RUN` 一个新目录名再执行 `init` 和 `start`。同一个目录的 as-of 保持固定。

运行时能够查看实际裁决的文件包括：

```bash
cat "$GKX_RUN/coverage.json"
tail -n 14 "$GKX_RUN/coverage-months.csv"
ls "$GKX_RUN/_data/inputs"
```

## 4　调度、提速与恢复

| 阶段 | 提交与恢复方式 |
|---|---|
| 数据准备 | 公网和 WRDS 传输在登录节点的 tmux 中顺序执行。转换、哈希核验、特征计算和新旧面板比较在 Slurm 节点。已验证实现将每年的原始特征行单独存为临时检查点 |
| 已有模型 | 首先验证旧目录与其原始快照的科学配置签名，再比对从 1957 年开始、直到该预测年末的面板内容、字段类型、行顺序及该年的预测键。相同的结果复制到新快照并留下旧签名。历史第一次产生差异的年份及其后重新拟合。可查看 `reuse.json` |
| 模型任务 | 年份首尾交错，兼顾早期交付和后期较大的训练集。每个任务只读截至该预测年的面板，沿用模型自己的训练期、验证期、网格和种子。单模型发布后即可使用 `result` 查看 |
| 慢模型 | RF 使用工作树中的并行设置，线程数受 Slurm 分配约束。已验证的 GBRT 实现每 5 棵树保存一次，每组超参数结束时也保存。ENet、GLM、RF、NN 缓存已完成的候选，全部模型缓存已选拟合。变量重要性计算会保存累计进度 |
| 调度器 | 每分钟批量查询自己的队列和已离队作业，默认每轮最多发 12 个新申请。按分区节点规格、用户可见的 QoS、积压情况选择申请，并运行 `sbatch --test-only`。事务先记提交意图，再保存 Slurm 作业号，重启时用唯一作业名对账。Slurm 决定最终并发量 |
| 资源不足 | OOM 请求更多内存，超时尝试更长时限或续算检查点；节点失效和抢占可自动重试。一般代码异常、显式取消或连续无进展会显示 `BLOCKED`。其余独立任务继续。单个 NN 候选/集成、单次 GLM 拟合和一个 5 树批次仍需能放进一次获准的分配 |
| 报告 | 所有已覆盖的预测年份 × 13 个模型验证后，汇总整年目录并汇编报告。最新不完整年度只计实际有标签的月份。全样本预测评分包含这些月份；带 S&P 等对照的图表按更早的报告截止月截取 |

RCC 列出的常规 caslake 时限为 36 小时，beagle3-bigmem 为 48 小时。beagle3-long 的常规时限为 96 小时，脚本只在已经超时、该分区实际可见且申请通过预检时才尝试。初始资源为 RF 12 核/112 GiB、GLM 8 核/120 GiB、GBRT 2 核/112 GiB、NN 8 核/96 GiB。用较多 CPU 的 RF 与主要串行构树的 GBRT 分开申请。可在 `$GKX_RUN/policy.json` 修改每类作业、分区、每轮提交量以及在途总数。每类的三个数为 CPU 核、GiB 和初始小时数。`inflight=0` 表示按分区预算填充；程序读取可见的用户和 account 提交上限；只有运行上限可读时，窗口至少覆盖该上限。两项都读不到时，每分区预排最多 64 个，包括自己的其他作业。登录节点的空闲核、组存储剩余容量和个人作业配额是不同的量。只用当前身份和配置的 `finm32800` account。

```bash
# 读共享进度，或者每 30 秒刷新
bash "$KIT" status
bash "$KIT" watch

# 跟踪一个已提交任务的末尾，Ctrl+C 结束查看
bash "$KIT" log prepare
bash "$KIT" log 2026/GBRT
bash "$KIT" result 1990 RF

# 整个控制器日志
tail -n 35 "$GKX_RUN/logs/controller.log"
```

`PD/PENDING` 表示 Slurm 已收单，`R/RUNNING` 表示正在计算。状态按“一年 × 一个模型”计数。月份不同的最后一个年度在 `coverage.json` 中标明。`ledger.json` 逐次记录年月任务键、Slurm ID、分区、核、内存、时限和终止原因。认证或下载失败时先查看日志，用 `resume` 续跑并进入 tmux。登录节点重启后，在任一登录节点设置相同的 `GKX_ROOT`、`GKX_RUN`，执行 `resume` 即可重新对账；已提交的 Slurm 任务独立于 tmux。

```bash
bash "$KIT" resume
bash "$KIT" attach
```

确定性错误可从对应作业日志定位。修复环境或调整 `policy.json` 后，在控制器已退出时执行：

```bash
bash "$KIT" retry 2026/GLM
bash "$KIT" resume
```

`retry all` 只重开已阻断任务；作业号不明的提交保留待核。对长时间显示 `UNKNOWN` 的任务，使用 `ledger.json` 中的唯一 token 查 `squeue -u "$USER" -n TOKEN` 和 `sacct -X -u "$USER" --name TOKEN -S YYYY-MM-DD`。作业号已知而仍查不到终态时，等记账服务恢复或联系 RCC；作业号未知时，只对确认从未被接收的具体任务执行 `retry YEAR/MODEL`。被明确取消的任务保留其取消状态，等待你决定。修改研究代码或数据来源需另开新运行目录，以便区分结果版本。

## 5　领取结果

```bash
cat "$GKX_RUN/finished.json"
head "$GKX_RUN/scores-all.csv"
tail "$GKX_RUN/scores-monthly.csv"
EXHIBITS=$("$GKX_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["exhibits"])' "$GKX_RUN/finished.json")
ls "$EXHIBITS"
head "$EXHIBITS/model_summary.csv"
```

`scores-all.csv` 的零预测基准样本外 R² 先将所有已评分股票月的误差平方相加，再计算 `100 × (1 − 总误差平方和 / 总实际超额收益平方和)`。`scores-monthly.csv` 另列每个模型每月的有效样本数。完整图表、年度范围、核验结果、模型汇总见 `report-through-YYYY-MM/exhibits`。查看 `validation.csv` 的论文复现偏差字段；报告生成成功与数值进入论文容忍区间是两项独立检查。返回 Windows 后，例如下载评分：

```powershell
scp "jerryfeng@midway3.rcc.uchicago.edu:/project/finm32800/jerryfeng/p12-gkx/latest-run/scores-all.csv" "$HOME/Downloads/"
```

## 本地验证和来源

如需复核测试，设置 `GKX_REPO` 指向项目的年 × 模型工作树，用项目 Python 执行 `python -m pytest -q tests`。`python tests/science_smoke.py /一个新的空目录` 会用仓库的合成样本运行 13 个独立模型并验证半年度报告。测试不会登录 WRDS，也不会提交到实际集群。

数据来源包括 [Goyal 主页](https://sites.google.com/view/agoyal145/)、[French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)、[FRED CPIAUCNS](https://fred.stlouisfed.org/series/CPIAUCNS)、[FRED USREC](https://fred.stlouisfed.org/series/USREC) 和 [WRDS CRSP](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/center-for-research-in-security-prices-crsp/)。计算资源参考 [RCC 分区与 QoS](https://docs.rcc.uchicago.edu/slurm/partitions/) 和 [Slurm sbatch](https://slurm.schedmd.com/sbatch.html)。科学代码来自 [项目的年 × 模型分支](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/tree/jiarui/gkx-replication-v3)。
