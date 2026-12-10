# FinRisk · 互联网信贷智能风险定价系统

> 《从信用风险识别到风险定价 —— 基于可解释机器学习的互联网信贷实证研究》
> 互联网金融课程报告 · 计算机 + 金融交叉实证项目

本项目以 LendingClub 公开贷款数据（accepted_2007_to_2018Q4，2,260,701 笔 × 151 字段）为基础，
完成从**数据审计 → 违约标签与防泄漏 → 金融计量 → 机器学习 → 可解释性 → 概率校准 → 信用风险量化 →
贷款风险定价 → 审批与收益模拟 → 交互系统与部署**的完整实证研究链条。

所有指标、图表、系数与系统结果均由本项目代码真实运行生成，未使用任何虚构或随机数据。
汇总结果见 [`report/研究结果汇总.md`](report/研究结果汇总.md)，课程 PPT 见 `report/FinRisk_课程汇报.pptx`。

## 主要结果一览

| 环节 | 结果 |
| --- | --- |
| 建模样本 | 575,754 笔（违约率 14.66%），训练/验证/测试 = 403,028 / 115,151 / 57,575 |
| Logit（E02） | McFadden R² = 0.0549，测试集 AUC 0.659；FICO、DTI、贷款收入比、期限与用途均显著 |
| 四模型对照（E03） | XGBoost 在验证集选择子集 AUC 0.674 最优；测试集（校准后）AUC **0.680**、KS **0.259**、Brier **0.1176** |
| 概率校准 | Platt Scaling 最优（验证集 Brier 0.1229，测试集 0.1176） |
| 特征消融（E04） | 移除历史信用信息 AUC −39.7‰、偿债能力 −17.6‰、基本信息 −12.8‰；加入平台评级 +21.4‰ |
| SHAP（E05） | FICO 贡献 16.0%，其后为 6 个月信用查询 7.5%、贷款/收入 7.2%；前五特征合计 42.5% |
| 风险量化（E06） | 平均 PD 14.75%，LGD 53.72%，EL/EAD **7.37%**；模拟利率均值 8.92% vs 历史 11.24%（相关 0.574） |
| 审批模拟（E07） | 相同 60% 通过率下，机器学习筛选收益率 **8.44%**、违约率 9.27%，随机筛选 7.72% / 14.47% |

**核心结论**：梯度提升在风险排序上优于 Logit，但提升幅度有限（测试 AUC +21‰）；概率校准是让 PD 可直接用于
EL 与定价的关键步骤；在相同通过率下模型筛选确实降低违约率并提高单位资金收益率，但属于对历史已放款贷款的
反事实模拟，不能等同于平台真实利润。


---

## 1. 研究问题

1. 哪些金融因素真正驱动贷款违约？（信息不对称、逆向选择、偿债能力）
2. 机器学习能否提升信用风险识别能力？相对于 Logit 提升多少？
3. 如何解释模型的风险判断？SHAP 与计量结论是否一致？
4. 如何把违约概率 PD 转化为预期损失、贷款利率与审批决策？

---

## 2. 目录结构

```text
FinRisk/
├── data/
│   ├── raw/accepted_2007_to_2018Q4.csv      # 原始数据（只读，不修改）
│   └── processed/                           # loans.parquet / loan_outcomes.parquet / lgd_reference.json
├── configs/                                 # data.yaml / training.yaml / pricing.yaml
├── src/
│   ├── data/            # 数据审计、字段字典、数据集构建
│   ├── features/        # 特征规范、预处理 Pipeline、推理特征构造、数据访问
│   ├── machine_learning/# 模型库、搜索、指标、概率校准
│   ├── explainability/  # 精确 TreeSHAP 计算与聚合
│   ├── finance/         # 预期损失、单期/分期现金流定价
│   └── utils/           # 配置、IO、绘图风格
├── experiments/
│   ├── E01_eda/  E02_econometrics/  E03_model_comparison/
│   ├── E04_ablation/  E05_shap/  E06_risk_pricing/  E07_profit_simulation/
├── models/
│   ├── candidates/      # 四模型最优 Pipeline（训练产物）
│   └── production/      # model.joblib + calibrator.joblib + metadata.json
├── results/
│   ├── audit/           # 审计报告、字段清单、缺失率
│   ├── figures/         # 全部统计图（PNG）
│   ├── tables/          # 全部统计表（CSV）
│   ├── metrics/         # 指标 JSON、预测结果 parquet
│   └── logs/            # 训练与实验日志
├── backend/             # FastAPI 服务（单业务接口 + 静态前端）
├── frontend/            # Vue 3 + Vite 单页面
├── report/              # 结果汇总、PPT 生成脚本、PPTX、系统截图
├── tests/               # 定价数学、特征工程、API、产出一致性测试
├── Dockerfile  docker-compose.yaml  .dockerignore
├── requirements.txt          # 研究环境（含 statsmodels / matplotlib / python-pptx）
├── requirements-runtime.txt  # 运行时依赖（镜像使用）
└── scripts/             # 统一实验流水线、前端选项导出
```

---

## 3. 数据与违约标签

| 项目 | 说明 |
| --- | --- |
| 原始文件 | `data/raw/accepted_2007_to_2018Q4.csv`（1.56 GB，只读） |
| 总样本 | 2,260,701 笔，151 字段 |
| 正样本（违约） | `Charged Off`、`Default`、`Does not meet the credit policy. Status:Charged Off` |
| 负样本（正常） | `Fully Paid`、`Does not meet the credit policy. Status:Fully Paid` |
| 剔除样本 | `Current`、`In Grace Period`、`Late (16-30 days)`、`Late (31-120 days)` —— 结果未明，不能当作正常还款 |
| 观察期 | `放款月 + 期限 + 3 个月 ≤ 2018-12-31`（数据快照 2018Q4） |
| 建模样本 | 575,754 笔，违约率 14.66% |

**为什么剔除 Current/Late**：这些贷款尚未产生最终还款结果，若按正常还款处理会系统性低估违约率；
本项目只使用“全生命周期结果已知”的样本，并明确记录由此产生的**已结清选择偏差**。

36 期与 60 期的违约概率时间口径不同。本项目标签是**全生命周期违约**，在定价阶段通过
`h = 1 − (1 − PD)^(1/T)` 折算为月度违约风险率，不把全生命周期 PD 当作一年期 PD。

---

## 4. 数据泄漏控制

**时间回测限制：** 数据按放款时间排序，但使用了截至 2018-12-31 才观察到的最终状态。训练贷款的结果未必在验证或测试贷款发放时已知，因此本项目是回顾性时间切分评估，不能视为严格历史时点回测。Fully Paid 可能包含提前还款；被排除的是尚未观察到明确最终状态的贷款。

- **一律排除**：`int_rate`、`installment`、`grade`、`sub_grade`（平台已有定价/评级结果）、
  `total_pymnt`、`total_rec_*`、`recoveries`、`collection_recovery_fee`、`out_prncp*`、`last_pymnt_*`、
  `next_pymnt_d`、`last_fico_range_*`、`funded_amnt`、hardship/settlement 全字段。
- **平台评级仅作扩展对照**：E04 中作为 E 组实验，部署模型不使用。
- **时间不可得字段排除**：`tot_cur_bal`、`bc_util`、`mort_acc` 等 13 个字段在 2012 年前 100% 缺失，
  入模会让“缺失指示”变成放款年份代理，导致训练/验证分布漂移。
- 每个字段的保留决定与原因见 `results/audit/field_disposition.csv`（151 行全覆盖）。
- 预处理参数（中位数、缩尾分位点、One-Hot 词表）只在训练集拟合，随模型一起持久化。

---

## 5. 数据划分

按放款日期（`issue_date`）排序后顺序切分 **70% / 20% / 10%**，用过去预测未来：

| 划分 | 样本量 | 违约率 | 放款时间 |
| --- | ---: | ---: | --- |
| 训练集 | 403,028 | 14.56% | 2007-06 – 2015-01 |
| 验证集 | 115,151 | 15.13% | 2015-01 – 2015-07 |
| 测试集 | 57,575 | 14.51% | 2015-07 – 2015-09 |

验证集内部再随机分为 **select 50% / calibrate 25% / evaluate 25%**：分别用于超参数选择、
概率校准器拟合、校准方式比较与模型对照报告。**测试集不参与任何选择与拟合**。

> 局限：由于严格的到期要求，60 期贷款最晚只能到 2013-09，全部落入训练期；因此验证/测试集仅含 36 期贷款，
> 60 期 PD 属于训练期识别结果的外推，已在报告与系统中标注。

---

## 6. 实验清单

| 编号 | 实验 | 入口 | 主要产出 |
| --- | --- | --- | --- |
| E00 | 数据审计 | `python -m src.data.audit` | `results/audit/` |
| — | 数据集与划分 | `python -m src.data.build_dataset` | `data/processed/` |
| E01 | 描述性统计 | `python -m scripts.run_pipeline --stages e01` | `F02_*.png`、`T03*.csv` |
| E02 | Logit 计量分析 | `--stages e02` | `T05*.csv`、`F04_*.png`、`E02_logit.json` |
| E03 | 四模型对照 + 校准 | `--stages e03` | `models/production/`、`T04*.csv`、`F03_*.png` |
| E04 | 特征分组消融 | `--stages e04` | `T06_*.csv`、`F05_*.png` |
| E05 | SHAP 解释 | `--stages e05` | `T07*.csv`、`F06_*.png` |
| E06 | 校准/风险量化/定价 | `--stages e06` | `T08*.csv`、`F07_*.png` |
| E07 | 审批策略与收益模拟 | `--stages e07` | `T09*.csv`、`F08_*.png` |
| — | 结果汇总 + PPT | `python -m report.build_summary`、`python -m report.build_ppt` | `report/` |

统一流水线支持断点续跑：已存在产出的阶段会被跳过，`--force` 强制重跑。

```powershell
# 首次完整运行（本机 CPU 实测约 2–2.5 小时，其中 E03 四模型训练约 115 分钟）
python -m scripts.run_pipeline --stages audit dataset
python -m scripts.run_pipeline --from e01 --to e07
python -m scripts.run_pipeline --stages ppt

# 查看各阶段完成状态
python -m scripts.run_pipeline --list
```

---

## 7. 本地运行

### 7.1 研究环境

```powershell
pip install -r requirements.txt
python -m scripts.run_pipeline --list
pytest -q
```

### 7.2 后端（FastAPI）

```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000
# 健康检查
curl http://127.0.0.1:8000/api/health
```

> 需要先完成 E03（生成 `models/production/`），否则启动时会因缺少模型而失败。

### 7.3 前端（Vue 3 + Vite）

```powershell
cd frontend
npm install
npm run build        # 产物 frontend/dist，由 FastAPI 直接托管
# 开发模式（自动代理 /api 到 8000）
npm run dev
```

---

## 8. API

只有一个核心业务接口。

`POST /api/pricing/predict`

请求（金额单位：美元）：

```json
{
  "annual_inc": 65000,
  "loan_amnt": 15000,
  "term_months": 36,
  "purpose": "debt_consolidation",
  "emp_length": 6,
  "home_ownership": "MORTGAGE",
  "verification_status": "Verified",
  "application_type": "Individual",
  "addr_state": "CA",
  "dti": 18.5,
  "fico_score": 700,
  "revol_util": 48,
  "revol_bal": 12000,
  "delinq_2yrs": 0,
  "inq_last_6mths": 1,
  "open_acc": 10,
  "total_acc": 24,
  "pub_rec": 0,
  "pub_rec_bankruptcies": 0,
  "tax_liens": 0,
  "acc_now_delinq": 0,
  "delinq_amnt": 0,
  "chargeoff_within_12_mths": 0,
  "mths_since_last_delinq": null,
  "mths_since_last_record": null,
  "credit_history_years": 14
}
```

响应（节选）：

```json
{
  "status": "ok",
  "message": "定价成功",
  "annual_rate": 0.0849,
  "monthly_payment": 473.41,
  "pd": 0.1308,
  "pd_raw": 0.1164,
  "expected_loss": 1014.74,
  "ead": 15000.0,
  "lgd": 0.5172,
  "term_months": 36,
  "annual_default_probability": 0.0456,
  "monthly_hazard": 0.003886,
  "risk_band": "中高",
  "single_period_rate": 0.1584,
  "assumptions": {
    "funding_cost_annual": 0.04,
    "operating_cost_rate": 0.01,
    "target_profit_rate": 0.02,
    "lgd": 0.5172,
    "term_months": 36,
    "rate_bounds": [0.005, 0.6],
    "hazard_assumption": "恒定月度违约风险率"
  },
  "model": {"name": "XGBoost", "calibration": "Platt Scaling", "roc_auc": 0.6800, "ks": 0.2594, "version": "2026-12-02T20:11:23"}
}
```

> 以上为 `tests/fixtures/example_application.json` 的真实返回（`curl` 实测）。
> 若风险过高、在 60% 模拟利率上限内无法覆盖预期损失与目标收益，接口返回
> `status = "no_solution_rate_too_high"`、`annual_rate = null` 与风险提示，不会截断成虚假利率。

后端启动时一次性加载 `model.joblib`、`calibrator.joblib` 与 `metadata.json`，请求中不会重新训练或重复加载。

---

## 9. Docker 部署

单容器方案：Vue 由 Vite 构建为静态文件，FastAPI 同时托管前端与 API，多阶段 Dockerfile 构建。

```powershell
# 部署前检查（不触碰其他项目）
docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Ports}}"
Get-NetTCPConnection -LocalPort 6666 -ErrorAction SilentlyContinue

docker compose up -d --build
docker compose ps
curl http://127.0.0.1:6666/api/health
```

- 项目名 `finrisk`、镜像 `finrisk-app:1.0.0`、容器 `finrisk-app`、网络 `finrisk-net`，不与其他项目共享。
- 端口映射 **`127.0.0.1:6666 -> 容器 8000`**，只监听回环地址；可用 `FINRISK_PORT` 覆盖宿主机端口。
- 运行时依赖使用 `xgboost-cpu`（同等版本、不拉取 CUDA 依赖）并补充 `libgomp1`（LightGBM 需要），
  最终镜像 **770 MB**；原始数据、实验结果与训练脚本均通过 `.dockerignore` 排除。
- 未执行 `docker system prune` 等全局清理命令，也未停止/修改本机其他容器（`alpha-*` 容器保持 healthy）。

### 本机实际部署验证（真实输出）

| 检查 | 结果 |
| --- | --- |
| `docker compose ps` | `finrisk-app  Up (healthy)  127.0.0.1:6666->8000/tcp` |
| `curl http://127.0.0.1:6666/api/health` | `200 {"status":"ok","model":"XGBoost","calibration":"Platt Scaling"}` |
| `curl http://127.0.0.1:6666/` | `200`（返回前端 index.html） |
| `POST /api/pricing/predict`（示例请求） | `annual_rate = 0.08485`、`pd = 0.1308`、`monthly_payment = 473.41`，与本地运行结果一致 |
| 容器内 `import xgboost, lightgbm` | `xgboost 3.2.0 lightgbm 4.6.0`（均可加载） |
| 其他容器 | `alpha-backend / alpha-frontend / alpha-postgres / alpha-asr-engine` 均保持 healthy |

### 关于 6666 端口

`6666` 属于 Chromium 系浏览器的受限端口，直接访问会得到 **`net::ERR_UNSAFE_PORT`**。
这是**浏览器安全策略**，不是 Docker 或服务故障 —— 同期 `curl` 返回 200、容器状态 healthy。
本项目未修改浏览器安全策略，也未擅自更改要求的 6666 端口，而是提供可配置的备选端口：

```powershell
$env:FINRISK_PORT=6688
docker compose up -d
# 容器端口映射变为 127.0.0.1:6688->8000，浏览器访问 http://127.0.0.1:6688
```

该备选方案已实测：`6688` 返回 HTTP 200，浏览器可正常加载页面并完成一次定价
（PPT 第 11 页的系统截图即来自容器在 6688 端口上的真实运行结果）。
恢复默认端口只需在未设置 `FINRISK_PORT` 的情况下重新 `docker compose up -d`。

---

## 10. 测试

```powershell
pytest -q                       # 全部测试
pytest tests/test_pricing.py -q  # 定价数学
pytest tests/test_api.py -q      # 端到端 API（需要已训练模型）
```

覆盖：单期定价恒等式、年金与摊销、PD→风险率折算、批次/标量定价一致性、无解情形、
特征工程公式、字段泄漏规则、推理特征构造、数据划分完整性、概率校准单调性、
保存模型与推理路径一致性、API 正常/异常请求。

另提供一键验收脚本（13 项检查：原始数据完整性、交付文件、划分比例与时间顺序、泄漏字段、
模型与元数据一致性、校准器、输入敏感性、测试集指标、定价时间口径等）：

```powershell
python -m scripts.verify_project
# 结果同时写入 results/metrics/final_verification.json
```

---

## 11. 课程 PPT

- 文件：`report/FinRisk_课程汇报.pptx`（12 页，16:9，白底、黑体标题、宋体正文，无页眉页脚与备注）
- 生成脚本：`python -m report.build_ppt`，所有数字与图表均从 `results/` 读取，缺失真实结果时脚本会直接报错而不会编造
- 预览与排版检查：本机未安装 WPS，改用已安装的 Microsoft PowerPoint 通过 COM 将 12 页导出为 1600×900 PNG
  逐页检查（无文字/图表重叠、越界或截断）。若需最终微调，可直接用 WPS/PowerPoint 打开编辑。

```powershell
python -m scripts.run_pipeline --stages ppt   # 或在全部实验完成后重新生成
```

