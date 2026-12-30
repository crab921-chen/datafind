# IEEE-CIS 交易欺诈风险识别与用户交易行为分析

## 可视化界面

界面采用 Vue 3、Element Plus、ECharts；本地 Python API 使用 Flask。先在项目根目录安装 Python 依赖和构建前端：

```powershell
py -3.13 -m pip install -r requirements.txt
Set-Location frontend
npm install
npm run build
Set-Location ..
py -3.13 dashboard_api.py
```

浏览器打开 `http://127.0.0.1:8000`。已有的 STEP1 统计、四分类模型比较、聚类和关联规则结果直接从 `artifacts/` 读取；数据分析页展示金额、类别、相对周、缺失情况、逐特征统计及成对相关性。

训练页可选 XGBoost、随机森林、决策树、逻辑回归、MiniBatchKMeans 或关联规则挖掘，并可选 10%、30%、50%、70%、100% 的**建模池**。建模池是完整带标签数据按时间排序后的前 85%；比例选择其最早的部分，池内约按 70:15 的原始时间尺度分为训练与验证。最后 15% 的 88,581 条独立测试交易不参与界面调参。界面运行的分类结果均标为“验证”，不会覆盖报告中的最终测试模型；KMeans 不使用欺诈标签拟合。

点击“开始训练”会启动独立 Python 进程，同一时间只允许运行一个任务。XGBoost 显示已训练树数和验证 PR-AUC，随机森林显示已完成树数和阶段验证 PR-AUC；其他模型及规则挖掘显示真实阶段状态，不虚构 Epoch。可随时“停止训练”。预计剩余时间只在能根据已完成建树数估计时显示；拟合或预处理阶段显示“估计中”。运行结果、验证样本分数和模型保存在 `artifacts/dashboard_runs/`。分类阈值滑块只重算验证集 Precision、Recall、F1 和混淆矩阵，不重训模型。

规则页的支持度、置信度、提升度控件仅筛选已挖掘的规则。要降低初始挖掘门槛，需重新运行 `mine_associations.py`。

本项目对应《数据挖掘与应用》课程设计，使用 Kaggle **IEEE-CIS Fraud Detection** 数据集完成：数据理解、清洗集成、特征变换、四类模型训练与比较、内部测试、结果解释和交互式可视化界面。

## 目录与数据

原始数据应放在项目根目录（已存在）：`train_transaction.csv`、`train_identity.csv`、`test_transaction.csv`、`test_identity.csv`。

运行后生成：

- `artifacts/data_profile.json`：样本规模、类别分布、缺失率和数值分布；
- `artifacts/model_comparison.csv`：四个模型的验证/测试集结果；
- `artifacts/threshold_curve.csv`：最终模型的可调阈值数据；
- `artifacts/feature_importance.csv`：最终模型的特征重要性；
- `artifacts/best_model.joblib`：可部署的最佳模型；
- `artifacts/run_config.json`：可在未来界面中调整的训练参数与实际特征清单。

## 运行

请使用可用的系统 Python（而非当前损坏的 Miniconda 默认 Python）：

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 train.py --negative-sample 570000 --xgb-estimators 150
```

本次正式运行保留全部 590,540 条带标签交易（`--negative-sample 570000` 会覆盖所有 569,877 条正常交易）。如需快速调试，可调低该参数；随机种子、样本量、XGBoost 树数、最大深度、学习率和分类阈值均为显式参数，便于后续可视化界面调节。

## 实验设计摘要

1. 以 `TransactionID` 左连接交易表和身份表，保留“无身份记录”这一信息。
2. 删除缺失率超过 98% 的字段；保留低/中基数类别字段并独热编码；数值字段中位数填补；从交易时间、金额、邮箱域名构造派生特征。
3. 使用按时间排序的 70%/15%/15% 训练、验证、内部测试划分，模拟真实反欺诈中“用过去预测未来”。
4. 训练逻辑回归、决策树、随机森林、XGBoost 四种分类器。验证集用于选阈值，测试集只在模型选择后评价一次。
5. 因类别严重失衡，主指标为 PR-AUC，辅以 ROC-AUC、precision、recall、F1 和混淆矩阵；不以 accuracy 作为模型选择依据。

## 后续界面预留

界面可直接读取 `artifacts/` 中的 JSON/CSV，实现类别分布、缺失率、金额分布、模型指标比较、特征重要性、阈值滑块与 XGBoost 参数控件，无需重新设计训练产物格式。

## 桌面可视化界面

在项目目录双击 `数据挖掘实验平台.exe`，程序会在独立桌面窗口中显示 Vue 3 + Element Plus + ECharts 界面，无需打开浏览器。界面提供所选数据量的分布、特征统计表与可切换图表、分类模型评估、聚类簇画像和关联规则。训练任务在独立进程中运行，可从训练状态卡片启动或停止。

可执行文件与 `train_transaction.csv`、`train_identity.csv` 和 `artifacts/` 放在同一目录。数据文件体积较大，未嵌入可执行文件；移动程序时需一并保留这些文件。目标 Windows 设备需要 WebView2 运行环境。

修改界面后，可在 PowerShell 中重新打包：

```powershell
.\build_desktop.ps1
```

## 全量数据改进实验

`improve_model.py` 基于同一批 590,540 条交易和同一时间划分，对选出的 XGBoost 做特征与参数实验；不会覆盖前述四模型基线文件。它以身份表连接成功与否生成 `identity_present`，使用训练期频次、较小基数编码字段和仅由当前及以前交易计算的历史次数/时间间隔。验证集 PR-AUC 决定模型配置，阈值由验证集 F1 确定，内部测试集只用于最终评价。

```powershell
py -3.13 improve_model.py
```

| 方案 | 验证 PR-AUC | 验证 ROC-AUC | 验证 F1 |
|---|---:|---:|---:|
| 原始 XGBoost 基线 | 0.5060 | 0.8973 | 0.5011 |
| 频次与类别编码 | 0.5346 | 0.9125 | 0.5140 |
| 加入历史特征 | 0.5474 | 0.9164 | 0.5270 |
| 历史特征 + 深度 8 | **0.5777** | **0.9221** | **0.5494** |

选中方案的独立测试集 PR-AUC 为 **0.5235**、ROC-AUC 为 **0.9065**、F1 为 **0.4987**。详细结果及模型位于 `artifacts/improvement/`。训练期频次表只从训练集建立；验证和测试交易的历史次数按时间累计前面的原始交易，不读取未来标签。保存的模型接收工程化特征，预测新交易时须以相同规则生成这些特征。

## 关联规则与聚类实验

两项实验使用同一批 590,540 条交易和 70%/15%/15% 的时间划分，不改变已保存的四模型结果。

```powershell
py -3.13 mine_associations.py
py -3.13 cluster_transactions.py
py -3.13 -m unittest discover -s tests -v
```

`mine_associations.py` 将单笔交易的类别、金额区间等转换为离散项，在训练期运行自行实现的 Apriori 和 Eclat 并交叉核对计数，输出一般规则和以欺诈为结论的受约束规则。默认最小支持度 0.001、最长项集 3 项、受约束规则最小前件数 1,000、最小置信度 0.06、最小提升度 1.5。结果位于 `artifacts/association/`，验证和测试列仅评价已在训练期选定的规则。

`cluster_transactions.py` 使用数值行为和少量类别特征拟合 MiniBatchKMeans，比较 k=3、4、5、6、8 的训练样本轮廓系数。欺诈标签不参与拟合或簇数选择，只在事后解释簇。结果位于 `artifacts/clustering/`，包括簇数比较、每簇画像、逐笔簇分配和模型文件。

## 规则去冗余与 XGBoost 增强特征实验

先运行已有的关联规则与聚类脚本，再运行：

```powershell
py -3.13 rule_feature_analysis.py
py -3.13 augment_model.py
```

`rule_feature_analysis.py` 统计 114 条欺诈规则的逐条累计覆盖、精确率、条件频次及训练期增量贡献；只依据训练期数据去冗余。保留规则的每笔命中数写入 `artifacts/augmentation/rule_hit_features.csv`，其余分析见同目录下的 `cumulative_rule_coverage.csv`、`condition_frequency.csv`、`rule_selection.csv`、`selected_rules.csv` 和 `rule_analysis_summary.json`。

`augment_model.py` 在已有改进版 XGBoost 基础上分别评估仅加类别型簇编号、仅加规则命中数和两者都加。按 `TransactionID` 对齐逐笔特征，以验证集 PR-AUC 和原改进版基线比较，只对验证集胜出的方案做新增内部测试评估。输出保存在 `artifacts/augmentation/`，不会覆盖原四模型或改进版模型。保存的增强模型接收工程化特征，预测新交易时还需按相同规则计算历史、簇和规则命中特征。

本次从 114 条规则中保留 10 条；验证集上原规则并集覆盖率/精确率为 42.36%/6.14%，去冗余后为 22.47%/9.42%。仅加规则命中数的验证 PR-AUC 为 0.5809，高于原改进版的 0.5777；但其内部测试 PR-AUC 为 0.5195，低于原改进版的 0.5235，因此此阶段未采用规则增强模型。完整消融指标见 `artifacts/augmentation/validation_ablation.csv` 和 `selected_model_test.csv`；后续时间前推重训结果见下节。

## 时间前推验证与最终重训

使用完整 590,540 条带标签交易，按时间做三个扩展训练窗口：0～50% 训练、50%～60% 验证；0～60% 训练、60%～70% 验证；0～70% 训练、70%～85% 验证。各折独立拟合训练期频次映射和预处理，比较深度 8 与深度 6 的 XGBoost。按三折平均 PR-AUC 选配置，并用各折样本外预测确定分类阈值。最后用前 85%（501,959 条）重训，只在选定后评估后 15%（88,581 条）。

```powershell
py -3.13 temporal_model_validation.py --jobs 8
```

深度 8 在三折的 PR-AUC 为 0.5173、0.6183、0.5962，平均 0.5773；深度 6 分别为 0.5079、0.6113、0.5749，平均 0.5647。最终选择深度 8、学习率 0.04、651 棵树；内部测试 PR-AUC 为 **0.5827**、ROC-AUC 为 **0.9254**、F1 为 **0.5662**。新结果和模型位于 `artifacts/temporal_validation/`。原改进版测试 PR-AUC 为 0.5235，但它只用前 70% 训练，因此提升不能单独归因于树数或验证方法；本实验同时使用了更多较早交易。LightGBM 与 CatBoost 当前环境未安装，本轮未训练这两种模型。
