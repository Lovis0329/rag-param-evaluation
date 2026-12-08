# 结果文件说明

## 一、逐题原始结果

12 个文件，每组 143 行，路径 `results/raw/result_<组>_143.csv`：

| 文件 | 组别 | 配置 | 正确率 | 大小 |
|---|---|---|---|---|
| result_S1T6_143.csv | S1T6 | 标题块 512 / top6 | 95.1% | 0.9 MB |
| result_S1_143.csv | S1 | 标题块 512 / top3 | 91.6% | 0.5 MB |
| result_C_143.csv | C | 定长 1024 / top6 | 90.9% | 2.1 MB |
| result_A6_143.csv | A6 | 标题块 1024 / top6 | 90.9% | 1.6 MB |
| result_BM25_143.csv | BM25 | 标题块 1024 / top3 + BM25 混合 | 90.9% | 0.8 MB |
| result_COPT_143.csv | COPT | 定长 1024 / top6 + 结构化 prompt | 89.5% | 2.1 MB |
| result_A_143.csv | A | 标题块 1024 / top3 | 86.7% | 0.8 MB |
| result_D0_143.csv | D0 | 定长 1024 / top3 | 83.9% | 1.1 MB |
| result_D_143.csv | D | 定长 1024 / top3 + LLM 重排 | 83.2% | 1.1 MB |
| result_S2_143.csv | S2 | 标题块 整章 / top3 | 79.0% | 1.8 MB |
| result_C2_143.csv | C2 | 定长 1024 / top1 | 73.4% | 0.4 MB |
| result_G0_143.csv | G0 | 无检索 | 18.9% | 0.1 MB |

合计约 13 MB。文件大小差异来自 `retrieved_chunks_json`：注入块越多、块越长，召回原文占的空间越大。
每行 25 列，字段含义见 [`docs/experiment_setup.md`](experiment_setup.md) 第四节。

## 二、汇总与检验

| 文件 | 内容 |
|---|---|
| `results/summary_143.xlsx` | 4 个 sheet：总体（13 列 = 11 项指标 + 组 / 题数，× 12 组）、逐题矩阵（143 行 × 12 组对错）、错误清单（每道错题的判分路径与回答节选）、分章节正确率（按题目主章节归属，跨章题不重复计入） |
| `results/stats_143.xlsx` | 3 个 sheet：置信区间（Wilson）、两两 McNemar（11 对，含仅前者对/仅后者对）、分层正确率 |
| `results/manual_overrides_143.csv` | 唯一一条人工仲裁：C 组 q137 复核后维持 0 分，理由是把封存库的温湿度范围说成档案库房 |

## 三、文档

| 文件 | 内容 |
|---|---|
| `docs/experiment_setup.md` | 12 组配置、判分口径、判分器修订记录、运行与校验命令、完整结果表 |
| `docs/findings_143.md` | 由 `src/report_143.py` 从原始 CSV 自动生成，含 8 条关键发现与工程推荐 |
| `assets/fig1~fig3` | README 图表，由 `scripts/make_charts.py` 从 `results/raw/` 现算生成 |
| `README.md` | 项目概览、结果速览、结论、复现步骤、局限 |

## 四、不纳入版本库的产物

| 路径 | 原因 |
|---|---|
| `results/.cache/` | 向量缓存（0.5 MB），重跑会自动重建，同切块配置的组共用 |
| `logs/` | 运行日志，信息已体现在 CSV 的 status / time_cost 字段 |
| `__pycache__/` | Python 字节码 |

## 五、重算与核对

```powershell
python src/analyze.py                  # 重新汇总 -> summary_143.xlsx
python src/stats.py                    # 重新检验 -> stats_143.xlsx
python src/report_143.py               # 重新生成 -> docs/findings_143.md
python verify/verify_results_143.py    # 全量核对（只读，不改任何文件）
python scripts/make_charts.py          # 重绘 assets/ 下三张图（需 matplotlib）
```

`analyze.py` 只汇总已有 CSV，不会重跑模型；`regrade.py` 只在改了判分规则时才需要执行
（`python src/regrade.py [组名…]`，会把新判分写回 CSV，随后需重跑上面三条命令）。