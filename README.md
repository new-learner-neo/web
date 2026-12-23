# 中药处方推荐

## 生成提交文件

进入 `herb_project` 后运行以下命令，结果在 `output/submission_1936.csv`。本次实验用 Linux CPU 和 Python 3.12.14。

```bash
python -m pip install -r requirements.txt
python main.py
```

如果数据放在别处，用 `--course` 指定含有 `data` 和 `features` 的目录。程序需要 5 个数据 CSV 和 `features/symptom_bge.npz`。代码包不含课程原始数据，安装依赖后可以离线运行。

## 流程说明

1. 从 `main.py` 的 `predict` 看起。`fit.run_models` 分两路训练，分别取 44 个候选，给每个候选打分。
2. 在 `fit.py` 中，`stats` 统计相同症状下的处方、近邻病例和药材共现等特征。`fit` 用六折交叉拟合，避免把一条处方的答案用作它自己的特征。训练时按 11/(5+处方长度) 加权。
3. `fit.calibrate` 将两路得分等权合并并初步校正，得到基础版 B。`adapt.py` 的 `mix` 根据训练集和待预测批次的症状频率差异调整各味药的得分，得到主版 A。
4. 提交版取 0.58325 × B + 0.41675 × A。最后由 `fit.export` 稳定排序，每条记录输出 5 个不同的药材编号。同分时编号较小的排在前面。

本次提交的实测 F1@5 为 0.19452491119650867。

## 复核报告

| 命令 | 用途 |
| --- | --- |
| `python main.py --evaluate` | 对每种划分重新训练，生成表 2 对应的 `output/results.csv` |
| `python main.py --all` | 一次全量训练，生成基础版、主版、增强版、提交版及 45% 权重版 |
| `python describe.py --course ../Herb_Recommendation_2026` | 在运行 `--all` 后，核对表 1、咳嗽病例和推荐列表的变化 |

根目录中的 `results.csv` 是参照结果。列名 conditional、old、main、strong、blend 依次对应表 2 的五种方法。blend45 是额外的对照。block_mean 是五个连续区间得分的算术平均，stress 为加权留出，sim 为混合留出。混合留出用了部分药材标签筛选病例，存在选择偏差。各划分有重叠。

`submission.sha256` 记录提交文件的校验值。在 Linux 下进入 output 目录后可运行 `sha256sum -c ../submission.sha256`。跨环境的浮点差异可能改变接近同分的排序。

## 数据与辅助工具

训练只使用课程数据。terms、axes、register、initials 四份文本是借助生成式 AI 整理的课程词表标注。生成式 AI 也辅助了代码实现、实验核对。
