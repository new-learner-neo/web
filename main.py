"""生成课程提交文件，或复现报告表 2。"""

import argparse
import csv
from pathlib import Path

import adapt
import fit
import numpy as np

MAIN_WEIGHT = 0.41675
OUTPUTS = {
    "old": "submission.csv",
    "main": "submission_main.csv",
    "strong": "submission_strong.csv",
    "blend": "submission_1936.csv",
    "blend45": "submission_blend45.csv",
}


def conditional_frequency(train, query):
    """表 2 的简单对照，只用症状和用药频率。"""
    symptoms = fit.x[train]
    labels = fit.y[train] * (11 / (5 + fit.sz[train]))
    frequencies = (symptoms.T @ labels + 35 * labels.mean(0)) / (
        symptoms.sum(0)[:, None] + 35
    )
    return fit.avg(fit.x[query]) @ frequencies


def predict(train, query, compare=False):
    raw = fit.run_models(train, query)
    z = adapt.compute(train, query, raw)
    base = z["old"]
    main = adapt.mix(z, 0.45, 0.65, 0.50)

    # 先融合每味药的分数，再选前五名。inv 将合并过的症状组合还原到原始行序。
    blend = (1 - MAIN_WEIGHT) * base + MAIN_WEIGHT * main
    inv = z["inv"]
    if not compare:
        return {"blend": blend[inv]}
    return {
        "old": base[inv],
        "main": main[inv],
        "strong": adapt.mix(z, 0.75, 0.80, 0.80)[inv],
        "blend": blend[inv],
        "blend45": (0.55 * base + 0.45 * main)[inv],
    }


def evaluate(out):
    rows = []
    for name, train, valid in [*fit.folds(), ("sim", *adapt.source_split())]:
        scores = predict(train, valid, compare=True)
        scores["conditional"] = conditional_frequency(train, valid)
        values = [fit.score(valid, pred) for pred in scores.values()]
        rows.append([name, len(train), len(valid), *values])
        print(
            name, " ".join(f"{k}={v:.5f}" for k, v in zip(scores, values)), flush=True
        )
    # 只平均五个连续留出区间，另外两种划分各自报告。
    means = np.mean([row[3:] for row in rows[:5]], axis=0)
    with (out / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "train", "valid", *scores])
        writer.writerows(rows)
        writer.writerow(["block_mean", "", "", *means])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--course",
        type=Path,
        default=Path("../Herb_Recommendation_2026"),
        help="含 data 和 features 的课程目录",
    )
    cli.add_argument("--out", type=Path, default=Path("output"), help="结果目录")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true", help="复现表 2 的离线验证")
    mode.add_argument("--all", action="store_true", help="额外输出各对照版本")
    opt = cli.parse_args()
    fit.load(opt.course)
    opt.out.mkdir(parents=True, exist_ok=True)
    if opt.evaluate:
        evaluate(opt.out)
        return
    scores = predict(fit.ids[: fit.n], fit.ids[fit.n :], compare=opt.all)
    for key, matrix in scores.items():
        fit.export(matrix, opt.out / OUTPUTS[key])


if __name__ == "__main__":
    main()
