"""核对症状频率、处方种数和推荐结果的变化。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--course", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("output"))
    args = cli.parse_args()
    data = args.course / "data"
    symptoms = {
        row["symptom_name"]: int(row["symptom_id"])
        for row in read(data / "symptoms.csv")
    }
    x = {
        r["user_id"]: set(json.loads(r["symptom_ids"]))
        for r in read(data / "user_features.csv")
    }
    y = defaultdict(set)
    for r in read(data / "train_interactions.csv"):
        y[r["user_id"]].add(int(r["item_id"]))
    test = [r["user_id"] for r in read(data / "test.csv")]
    interactions = sum(map(len, y.values()))
    print(
        "训练、测试、训练交互、单症状训练记录",
        len(y),
        len(test),
        interactions,
        sum(len(x[u]) == 1 for u in y),
    )
    print(
        "平均处方长度、正标签比例",
        interactions / len(y),
        interactions / (len(y) * len(read(data / "items.csv"))),
    )
    for word in ("心悸", "食欲不振", "咳嗽", "呕吐"):
        for ids in (y, test):
            count = sum(symptoms[word] in x[u] for u in ids)
            print(word, len(ids), count, f"{count / len(ids):.2%}")
    cough = {symptoms["咳嗽"]}
    print(
        "只含咳嗽的训练记录、处方种数",
        sum(x[u] == cough for u in y),
        len({frozenset(y[u]) for u in y if x[u] == cough}),
    )

    def predictions(file):
        rows = read(args.out / file)
        assert [r["user_id"] for r in rows] == test
        return [tuple(json.loads(r["item_ids"])) for r in rows]

    old, final = predictions("submission.csv"), predictions("submission_1936.csv")
    print(
        "列表改变、集合改变",
        sum(a != b for a, b in zip(old, final)),
        sum(set(a) != set(b) for a, b in zip(old, final)),
    )
    selected = [v for u, v in zip(test, final) if x[u] == cough]
    print("只含咳嗽的测试记录及对应预测", len(selected), set(selected))


if __name__ == "__main__":
    main()
