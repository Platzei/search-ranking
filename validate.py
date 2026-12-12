import numpy as np
import pandas as pd

from train import KEY_TYPES, ROOT, predict, train_model


def ndcg_at_10(frame, scores):
    rows = frame[["search_id", "item_id", "target"]].assign(score=scores)

    def dcg(column):
        ranked = rows.sort_values(
            ["search_id", column, "item_id"], ascending=[True, False, True]
        )
        top = ranked.groupby("search_id").head(10)
        position = top.groupby("search_id").cumcount() + 1
        gain = top["target"] / np.log2(position + 1)
        return gain.groupby(top["search_id"]).sum()

    actual = dcg("score")
    ideal = dcg("target")
    positive = ideal > 0
    return (actual[positive] / ideal[positive]).mean()


def main(data):
    rows = pd.read_csv(data / "train.csv.gz", dtype=KEY_TYPES)
    results = []
    for day in (3, 4):
        # Пропускаем день перед проверкой из-за 24-часового окна target.
        model, categories = train_model(rows[rows["day"] < day - 1])
        valid = rows[rows["day"] == day]
        scores = predict(model, categories, valid)
        result = ndcg_at_10(valid, scores)
        results.append(result)
        print(f"День {day}: NDCG@10 = {result:.8f}", flush=True)
    print(f"Среднее NDCG@10 = {np.mean(results):.8f}")


if __name__ == "__main__":
    main(ROOT / "data")
