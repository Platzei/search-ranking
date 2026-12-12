from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from features import make_features
from pack_submission import CANDIDATE_KEY, align_predictions, pack_submission


ROOT = Path(__file__).resolve().parent
KEY_TYPES = dict.fromkeys(CANDIDATE_KEY, str)


def train_model(train):
    # Исключаем только те выдачи, где у всех объявлений target = 0.
    has_action = train.groupby("search_id")["target"].transform("max") > 0
    train = train.loc[has_action].reset_index(drop=True)
    x = make_features(train)
    x["category"] = x["category"].astype("category")
    y = (train["target"] > 0).astype("int32")

    model = XGBClassifier(
        n_estimators=900,
        learning_rate=0.025,
        max_depth=6,
        min_child_weight=250,
        subsample=0.8,
        colsample_bytree=0.65,
        reg_lambda=15,
        reg_alpha=1,
        tree_method="hist",
        enable_categorical=True,
        n_jobs=6,
        random_state=42,
    )
    model.fit(x, y)
    return model, x["category"].dtype


def predict(model, categories, frame):
    x = make_features(frame)
    x["category"] = x["category"].astype(categories)
    return model.predict_proba(x)[:, 1]


def main(data, output):
    if output.exists():
        raise SystemExit(f"Папка {output} уже существует. Переименуйте её перед повторным запуском.")
    for name in ("train.csv.gz", "test.csv.gz", "sample_submission.csv"):
        if not (data / name).is_file():
            raise SystemExit(f"Не найден файл {data / name}.")

    print("Обучение XGBoost", flush=True)
    model, categories = train_model(pd.read_csv(data / "train.csv.gz", dtype=KEY_TYPES))
    print("Расчёт прогнозов", flush=True)
    test = pd.read_csv(data / "test.csv.gz", dtype=KEY_TYPES)
    scores = predict(model, categories, test)

    sample = pd.read_csv(data / "sample_submission.csv", usecols=CANDIDATE_KEY, dtype=KEY_TYPES)
    predictions = test[CANDIDATE_KEY].assign(score=scores)
    submission = align_predictions(sample, predictions)
    packet = pack_submission(submission)

    output.mkdir(parents=True)
    submission.to_csv(output / "submission.csv", index=False)
    (output / "submission-top10.txt").write_text(packet, encoding="ascii")
    print(f"Результаты сохранены в {output}")


if __name__ == "__main__":
    main(ROOT / "data", ROOT / "output")
