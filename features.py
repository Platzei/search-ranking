import re
from functools import lru_cache

import numpy as np


INPUTS = [
    "pctr", "price", "item_age_days", "category",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
WORD_FEATURES = [
    "overlap", "query_coverage", "title_coverage", "jaccard",
    "query_words", "title_words", "substring",
]


@lru_cache(maxsize=40_000)
def text_parts(text):
    text = text.lower().replace("ё", "е")
    words = frozenset(re.findall(r"\w+", text))
    clean = re.sub("[^a-zа-я0-9]+", " ", text.replace("[скрыто]", " ")).strip()
    if len(clean) < 3:
        return words, frozenset([clean]) if clean else frozenset()
    return words, frozenset(clean[i:i + 3] for i in range(len(clean) - 2))


def similarity(query, title):
    q, q_grams = text_parts(query)
    t, t_grams = text_parts(title)
    overlap = len(q & t)
    shared = len(q_grams & t_grams)
    return (
        overlap,
        overlap / max(len(q), 1),
        overlap / max(len(t), 1),
        overlap / max(len(q | t), 1),
        len(q),
        len(t),
        bool(query) and query.lower() in title.lower(),
        shared / max(len(q_grams), 1),
        shared / max(len(q_grams) + len(t_grams) - shared, 1),
    )


def make_features(frame):
    x = frame[INPUTS].astype("float32")
    x["category"] = frame["category"].astype("int32")
    search = frame["search_id"]
    x["search_size"] = search.groupby(search, sort=False).transform("size").astype("float32")

    # Сравниваем объявления внутри одной выдачи.
    relative = ["price", "item_age_days", "pctr"]
    for name in relative + ["user_item_views_7d", "price_vs_user_logcat_median_7d"]:
        group = x[name].groupby(search, sort=False)
        x[name + "_rank"] = group.rank(pct=True).astype("float32")
        x[name + "_delta"] = x[name] - group.transform("median")
        if name in relative:
            x[name + "_relative"] = x[name] / (group.transform("mean").abs() + 1e-6)

    pairs = zip(frame["query"].fillna(""), frame["title"].fillna(""))
    text = np.empty((len(frame), 9), dtype="float32")
    for i, (query, title) in enumerate(pairs):
        text[i] = similarity(query, title)

    x[WORD_FEATURES] = text[:, :7]
    for name in ["query_coverage", "jaccard"]:
        x[name + "_rank"] = x[name].groupby(search).rank(pct=True).astype("float32")
    x[["char3_qcov", "char3_jaccard"]] = text[:, 7:]
    x["char3_jaccard_rank"] = x["char3_jaccard"].groupby(search).rank(pct=True).astype("float32")
    return x.replace([np.inf, -np.inf], np.nan)
