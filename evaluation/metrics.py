"""
Accuracy and Ranking Metrics
Includes RMSE, MAE, Recall@K, and NDCG@K.
"""

import numpy as np
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

def rmse_mae(model, test_data):
    y_true, y_pred = [], []
    for u, i, r in test_data:
        y_true.append(r)
        y_pred.append(model.predict(u, i))

    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    return rmse, mae


def recall_at_k(model, train_df, test_df, k=10):
    """Recall@K for implicit or explicit feedback."""
    recalls = []

    all_items = set(train_df['item'].unique())

    for user in test_df['user'].unique():
        train_items = set(train_df[train_df['user'] == user]['item'])
        test_items = set(test_df[test_df['user'] == user]['item'])

        if not test_items:
            continue

        candidates = get_candidate_items(all_items, train_items, size=1000)
        scores = [(i, model.predict(user, i)) for i in candidates]
        scores.sort(key=lambda x: x[1], reverse=True)

        top_k = set(i for i, _ in scores[:k])
        recalls.append(len(top_k & test_items) / len(test_items))

    return np.mean(recalls)


def ndcg_at_k(model, train_df, test_df, k=10):
    """NDCG@K for ranking quality."""
    ndcgs = []

    all_items = set(train_df['item'].unique())

    for user in test_df['user'].unique():
        train_items = set(train_df[train_df['user'] == user]['item'])
        test_items = set(test_df[test_df['user'] == user]['item'])

        if not test_items:
            continue

        candidates = get_candidate_items(all_items, train_items, size=1000)
        scores = [(i, model.predict(user, i)) for i in candidates]
        scores.sort(key=lambda x: x[1], reverse=True)

        dcg = 0.0
        for rank, (item, _) in enumerate(scores[:k]):
            if item in test_items:
                dcg += 1 / np.log2(rank + 2)

        ideal_dcg = sum(
            1 / np.log2(r + 2)
            for r in range(min(len(test_items), k))
        )

        if ideal_dcg > 0:
            ndcgs.append(dcg / ideal_dcg)

    return np.mean(ndcgs)

def get_candidate_items(all_items, seen_items, size=1000):
    candidates = list(set(all_items) - seen_items)
    if len(candidates) > size:
        candidates = np.random.choice(candidates, size=size, replace=False)
    return candidates