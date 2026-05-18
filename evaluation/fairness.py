"""
Fairness Metrics
Includes user-side statistical parity and item-side exposure fairness.
"""

import numpy as np
from collections import defaultdict


def statistical_parity(model, test_df, user_groups):
    """
    Compute statistical parity between user groups.
    """

    scores = defaultdict(list)

    for _, row in test_df.iterrows():
        u = row['user']
        i = row['item']

        # Safe mapping
        group = user_groups.get(u, 'inactive')

        pred = model.predict(u, i)
        scores[group].append(pred)

    # Handle missing groups
    if 'active' not in scores or 'inactive' not in scores:
        return 0.0

    return abs(
        np.mean(scores['active']) - np.mean(scores['inactive'])
    )


def exposure_disparity(model, train_df, test_df, item_groups, k=10):
    """
    Exposure fairness: difference in exposure between item groups.
    """

    exposure = defaultdict(int)
    total_users = 0

    all_items = set(train_df['item'].unique())

    for user in test_df['user'].unique():
        seen = set(train_df[train_df['user'] == user]['item'])

        candidates = list(all_items - seen)
        if not candidates:
            continue

        scores = [(i, model.predict(user, i)) for i in candidates]
        scores.sort(key=lambda x: x[1], reverse=True)

        for item, _ in scores[:k]:
            exposure[item_groups[item]] += 1

        total_users += 1

    # Normalize exposure
    for g in exposure:
        exposure[g] /= (total_users * k)

    return max(exposure.values()) - min(exposure.values())