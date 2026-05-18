"""
Main experiment runner.
Executes experiments on ML-100K, ML-1M, and Last.fm-360K.
"""
import data_loader
from data_loader import reindex_ids

from sklearn.model_selection import train_test_split

from data_loader import (
    load_movielens_100k,
    load_movielens_1m,
    load_lastfm
)

from models.mf import MF
from models.fairmf import FairMF
from models.arfmf import ARFMF

from evaluation.metrics import rmse_mae, recall_at_k, ndcg_at_k
from evaluation.fairness import statistical_parity, exposure_disparity

from plotting import plot_results, plot_ranking, plot_exposure

def define_user_groups(df, threshold=20):
    counts = df['user'].value_counts()
    return {u: 'active' if counts[u] >= threshold else 'inactive'
            for u in counts.index}


def define_item_groups(df, threshold=50):
    counts = df['item'].value_counts()
    return {i: 'popular' if counts[i] >= threshold else 'unpopular'
            for i in counts.index}


def run_dataset(raw_df, dataset_name, k=10):
    """
    Runs full experiment (training + evaluation + plotting) for one dataset.

    Includes:
    - Safe reindexing
    - Sampling for large datasets (Last.fm)
    - Accuracy metrics (RMSE, MAE)
    - Ranking metrics (Recall@K, NDCG@K)
    - Fairness metrics (Statistical Parity, Exposure Disparity)
    """

    import numpy as np
    from sklearn.model_selection import train_test_split

    # ----------------------------------------
    # ✅ STEP 1: Handle large dataset (Last.fm)
    # ----------------------------------------
    if dataset_name == 'Last.fm-360K':
        print("Sampling Last.fm dataset for scalability...")
        raw_df = data_loader.sample_dataset(raw_df, max_users=5000)

    # ----------------------------------------
    # ✅ STEP 2: Reindex users/items (CRITICAL FIX)
    # ----------------------------------------
    df = reindex_ids(raw_df)

    # ----------------------------------------
    # ✅ STEP 3: Train / test split
    # ----------------------------------------
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42
    )

    # Convert to list format for SGD training
    train = list(train_df[['user', 'item', 'rating']].itertuples(index=False))
    test = list(test_df[['user', 'item', 'rating']].itertuples(index=False))

    # ----------------------------------------
    # ✅ STEP 4: Define fairness groups
    # ----------------------------------------
    user_groups = define_user_groups(train_df)
    item_groups = define_item_groups(train_df)

    # ----------------------------------------
    # ✅ STEP 5: Model dimensions
    # ----------------------------------------
    n_users = df['user'].nunique()
    n_items = df['item'].nunique()

    # ----------------------------------------
    # ✅ STEP 6: Initialize models
    # ----------------------------------------
    models = {
        'MF': MF(n_users, n_items, epochs=30 if dataset_name != 'Last.fm-360K' else 20),
        'FairMF': FairMF(n_users, n_items, user_groups,
                         epochs=30 if dataset_name != 'Last.fm-360K' else 20),
        'AR-FMF': ARFMF(n_users, n_items, user_groups,
                        epochs=30 if dataset_name != 'Last.fm-360K' else 20)
    }

    results = {}

    # ----------------------------------------
    # ✅ STEP 7: Candidate sampling helper
    # ----------------------------------------
    def get_candidates(all_items, seen_items, size=1000):
        candidates = list(all_items - seen_items)
        if len(candidates) > size:
            candidates = np.random.choice(candidates, size=size, replace=False)
        return candidates

    all_items = set(train_df['item'].unique())

    # ----------------------------------------
    # ✅ STEP 8: Train and evaluate models
    # ----------------------------------------
    for name, model in models.items():
        print(f"Training {name} on {dataset_name}...")
        model.train(train)

        # ✅ Accuracy (skip RMSE for implicit data if desired)
        rmse, mae = rmse_mae(model, test)

        # ✅ Ranking metrics (with sampling)
        recall_scores = []
        ndcg_scores = []

        for user in test_df['user'].unique():
            train_items = set(train_df[train_df['user'] == user]['item'])
            test_items = set(test_df[test_df['user'] == user]['item'])

            if not test_items:
                continue

            candidates = get_candidates(all_items, train_items)

            scores = [(i, model.predict(user, i)) for i in candidates]
            scores.sort(key=lambda x: x[1], reverse=True)

            top_k = [i for i, _ in scores[:k]]

            # Recall@K
            recall_scores.append(len(set(top_k) & test_items) / len(test_items))

            # NDCG@K
            dcg = 0.0
            for rank, item in enumerate(top_k):
                if item in test_items:
                    dcg += 1 / np.log2(rank + 2)

            ideal_dcg = sum(
                1 / np.log2(r + 2)
                for r in range(min(len(test_items), k))
            )

            if ideal_dcg > 0:
                ndcg_scores.append(dcg / ideal_dcg)

        recall = np.mean(recall_scores)
        ndcg = np.mean(ndcg_scores)

        # ✅ Fairness metrics
        parity = statistical_parity(model, test, user_groups)
        exposure = exposure_disparity(model, train_df, test_df, item_groups, k)

        results[name] = {
            'rmse': rmse,
            'mae': mae,
            'recall': recall,
            'ndcg': ndcg,
            'parity': parity,
            'exposure': exposure
        }

    # ----------------------------------------
    # ✅ STEP 9: Plot results
    # ----------------------------------------
    plot_results(results, dataset_name)
    plot_ranking(results, dataset_name, k)
    plot_exposure(results, dataset_name, k)

    print(f"✅ Finished experiment for {dataset_name}")
    print(results)


if __name__ == "__main__":

    run_dataset(
        load_lastfm('data/lastfm-360k/usersha1-artmbid-artname-plays.tsv'),
        'Last.fm-360K'
    )

    run_dataset(load_movielens_100k('data/ml-100k/u.data'), 'ML-100K')
    run_dataset(load_movielens_1m('data/ml-1m/ratings.dat'), 'ML-1M')
