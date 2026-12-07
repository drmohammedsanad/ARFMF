"""Data loading, per-user splitting and group construction for AR-FMF v2."""
import numpy as np
import pandas as pd


def load_ml100k(path):
    df = pd.read_csv(path, sep="\t", names=["user", "item", "rating", "ts"])
    return df[["user", "item", "rating"]]


def load_ml1m(path):
    df = pd.read_csv(path, sep="::", engine="python", names=["user", "item", "rating", "ts"])
    return df[["user", "item", "rating"]]


def load_lastfm(path, n_users=5000, min_plays=5, min_item_users=10, seed=42):
    """Last.fm-360K: keep (user, artist) pairs with >= min_plays plays, sample
    n_users users, then drop artists with fewer than min_item_users listeners.
    'rating' holds the play count (used as confidence in implicit ALS)."""
    df = pd.read_csv(path, sep="\t", names=["user", "artist", "name", "plays"],
                     usecols=[0, 1, 3], dtype={"user": str, "artist": str, "plays": float},
                     on_bad_lines="skip")
    df = df.dropna(subset=["user", "artist", "plays"])
    df = df[df["plays"] >= min_plays]
    rng = np.random.RandomState(seed)
    users = df["user"].unique()
    keep = rng.choice(users, size=min(n_users, len(users)), replace=False)
    df = df[df["user"].isin(set(keep))]
    df = df.groupby(["user", "artist"], as_index=False)["plays"].sum()
    cnt = df["artist"].value_counts()
    df = df[df["artist"].isin(cnt[cnt >= min_item_users].index)]
    df = df.rename(columns={"artist": "item", "plays": "rating"})
    return df[["user", "item", "rating"]]


def reindex(df):
    df = df.copy()
    df["user"] = pd.factorize(df["user"])[0]
    df["item"] = pd.factorize(df["item"])[0]
    return df


def split_per_user(df, seed, test_frac=0.2, val_frac=0.1):
    """Per-user random split: test_frac of each user's interactions to test,
    then val_frac of the remainder to validation. Every user keeps >= 1
    training interaction. Items absent from training are dropped from val/test."""
    rng = np.random.RandomState(seed)
    df = df.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    df["rank"] = df.groupby("user").cumcount()
    n = df.groupby("user")["user"].transform("size")
    n_test = np.maximum(1, np.floor(test_frac * n)).astype(int)
    n_test = np.minimum(n_test, n - 1)
    rest = n - n_test
    n_val = np.floor(val_frac * rest).astype(int)
    n_val = np.minimum(n_val, rest - 1).clip(lower=0)
    test = df[df["rank"] < n_test]
    val = df[(df["rank"] >= n_test) & (df["rank"] < n_test + n_val)]
    train = df[df["rank"] >= n_test + n_val]
    items = set(train["item"])
    test = test[test["item"].isin(items)]
    val = val[val["item"].isin(items)]
    cols = ["user", "item", "rating"]
    return train[cols].reset_index(drop=True), val[cols].reset_index(drop=True), test[cols].reset_index(drop=True)


def make_groups(train, n_users, n_items, top_frac=0.2):
    """Active users = top 20% by number of training interactions;
    popular items = top 20% by number of training interactions (Pareto split).
    Returns int arrays (1 = active / popular, 0 = inactive / long-tail)."""
    uc = np.bincount(train["user"], minlength=n_users)
    ic = np.bincount(train["item"], minlength=n_items)
    ug = np.zeros(n_users, dtype=int)
    ig = np.zeros(n_items, dtype=int)
    ug[np.argsort(-uc, kind="stable")[: int(np.ceil(top_frac * n_users))]] = 1
    ig[np.argsort(-ic, kind="stable")[: int(np.ceil(top_frac * n_items))]] = 1
    return ug, ig


def dataset_stats(df, name, implicit):
    n_u, n_i, n = df["user"].nunique(), df["item"].nunique(), len(df)
    return {"dataset": name, "users": n_u, "items": n_i, "interactions": n,
            "density_%": 100.0 * n / (n_u * n_i),
            "feedback": "implicit (play counts)" if implicit else "explicit (1-5 stars)",
            "mean_per_user": n / n_u, "mean_per_item": n / n_i}
