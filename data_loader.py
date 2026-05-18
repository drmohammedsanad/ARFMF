"""
Dataset loaders for MovieLens and Last.fm.
"""

import pandas as pd
import numpy as np

def sample_dataset(df, max_users=10000, random_state=42):
    """
    Sample a subset of users to make large datasets manageable.
    Keeps all interactions of selected users.
    """
    np.random.seed(random_state)

    users = df['user'].unique()
    sampled_users = np.random.choice(
        users,
        size=min(max_users, len(users)),
        replace=False
    )

    return df[df['user'].isin(sampled_users)].copy()

def load_movielens_100k(path):
    df = pd.read_csv(path, sep='\t',
                     names=['user', 'item', 'rating', 'timestamp'])
    df['user'] -= 1
    df['item'] -= 1
    return df


def load_movielens_1m(path):
    df = pd.read_csv(path, sep='::', engine='python',
                     names=['user', 'item', 'rating', 'timestamp'])
    df['user'] -= 1
    df['item'] -= 1
    return df


def load_lastfm(path, min_plays=5):
    df = pd.read_csv(path, sep='\t',
                     names=['user', 'artist', 'artist_name', 'plays'])

    df = df[df['plays'] >= min_plays]
    df['rating'] = 1.0

    df['user'] = df['user'].astype('category').cat.codes
    df['item'] = df['artist'].astype('category').cat.codes

    return df[['user', 'item', 'rating']]

def reindex_ids(df):
    """
    Reindex user and item IDs to be contiguous integers [0..n-1].
    This must be called BEFORE train/test split.
    """
    df = df.copy()

    user_mapping = {old: new for new, old in enumerate(df['user'].unique())}
    item_mapping = {old: new for new, old in enumerate(df['item'].unique())}

    df['user'] = df['user'].map(user_mapping)
    df['item'] = df['item'].map(item_mapping)

    return df

import torch


def build_adj_matrix(data, num_users, num_items):
    """
    Build sparse adjacency matrix for LightGCN.

    Graph structure:
    - Users and items are nodes
    - Interactions are edges

    The matrix is symmetric:
    user ↔ item
    """

    indices = []
    values = []

    for u, i, _ in data:
        # Add edge: user → item
        indices.append([u, i + num_users])
        values.append(1.0)

        # Add reverse edge: item → user
        indices.append([i + num_users, u])
        values.append(1.0)

    # Convert to PyTorch sparse tensor
    indices = torch.LongTensor(indices).t()
    values = torch.FloatTensor(values)

    size = num_users + num_items

    adj = torch.sparse_coo_tensor(
        indices,
        values,
        torch.Size([size, size]),
        dtype=torch.float32
    )
    # Normalization (D^{-1/2} A D^{-1/2})
    deg = torch.sparse.sum(adj, dim=1).to_dense()
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    D_inv_sqrt = torch.diag(deg_inv_sqrt)

    adj = torch.sparse.mm(
        torch.sparse.mm(D_inv_sqrt, adj),
        D_inv_sqrt
    )

    return adj