"""
Plotting utilities for paper-ready figures.
"""

import matplotlib.pyplot as plt


def plot_results(results, dataset):
    models = list(results.keys())

    plt.figure()
    plt.bar(models, [results[m]['rmse'] for m in models])
    plt.title(f'RMSE Comparison ({dataset})')
    plt.ylabel('RMSE ↓')
    plt.show()

    plt.figure()
    plt.bar(models, [results[m]['parity'] for m in models])
    plt.title(f'Statistical Parity ({dataset})')
    plt.ylabel('Parity Gap ↓')
    plt.show()


def plot_ranking(results, dataset, k):
    models = list(results.keys())

    plt.figure()
    plt.bar(models, [results[m]['recall'] for m in models])
    plt.title(f'Recall@{k} ({dataset})')
    plt.ylabel(f'Recall@{k} ↑')
    plt.show()

    plt.figure()
    plt.bar(models, [results[m]['ndcg'] for m in models])
    plt.title(f'NDCG@{k} ({dataset})')
    plt.ylabel(f'NDCG@{k} ↑')
    plt.show()


def plot_exposure(results, dataset, k):
    models = list(results.keys())

    plt.figure()
    plt.bar(models, [results[m]['exposure'] for m in models])
    plt.title(f'Exposure Disparity@{k} ({dataset})')
    plt.ylabel('Exposure Gap ↓')
    plt.show()