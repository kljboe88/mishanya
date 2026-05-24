import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


def show_correlation(frame):
    corr = frame.corr()
    sns.set_style('darkgrid')
    sns.heatmap(corr, cmap='coolwarm', annot=True, fmt='.2f')
    plt.title('корреляция признаков')
    plt.tight_layout()
    plt.show()


def pick_clusters(data, k_max=10):
    inertias = []
    silhouettes = []
    k_range = list(range(2, k_max + 1))

    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=42)
        model.fit(data)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(data, model.labels_))

    best_k = silhouettes.index(max(silhouettes)) + 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(k_range, inertias, marker='o', color='steelblue')
    axes[0].set_title('метод локтя')
    axes[0].set_xlabel('K')
    axes[0].set_ylabel('Inertia')

    axes[1].plot(k_range, silhouettes, marker='s', color='coral')
    axes[1].set_title('кэф силуэта')
    axes[1].set_xlabel('K')
    axes[1].set_ylabel('Score')

    plt.tight_layout()
    plt.show()

    return best_k


def main():
    df = pd.read_csv("D:\data.csv")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)

    k_opt = pick_clusters(scaled)
    print(f'выбранное K: {k_opt}')

    reducer = PCA(n_components=2)
    vis_data = reducer.fit_transform(scaled)

    final_model = KMeans(n_clusters=k_opt, n_init=10, max_iter=300, random_state=42)
    final_model.fit(scaled)
    labels = final_model.labels_

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(vis_data[:, 0], vis_data[:, 1], c=labels, cmap='viridis', s=30, alpha=0.7, edgecolors='k', linewidth=0.3)
    plt.colorbar(scatter, label='кластер')
    plt.title(f'результат кластеризации (K={k_opt})')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()