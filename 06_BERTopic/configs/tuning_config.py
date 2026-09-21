bertopic_search_space = {
    "umap_configs": {
        "n_neighbors": [10, 15, 20],
        "n_components": [5, 10, 15],
        "metric": ["euclidean", "cosine"],
        "min_dist": [0.0, 0.1]
    },

    "hdbscan_configs": {
        "min_cluster_size": [30, 40, 50, 60],
        "min_samples": [5, 10, 15]
    },

    "vectorizer_configs": {
        "ngram_range": [(1, 1), (1, 2), (1, 3)],
        "min_df": [3, 4, 5]
    }
}