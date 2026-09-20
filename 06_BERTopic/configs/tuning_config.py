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

    # TODO: Add vectorizer parameters to the search space
    "vectorizer_configs": {
        "ngram_range": [(1, 1), (1, 2)],
        "min_df": [2, 3, 5]
    }
}