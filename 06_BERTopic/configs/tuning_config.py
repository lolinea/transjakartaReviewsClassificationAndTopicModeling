bertopic_search_space = {
    "umap_configs": {
        "n_neighbors": [10, 15, 20],
        "n_components": [5, 10, 15],
        "metric": ["euclidean", "cosine"],
        "min_dist": [0.0, 0.1]
    }

    # TODO: Add HDBSCAN parameters to the search space

    # TODO: Add vectorizer parameters to the search space
}