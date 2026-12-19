import json
from pathlib import Path

import pandas as pd
import numpy as np

def save_experiment_result(
        experiment_id: str,
        embedding_id: str,
        random_state: int,
        umap_params: dict,
        hdbscan_params: dict,
        vectorizer_params: dict,
        nr_topics,
        evaluation: dict,
        results_dir: str | Path
):
    """
    Save one experiment in CSV and JSON format.
    """

    results_dir = Path(results_dir)

    # ----------------------------------
    # 1. Prepare directories
    # ----------------------------------
    json_dir = results_dir / embedding_id
    json_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # 2. Build experiment record
    # ----------------------------------
    experiment = {
        "experiment_id": experiment_id,
        "embedding_id": embedding_id,
        "random_state": random_state,
        "umap_params": umap_params,
        "hdbscan_params": hdbscan_params,
        "vectorizer_params": vectorizer_params,
        "nr_topics": nr_topics,
        "evaluation": evaluation
    }

    experiment = make_json_serializable(experiment)

    # ----------------------------------
    # 3. Save JSON
    # ----------------------------------
    json_path = json_dir / f"{experiment_id}.json"

    with open(json_path, "w") as f:
        json.dump(experiment, f, indent=4, ensure_ascii=False)

    # ----------------------------------
    # 4. Flatten for CSV
    # ----------------------------------
    csv_record = {
        "experiment_id": experiment_id,
        "embedding_id": embedding_id,
        "random_state": random_state,

        "umap_n_neighbors": umap_params.get("n_neighbors"),
        "umap_n_components": umap_params.get("n_components"),
        "umap_metric": umap_params.get("metric"),
        "umap_min_dist": umap_params.get("min_dist"),

        "hdbscan_min_cluster_size": hdbscan_params.get("min_cluster_size"),
        "hdbscan_min_samples": hdbscan_params.get("min_samples"),
        "hdbscan_metric": hdbscan_params.get("metric"),

        "vectorizer_ngram_range": vectorizer_params.get("ngram_range"),
        "vectorizer_min_df": vectorizer_params.get("min_df"),
        "vectorizer_max_features": vectorizer_params.get("max_features"),

        "nr_topics": nr_topics,

        "cv": evaluation.get("cv_coherence"),
        "td": evaluation.get("topic_diversity"),
        "topmost_tc": evaluation.get("topmost_tc"),
        "topmost_td": evaluation.get("topmost_td"),
        "topmost_quality": evaluation.get("topmost_quality"),
        "outlier_percentage": evaluation.get("outlier_percentage"),
        "num_topics": evaluation.get("num_topics")
    }

    csv_path = results_dir / "results.csv"

    # ----------------------------------
    # 5. Save CSV
    # ----------------------------------
    new_row = pd.DataFrame([csv_record])
    if csv_path.exists() and csv_path.stat().st_size > 0:
        existing_df = pd.read_csv(csv_path)

        existing = existing_df[
            ~(
                (existing_df["experiment_id"] == experiment_id) &
                (existing_df["embedding_id"] == embedding_id)
            )
        ]
        combined = pd.concat([existing, new_row], ignore_index=True)

    else:
        combined = new_row

    combined.to_csv(csv_path, index=False)
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV: {csv_path}")

def make_json_serializable(obj):
    """
    Recursively convert an object to a JSON-serializable format.
    """

    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(make_json_serializable(v) for v in obj)
    elif isinstance(obj, set):
        return {make_json_serializable(v) for v in obj}
    elif hasattr(obj, "__dict__"):
        return make_json_serializable(vars(obj))
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj