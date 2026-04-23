"""
main.py — Full Virtual Band Experiment Runner
---------------------------------------------

Runs the full pipeline for one dataset:

    1. Load hyperspectral data and mask
    2. Flatten data
    3. Remove unlabeled/background pixels
    4. Cluster spectral bands
    5. Merge grouped bands into virtual bands
    6. Save group memberships + weights
    7. Train classifiers on virtual bands
    8. Save classification metrics

Expected project structure:
    src/
        hyperspectral_data.py
        band_clustering.py
        band_merging.py
        models.py

Run:
    python main.py
"""

import os
import json
import threading
import numpy as np
import pandas as pd

from src.hyperspectral_data import HyperspectralData
from src.band_clustering import GroupBands
from src.band_merging import MergeBands
from src.models import Model


def main():
    # -----------------------------
    # Experiment configuration
    # -----------------------------
    dataset_name = "Botswana"

    data_path = "data/Botswana.mat"
    mask_path = "data/Botswana_gt.mat"
    data_format = "mat"
    normalize_method = "minmax"

    clustering_methods = ["kmeans", "agglomerative", "spectral", "efdpc", "umrmr"]
    merge_methods = ["entropy", "inverse_redundancy", "pca", "uniform"]
    model_list = ["knn", "random_forest"]   # can add "svm"

    n_clusters_list = [50, 40, 30, 20, 10, 5]
    random_state = 11

    # Number of jobs for clustering/model internals
    # Keep this conservative if you are already parallelizing elsewhere
    n_jobs_grouping = -1
    n_jobs_model = -1

    # -----------------------------
    # Threading controls
    # -----------------------------
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    # -----------------------------
    # Output paths
    # -----------------------------
    out_dir = f"results_{dataset_name.lower()}"
    os.makedirs(out_dir, exist_ok=True)

    classification_csv_path = os.path.join(
        out_dir, f"{dataset_name}_classification_results.csv"
    )
    weights_summary_csv_path = os.path.join(
        out_dir, f"{dataset_name}_groups_weights_summary.csv"
    )
    weights_detail_json_path = os.path.join(
        out_dir, f"{dataset_name}_groups_weights_detail.json"
    )

    # -----------------------------
    # Load data
    # -----------------------------
    print("Loading data...")
    dataset = HyperspectralData(
        data_path=data_path,
        mask_path=mask_path,
        data_format=data_format,
        normalize=normalize_method,
    )

    data_flat, mask_flat = dataset.flatten_data()
    n_samples_total, n_bands_total = data_flat.shape

    print(f"Loaded dataset: {dataset_name}")
    print(f"Total samples: {n_samples_total}")
    print(f"Total bands:   {n_bands_total}")

    if mask_flat is None:
        raise ValueError("Mask is required for classification, but no mask was loaded.")

    # -----------------------------
    # Remove background / unlabeled pixels
    # -----------------------------
    valid_idx = mask_flat > 0
    data_labeled = data_flat[valid_idx]
    mask_labeled = mask_flat[valid_idx]

    print(f"Labeled samples used for classification: {data_labeled.shape[0]}")
    print(f"Unique class labels: {np.unique(mask_labeled)}")

    # -----------------------------
    # Reset old classification file
    # -----------------------------
    if os.path.isfile(classification_csv_path):
        os.remove(classification_csv_path)

    # Lock for safe CSV appends if you later parallelize model runs
    csv_lock = threading.Lock()

    # -----------------------------
    # Containers for weight outputs
    # -----------------------------
    summary_rows = []
    detail = {
        "dataset_name": dataset_name,
        "data_path": data_path,
        "mask_path": mask_path,
        "data_format": data_format,
        "normalize": normalize_method,
        "n_samples_total": int(n_samples_total),
        "n_samples_labeled": int(data_labeled.shape[0]),
        "n_bands_total": int(n_bands_total),
        "results": [],
    }

    # -----------------------------
    # Sweep experiment settings
    # -----------------------------
    for n_clusters in n_clusters_list:
        print("\n==============================")
        print(f"Running n_clusters = {n_clusters}")
        print("==============================")

        for clustering_method in clustering_methods:
            print(f"\n=== Clustering Method: {clustering_method.upper()} ===")

            try:
                grouping = GroupBands(
                    data=data_labeled,
                    clustering_method=clustering_method,
                    n_clusters=n_clusters,
                    random_state=random_state,
                    n_jobs=n_jobs_grouping,
                )

                groups = grouping.get_groups()
                centers = grouping.get_band_centers()

            except Exception as e:
                print(
                    f"Clustering failed for {clustering_method}, "
                    f"n_clusters={n_clusters}: {e}"
                )
                continue

            for merge_method in merge_methods:
                print(f"\nMerge Method: {merge_method.upper()} ...")

                try:
                    merger = MergeBands(
                        data=data_labeled,
                        groups=groups,
                        method=merge_method,
                    )

                    virtual_bands, weights_by_group = merger.merge(
                        return_weights=True,
                        return_band_indices=True,
                    )

                except Exception as e:
                    print(
                        f"Merge failed for {clustering_method} + {merge_method} "
                        f"(n_clusters={n_clusters}): {e}"
                    )
                    continue

                if virtual_bands.ndim != 2 or virtual_bands.shape[1] == 0:
                    print(
                        f"Skipping {clustering_method} + {merge_method}: "
                        "no virtual bands produced."
                    )
                    continue

                print(f"Virtual band matrix shape: {virtual_bands.shape}")

                # -----------------------------
                # Save group / weight info
                # -----------------------------
                groups_out = {}

                for group_id, info in weights_by_group.items():
                    group_id_int = int(group_id)

                    band_list = [int(b) for b in info.get("bands", [])]
                    weights = np.asarray(
                        info.get("weights", np.array([], dtype=np.float32)),
                        dtype=np.float32,
                    )
                    weight_list = [float(w) for w in weights.tolist()]

                    center_band = None
                    if centers is not None:
                        try:
                            if group_id_int < len(centers):
                                center_band = int(centers[group_id_int])
                        except Exception:
                            center_band = None

                    groups_out[group_id_int] = {
                        "center": center_band,
                        "bands": band_list,
                        "weights": weight_list,
                    }

                    summary_rows.append({
                        "Dataset": dataset_name,
                        "Clustering": clustering_method,
                        "MergeMethod": merge_method,
                        "n_clusters": int(n_clusters),
                        "group_id": group_id_int,
                        "group_size": int(len(band_list)),
                        "center_band": center_band,
                    })

                detail["results"].append({
                    "Dataset": dataset_name,
                    "Clustering": clustering_method,
                    "MergeMethod": merge_method,
                    "n_clusters": int(n_clusters),
                    "num_virtual_bands": int(virtual_bands.shape[1]),
                    "groups": groups_out,
                })

                # -----------------------------
                # Classification
                # -----------------------------
                for model_type in model_list:
                    try:
                        train_model(
                            model_type=model_type,
                            data=virtual_bands,
                            mask=mask_labeled,
                            clustering_method=clustering_method,
                            merge_method=merge_method,
                            num_bands=virtual_bands.shape[1],
                            n_clusters=n_clusters,
                            results_path=classification_csv_path,
                            random_state=random_state,
                            n_jobs_model=n_jobs_model,
                            csv_lock=csv_lock,
                        )
                    except Exception as e:
                        print(
                            f"Model training failed for {model_type} with "
                            f"{clustering_method} + {merge_method} "
                            f"(n_clusters={n_clusters}): {e}"
                        )

    # -----------------------------
    # Save outputs
    # -----------------------------
    print("\nSaving weight/group outputs...")

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(weights_summary_csv_path, index=False)

    with open(weights_detail_json_path, "w") as f:
        json.dump(detail, f, indent=2)

    print("\nAll experiments complete.")
    print(f"Classification results: {classification_csv_path}")
    print(f"Weights summary:         {weights_summary_csv_path}")
    print(f"Weights detail:          {weights_detail_json_path}")


def train_model(
    model_type,
    data,
    mask,
    clustering_method,
    merge_method,
    num_bands,
    n_clusters,
    results_path,
    random_state,
    n_jobs_model,
    csv_lock,
):
    """
    Train one model and append results to the classification CSV.
    """
    print(f"Training model: {model_type.upper()} ...")

    model = Model(
        data=data,
        mask=mask,
        model_type=model_type,
        random_state=random_state,
        cuda=False,
        n_jobs=n_jobs_model,
    )

    metrics, y_test, predictions = model.train_and_evaluate()

    result_row = {
        "Model": model_type,
        "Clustering": clustering_method,
        "Merge Method": merge_method,
        "n_clusters": int(n_clusters),
        "Num Bands": int(num_bands),
        "Accuracy": float(metrics["accuracy"]),
        "F1": float(metrics["f1"]),
        "Precision": float(metrics["precision"]),
        "Recall": float(metrics["recall"]),
    }

    save_results(result_row, results_path, csv_lock)


def save_results(row_dict, save_path, csv_lock):
    """
    Append one experiment result row to CSV.
    """
    df = pd.DataFrame([row_dict])

    with csv_lock:
        if not os.path.isfile(save_path):
            df.to_csv(save_path, index=False)
            print(f"Results file created at {save_path}")
        else:
            df.to_csv(save_path, mode="a", header=False, index=False)
            print(f"Results appended to {save_path}")


if __name__ == "__main__":
    main()