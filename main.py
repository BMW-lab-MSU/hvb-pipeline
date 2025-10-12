from src.hyperspectral_data import HyperspectralData
from src.band_clustering import GroupBands
from src.band_merging import MergeBands
from src.models import Model
import pandas as pd
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

def main():
    # -----------------------------
    # Experiment configuration
    # -----------------------------
    data_path = "data/Botswana.mat"
    mask_path = "data/Botswana_gt.mat"
    data_format = 'mat'
    normalize_method = 'minmax'

    clustering_methods = ['composite', 'efdpc', 'umrmr']
    merge_methods = ['entropy', 'inverse_redundancy', 'pca', 'uniform']
    model_list = ['knn', 'random_forest']

    n_clusters = 50
    random_state = 11
    weights = (10, 20)  # Used for composite clustering

    # -----------------------------
    # Manual path for results
    # -----------------------------
    results_path = "BOT_test.csv"  # Current directory
    # Only create the directory if there is one
    dir_path = os.path.dirname(results_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    # -----------------------------
    # Load hyperspectral data
    # -----------------------------
    print("Loading data...")
    dataset = HyperspectralData(
        data_path, mask_path=mask_path, data_format=data_format, normalize=normalize_method)
    data_flat, mask_flat = dataset.flatten_data()

    # -----------------------------
    # Loop over clustering methods
    # -----------------------------
    for clustering_method in clustering_methods:
        print(f"\n=== Clustering Method: {clustering_method.upper()} ===")
        grouping = GroupBands(
            data=data_flat,
            clustering_method=clustering_method,
            n_clusters=n_clusters,
            random_state=random_state,
            weights=weights
        )
        band_groups = grouping.get_groups()

        # -----------------------------
        # Loop over merge methods
        # -----------------------------
        for merge_method in merge_methods:
            print(f"\nMerge Method: {merge_method.upper()} ...")
            merger = MergeBands(
                data=data_flat,
                groups=band_groups,
                method=merge_method
            )
            virtual_bands = merger.merge()
            
            # Skip if merge produced no bands
            if virtual_bands.shape[1] == 0:
                print(f"Skipping {clustering_method} + {merge_method}: no bands to train on.")
                continue

            print(f"Virtual band matrix shape: {virtual_bands.shape}")

            # -----------------------------
            # Train models in parallel
            # -----------------------------
            futures = []
            with ThreadPoolExecutor() as executor:
                for model_type in model_list:
                    futures.append(
                        executor.submit(
                            train_model,
                            model_type, virtual_bands, mask_flat,
                            clustering_method, merge_method, virtual_bands.shape[1],
                            results_path, random_state
                        )
                    )
                for future in as_completed(futures):
                    # Catch exceptions
                    try:
                        future.result()
                    except Exception as e:
                        print(f"Error in model training: {e}")

    print(f"\nAll experiments complete. Results saved to {results_path}")


def train_model(model_type, data, mask, clustering_method, merge_method, num_bands, results_path, random_state):
    print(f"Training model: {model_type.upper()} ...")
    model = Model(
        data=data,
        mask=mask,
        model_type=model_type,
        random_state=random_state
    )
    metrics, y_test, predictions = model.train_and_evaluate()

    # Prepare result row
    result_row = {
        'Model': model_type,
        'Clustering': clustering_method,
        'Merge Method': merge_method,
        'Num Bands': num_bands,
        'Accuracy': metrics['accuracy'],
        'F1': metrics['f1'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall']
    }

    save_results(result_row, results_path)


def save_results(row_dict, save_path):
    df = pd.DataFrame([row_dict])
    if not os.path.isfile(save_path):
        df.to_csv(save_path, index=False)
        print(f"Results file created at {save_path}")
    else:
        df.to_csv(save_path, mode='a', header=False, index=False)
        print(f"Results appended to {save_path}")


if __name__ == "__main__":
    main()