from src.hyperspectral_data import HyperspectralData
from src.band_clustering import GroupBands
from src.band_merging import MergeBands
from src.models import Model
import pandas as pd
import os

def main():
    # Experiment configuration
    data_path = "data/Botswana.mat"
    mask_path = "data/Botswana_gt.mat"
    data_format = 'mat'
    normalize_method = 'minmax'

    clustering_method = 'efdpc'
    weights = (10, 20)  # Used for composite clustering
    n_clusters = 50
    random_state = 11
    merge_method = 'nomerge'

    # Output CSV to save results
    results_path = "experiment_results_BOT.csv"


    # Load hyperspectral data
    dataset = HyperspectralData(
        data_path, mask_path=mask_path, data_format=data_format, normalize=normalize_method)
    data_flat, mask_flat = dataset.flatten_data() 

    # Band clustering
    print("Grouping...")
    grouping = GroupBands(
        data=data_flat,
        clustering_method=clustering_method,
        n_clusters=n_clusters,
        random_state=random_state,
        weights=weights
    )
    band_groups = grouping.get_groups()

    if merge_method == 'nomerge':
        # select top k bands without clustering
        band_centers = grouping.get_band_centers()
        virtual_bands = data_flat[:,band_centers]
        print("NO MERGE")
    else:
        # Band merging
        print("Merging...")
        merger = MergeBands(
            data=data_flat,
            groups=band_groups,
            method=merge_method
        )
        virtual_bands = merger.merge()

    print(f"Virtual band matrix shape: {virtual_bands.shape}")

    # Define models to train
    model_list = ['svm', 'knn', 'random_forest']

    # model_list = ['knn']
    
    # Loop through each model
    for model_type in model_list:
        print(f"\nTraining model: {model_type.upper()}")
        model = Model(
            data=virtual_bands,
            mask=mask_flat,
            model_type=model_type,
            random_state=random_state
        )
        metrics, y_test, predictions = model.train_and_evaluate()
        
        # Prepare result row with all metadata
        result_row = {
            'Model': model_type,
            'Clustering': clustering_method,
            'Merge Method': merge_method,
            'Num Bands': n_clusters,
            'Accuracy': metrics['accuracy'],
            'F1': metrics['f1'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall']
        }

        # Save to CSV (append mode)
        save_results(result_row, results_path)

        # model.plot_confusion_matrix(y_test, predictions)

    print(f"\nAll experiments complete. Results saved to {results_path}")

def save_results(row_dict, save_path):
    """
    Append results to a CSV file.
    """
    df = pd.DataFrame([row_dict])

    if not os.path.isfile(save_path):
        df.to_csv(save_path, index=False)
        print(f"Results file created at {save_path}")
    else:
        df.to_csv(save_path, mode='a', header=False, index=False)
        print(f"Results appended to {save_path}")

if __name__ == "__main__":
    main()