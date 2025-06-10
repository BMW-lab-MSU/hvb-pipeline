from src.hyperspectral_data import HyperspectralData
from src.band_clustering import GroupBands

def main():
    data_path = "data/Indian_pines_corrected.mat"
    mask_path = "data/Indian_pines_gt.mat"
    n_clusters = 50
    random_state = 11
    clustering_method = 'efdpc'
    weights = (0.0, 0.0, 0.0, 1.0) # optional for composite
    dataset = HyperspectralData(data_path, mask_path=mask_path, data_format='mat',normalize='zscore')

    # Flatten the data and mask
    data_flat, mask_flat = dataset.flatten_data()

    print(f"Data shape (flattened): {data_flat.shape}")
    print(f"Mask shape (flattened): {mask_flat.shape if mask_flat is not None else 'No mask loaded'}")

    print(f"{data_flat[1:10,1:10]}")

    grouping = GroupBands(data=data_flat, clustering_method=clustering_method, n_clusters=n_clusters, random_state=random_state, weights=weights)
    band_groups = grouping.get_band_centers()

    print(f"{band_groups}")
    #for group_id, band_indices in band_groups.items():
     #   print(f"Group {group_id}: {band_indices}")

if __name__ =="__main__":
    main()