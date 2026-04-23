# 🌐 Hyperspectral Virtual Bands Pipeline
Unsupervised band grouping → virtual band generation → downstream classification

This repository contains an end-to-end pipeline for hyperspectral band
reduction and virtual band synthesis. The workflow clusters spectrally
similar bands, merges them into representative **virtual bands**, and
evaluates their usefulness in downstream classification tasks.

---

## 📄 Related Publications (Cite This Work)

### Journal Paper
**Cluster-Based Virtual Band Construction for Hyperspectral Classification: Merging Strategies and Spectral Interpretability**
Ethan M. Glenn, Mahmad Isaq Karankot, Bradley M. Whitaker
*Citation pending official publication*

### Master's Thesis
**Cluster-Based Virtual Band Construction for Hyperspectral Classification**
Ethan M. Glenn
Montana State University, May 2026
*Citation pending official publication*

### Conference Paper
**Virtual band construction for dimensionality reduction in hyperspectral image classification**
Ethan M. Glenn, Mahmad Isaq Karankot, Bradley M. Whitaker
SPIE Future Sensing Technologies 2025 — DOI: 10.1117/12.3074925
https://doi.org/10.1117/12.3074925

### 📌 BibTeX

```bibtex
@inproceedings{10.1117/12.3074925,
  author       = {Ethan M. Glenn and Mahmad Isaq Karankot and Bradley M. Whitaker},
  title        = {{Virtual band construction for dimensionality reduction in hyperspectral image classification}},
  booktitle    = {SPIE Future Sensing Technologies 2025},
  editor       = {Osamu Matoba and Joseph A. Shaw and Christopher R. Valenta},
  organization = {International Society for Optics and Photonics},
  publisher    = {SPIE},
  volume       = {13710},
  pages        = {137100H},
  year         = {2025},
  doi          = {10.1117/12.3074925},
  url          = {https://doi.org/10.1117/12.3074925},
  keywords     = {Hyperspectral Imaging, Image Classification, Machine Learning,
                  Dimensionality Reduction, Band Selection}
}
```

---

## 🚀 Pipeline Overview

```
HyperspectralData          → Load + normalize + flatten
      ↓
GroupBands                 → Unsupervised clustering to form band groups
      ↓
MergeBands                 → Merge groups into virtual bands
      ↓
Model                      → Train & evaluate classifiers
```

---

## 📂 Repository Structure

```
.
├── data/                          # Place downloaded data here (not included in repo)
├── results_classification/        # Generated outputs
│   ├── Botswana_results.csv
│   ├── BOT_groups_weights_detail.json
│   ├── BOT_groups_weights_summary.csv
│   ├── Indian_pines_results.csv
│   ├── IP_groups_weights_detail.json
│   ├── IP_groups_weights_summary.csv
│   ├── Montana_results.csv
│   ├── mt_agglo_groups_weights_detail.json
│   ├── mt_agglo_groups_weights_summary.csv
│   ├── mt_spectral_groups_weights_detail.json
│   ├── mt_spectral_groups_weights_summary.csv
│   ├── mt_umrmr_groups_weights_detail.json
│   ├── mt_umrmr_groups_weights_summary.csv
│   ├── Pavia_results.csv
│   ├── PAV_groups_weights_detail.json
│   └── PAV_groups_weights_summary.csv
├── src/                           # Core modules
│   ├── hyperspectral_data.py
│   ├── band_clustering.py
│   ├── band_merging.py
│   └── models.py
├── main.py                        # Experiment runner
└── README.md                      # This file
```

---

## 📥 Dataset Download

Datasets are not included due to licensing. Download the benchmark datasets here:

🔗 https://www.ehu.eus/ccwintco/index.php?title=Hyperspectral_Remote_Sensing_Scenes

Expected files in the `data/` folder:
- `Botswana.mat` and `Botswana_gt.mat`
- `Indian_pines_corrected.mat` and `Indian_pines_gt.mat`
- `Pavia.mat` and `Pavia_gt.mat`

The Montana dataset is not publicly available. Contact Dr. Bradley Whitaker (bradley.whitaker1@montana.edu) for access.

---

## ⚙️ Supported Methods

### Clustering Algorithms
| Method | Description |
|---|---|
| K-Means | Euclidean distance-based partitioning |
| Spectral | Graph affinity via nearest-neighbors kernel |
| Agglomerative | Hierarchical Ward linkage |
| E-FDPC | Entropy-based fast density peak clustering |
| UMRMR | Unsupervised max-relevance min-redundancy |

### Merging Strategies
| Method | Description |
|---|---|
| Uniform | Equal weight to all cluster members |
| Entropy | Weight proportional to Shannon entropy |
| Inverse Redundancy | Weight inversely proportional to inter-band correlation |
| PCA | Weight by first principal component loading |

### Classifiers
- Random Forest (RF)
- k-Nearest Neighbors (KNN)

---

## ▶️ Running Experiments

```bash
python main.py
```

Results are written to the `results_classification/` folder as CSV files
(classification metrics) and JSON files (cluster group compositions and
band weights).

---

## 📌 Notes

- Experiments were run across six reduction targets: k ∈ {5, 10, 20, 30, 40, 50}
- All results reported in the associated publications use an 80/20 train-test split
- Current models are CPU-based; CUDA flag is retained for future expansion
- Parallel computation is handled via `joblib` for clustering and `ThreadPoolExecutor` for classification

---

## 📬 Contact

For questions, contributions, or collaboration:
📧 ethn0915@gmail.com