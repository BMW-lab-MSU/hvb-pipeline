# Hyperspectral Datasets (Not Included in Repository)

This folder is intended to store hyperspectral benchmark datasets used for
clustering, virtual band generation, and classification experiments.  
**The actual datasets are *not* included in this repository** due to size and licensing restrictions.

Supported/expected datasets:

| Dataset        | Format Examples                        | Typical Files Expected Here |
|----------------|------------------------------------------|------------------------------|
| Botswana       | `.mat`, `.hdr`, `.png`                  | `Botswana.mat`, `Botswana_gt.mat` |
| Indian Pines   | `.mat`, `.hdr`, `.png`                  | `IndianPines.mat`, `IndianPines_gt.mat` |
| Pavia University / Pavia Centre | `.mat`, `.hdr`, `.png` | `Pavia.mat`, `Pavia_gt.mat` |


## 📁 Folder Purpose

This directory is referenced by:

- `main.py` for running full experiments
- `HyperspectralData` class for loading `.hdr` and `.mat` files
- Clustering and merging modules for generating virtual bands

Place your datasets here before running experiments.


## 📥 Dataset Download Link

Download the datasets from the public hyperspectral remote sensing collection:

🔗 **https://www.ehu.eus/ccwintco/index.php?title=Hyperspectral_Remote_Sensing_Scenes**

This page hosts links to:
- Botswana
- Indian Pines
- Pavia University / Pavia Centre
- Salinas
- KSC
- …and other common HSI benchmarks


## 📌 Expected Structure
```
data/
├── Botswana.mat
├── Botswana_gt.mat
├── IndianPines.mat
├── IndianPines_gt.mat
├── Pavia.mat
├── Pavia_gt.mat
└── README.md ← (this file)
```

If you organize files differently, update paths in `main.py` accordingly.

## ⚠️ Note

These datasets may have usage conditions depending on the source.
If you redistribute or publish results, please check dataset licensing terms.