# Bundled project timelines

These are trusted, reproducible demo bundles for the interactive dashboard. Run `python scripts/load_example_projects.py` from the repository root after installing the package, or use `docker compose up --build -d` to import all three automatically.

| Folder | Dataset | Model lineage |
| --- | --- | --- |
| `image_classification/official_mnist_cnn_9/` | Official MNIST test split, 10,000 images | Nine related CNN designs, each trained 20 epochs; parent and changes in `TIMELINE_GUIDE.json` |
| `tabular_classification/breast_cancer_boosting_9/` | Breast cancer classification, 171 held-out rows | Nine `GradientBoostingClassifier` checkpoints with increasing stages |
| `regression/friedman_boosting_9/` | Synthetic Friedman regression, 300 held-out rows | Nine `GradientBoostingRegressor` checkpoints with increasing stages |

Each folder contains the fixed `samples.csv`, `manifest.json`, numbered `.joblib` models and `TIMELINE_GUIDE.json`. The image example also contains `images.zip`. All test rows for a project are shared across its nine versions. The importer saves prediction snapshots and short version notes in the local project store.

The MNIST timeline records a staged design experiment. Validation data chose checkpoints and parent designs; the official test split was used for the final comparison. The tree timelines are synthetic demonstrations rather than records of historical releases. A later version can perform worse than its predecessor.

Only load `.joblib` files from sources you trust. They are Python serialization files and can execute code while loading.
