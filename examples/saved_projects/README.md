# Snapshot of the existing dashboard projects

`catalog.json` lists eight complete project backups exported from the author's local dashboard. The `.zip` files include each project's saved dataset, manifest, model versions, predictions, cached explanations and any review data. Their SHA-256 hashes are checked before import.

`docker compose up --build -d` imports these backups on first startup. For a Python installation, run `python scripts/load_saved_projects.py`. The importer does not rerun model training; it validates each backup and restores the stored results. It records successful imports in the project's storage directory so that a restart does not create duplicates. Imported project IDs differ from the original IDs; the project contents and version order are preserved.

The eight backups include two snapshots with the same `progressive_digits_cnn_evolution` display name (8 and 9 versions). This matches the source library. A fresh installation contains 8 projects and 61 model versions. New uploads or project deletions in the teacher's copy do not change this GitHub snapshot.

These files contain Python `.joblib` models. Only import them into an environment where the source repository is trusted. [Deployment instructions](../../docs/TEACHER_LOCAL_DEPLOYMENT.md) describe the full workflow.

Dataset provenance: the handwritten digits use [MNIST](https://keras.io/api/datasets/mnist/) (Creative Commons Attribution-Share Alike 3.0, credited to Yann LeCun and Corinna Cortes); the image object examples use [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) (Alex Krizhevsky, Vinod Nair and Geoffrey Hinton; cite Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009). The breast cancer example derives from scikit-learn's breast cancer dataset; the Friedman regression data are synthetic; the Wine example derives from scikit-learn's Wine dataset.
