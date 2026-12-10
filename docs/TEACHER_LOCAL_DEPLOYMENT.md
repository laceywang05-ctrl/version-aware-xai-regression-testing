# Deploy the interactive dashboard

The Python service powers project creation, version uploads, comparisons and saved reviews. GitHub Pages can display a static report, but cannot run this interactive backend.

## Run with Docker Compose

From a clone of this repository, run:

```bash
docker compose up --build -d
```

Open <http://127.0.0.1:8000/>. The first build downloads the Python dependencies and CPU PyTorch, so it may take several minutes. On first startup the service imports three bundled, trusted example projects. Saved projects live in the named `projects` volume and survive container restarts and image rebuilds. Running the import again skips existing projects with the same example name.

```bash
docker compose logs -f dashboard
docker compose down
```

The Compose port is bound to `127.0.0.1` on the host. To use it from another computer, put the service behind an authenticated reverse proxy or use an SSH tunnel. **Do not expose the current upload endpoint directly to the public internet:** `.joblib` deserialization can execute code, and this prototype does not isolate or authenticate uploaders. The image is deployable for a trusted user or trusted network; accepting arbitrary public uploads requires a separate security design.

## Run without Docker

Python 3.11 or 3.13 is recommended. On macOS or Linux:

```bash
git clone https://github.com/laceywang05-ctrl/version-aware-xai-regression-testing.git
cd version-aware-xai-regression-testing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[neural]'
python scripts/load_example_projects.py
MPLCONFIGDIR=/tmp/xai-matplotlib-cache python -m xai_regression serve
```

Open <http://127.0.0.1:8000/>. On Windows, activate with `.venv\Scripts\activate`. If port 8000 is occupied, add `--port 8001` and open `http://127.0.0.1:8001/`. Do not open `dashboard/index.html` with `file://`; it needs the Python API. The example importer stores projects under `artifacts/projects` by default, so keep that directory when updating the code.

## Included project groups

| Group | Project | Versions | Shared evaluation data | What to inspect |
| --- | --- | ---: | --- | --- |
| Image classification | MNIST CNN evolution | 9 | 10,000 official test digits | Accuracy timeline, class changes, Grad-CAM maps |
| Tabular classification | Breast cancer tree evolution | 9 | 171 fixed held-out samples | Accuracy and class errors, Tree SHAP and LIME |
| Regression | Friedman regression tree evolution | 9 | 300 fixed held-out samples | MAE timeline, target-range errors, feature rankings |

The files are under [`examples/projects/`](../examples/projects/README.md), separated by task. Each bundle contains `samples.csv`, `manifest.json`, `TIMELINE_GUIDE.json`, and numbered `.joblib` models. The MNIST bundle also includes `images.zip`. The MNIST versions were each trained for 20 epochs and selected using validation data; they are a staged design study, not nine historical releases. The tree examples extend one ensemble by increasing its number of boosting stages. All versions in a project are evaluated against the same labelled rows.

You can import only one group with `python scripts/load_example_projects.py --name 'MNIST CNN evolution'`. Use `--projects-dir /path/to/store` to import into a different project store. Running the command again skips a project with the same name.

## Upload your own versions

Create a project with a labelled CSV, matching manifest and at least one trusted `.joblib` model. The model must accept the exact feature columns and order in the manifest and implement `predict()`. Append later versions to the same project; comparison uses its saved fixed dataset. Classification confidence requires `predict_proba()`. Image projects also need `images.zip` when the manifest has an `image_column`. See [dashboard/README.md](../dashboard/README.md) for detailed file limits and supported explanation methods.

To preserve an installation, back up its `projects` volume or export individual project backups from the UI. A fresh clone contains the example source files, not anyone's private uploaded projects or review notes.
