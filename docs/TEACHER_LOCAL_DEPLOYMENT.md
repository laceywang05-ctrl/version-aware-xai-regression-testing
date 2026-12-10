# Run the same interactive dashboard with the saved projects

This repository includes a snapshot of the eight projects already saved in the author's local dashboard: their datasets, manifests, model files, prediction snapshots, explanations, version names, and saved review records (if present). The teacher gets an independent copy and can use the same project pages, upload new versions, compare models, inspect classes and samples, run explanations, and export backups. Changes made after this snapshot on either computer do not synchronize automatically.

The interactive website requires the Python backend. GitHub Pages cannot accept model uploads or store project updates.

## Option A: Docker Desktop (recommended)

Prerequisites: access to this GitHub repository, Git, Docker Desktop with Compose, several gigabytes of free space for the image and Python dependencies, and a supported computer for Docker Desktop. Start Docker Desktop and wait until its engine is running.

Open Terminal (macOS/Linux) or PowerShell (Windows) and run these commands **one line at a time**:

```bash
git clone https://github.com/laceywang05-ctrl/version-aware-xai-regression-testing.git
cd version-aware-xai-regression-testing
docker compose up --build -d
docker compose ps
```

Open **http://127.0.0.1:8000/** in a browser on that same computer. The first build downloads a CPU version of PyTorch and the other Python dependencies; it may take several minutes. `docker compose ps` should show `dashboard` as running. The startup command checks and imports the eight saved project backups on first run. Wait for that import to finish before using the page; inspect its output with:

```bash
docker compose logs -f dashboard
```

Use `Ctrl+C` to stop following the logs; the website keeps running. The logs should list eight `imported` projects on the first run. On later starts they should say `previously seeded`.

### Confirm the projects are present

On the website, choose **Open an existing project**. The library should show eight entries, including:

| Project shown in the library | Versions | What to demonstrate |
| --- | ---: | --- |
| Official MNIST CNN evolution (9 versions, 20 epochs) | 9 | Accuracy timeline, class results, sample histories and Grad-CAM |
| CIFAR-10 CNN checkpoint study (9 models) | 9 | CNN checkpoint timeline and Grad-CAM comparison |
| CIFAR-10 CNN Grad-CAM demo | 2 | A shorter image explanation comparison |
| Breast cancer tree model timeline (SHAP + LIME) | 9 | Tree SHAP and LIME feature rankings |
| Friedman nonlinear regression timeline (9 versions) | 9 | MAE and error changes across versions |
| Wine multiclass logistic timeline (LIME) | 6 | Multiclass LIME example |
| progressive_digits_cnn_evolution | 9 | A 9-version small Digits CNN timeline |
| progressive_digits_cnn_evolution | 8 | An earlier 8-version snapshot of that timeline |

The last two entries have the same display name because both were present in the author's local library. Their version counts distinguish them. Open **Official MNIST CNN evolution** first for the fullest demonstration. The project has the same fixed test set and saved results as the author's copy. Choose **View results** to inspect model comparisons and explanation history.

To check the count from the terminal:

```bash
docker compose exec dashboard python -c "from xai_regression.projects import ProjectStore; p=ProjectStore('/app/artifacts/projects').list_projects(); print(len(p), 'projects,', sum(len(x['versions']) for x in p), 'versions')"
```

Expected output: `8 projects, 61 versions` before the teacher adds anything.

### Upload a new version and keep it

1. Open a project, such as **Breast cancer tree model timeline (SHAP + LIME)**.
2. Click **Upload version**. Select a **trusted** `.joblib` model trained for the same project dataset and exact feature layout. The saved dataset and manifest are already in the project; they do not need to be uploaded again.
3. Optionally enter a short version note describing which earlier version the new model changes.
4. Submit the model. It appears as the next numbered version and is evaluated on the project's fixed labelled samples.
5. Open **View results** to compare it with any earlier saved version. The model and its results remain in the teacher's Docker volume after a normal restart.

The bundled example ZIP files are complete **project backups**, not individual `.joblib` uploads. If the teacher wants to try adding a version using one of the repository's existing model files, use a `.joblib` inside the matching folder under `examples/projects/`; uploading the same checkpoint again is a workflow test, not a new scientific result. In routine work, upload a newly trained model that matches that project.

### Stop, restart, and preserve data

```bash
docker compose down
docker compose up -d
```

The named `projects` volume retains the eight imported projects and any changes made by the teacher. **Do not run `docker compose down -v`** if those changes should be kept; `-v` deletes the volume. To move a project to another installation, use the website's **Download complete project backup** and **Restore a project backup** actions. The teacher's new changes are stored locally, not pushed back to this GitHub repository.

## Option B: Python without Docker

Python 3.11 or 3.13 is recommended. From the cloned repository on macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[neural]'
python scripts/load_saved_projects.py
MPLCONFIGDIR=/tmp/xai-matplotlib-cache python -m xai_regression serve
```

On Windows, use `.venv\Scripts\activate` and omit the `MPLCONFIGDIR=...` prefix. The default address is **http://127.0.0.1:8000/**. Python stores projects in `artifacts/projects`; back up that directory before removing the clone. Running `load_saved_projects.py` again does not create duplicates. Use `--projects-dir /path/to/store` if a different storage location is needed.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `docker: command not found` | Install Docker Desktop, restart the terminal and confirm `docker compose version`. |
| Docker engine is unavailable | Launch Docker Desktop and wait for it to report that the engine is running. |
| Port 8000 is already in use | Edit the left side of `127.0.0.1:8000:8000` in `compose.yaml` to `127.0.0.1:8001:8000`; use `http://127.0.0.1:8001/`. For Python, add `--port 8001`. |
| Page does not load | Run `docker compose ps` and `docker compose logs dashboard`; wait for the initial imports to finish. Do not open `dashboard/index.html` via `file://`. |
| Fewer than eight projects | Check `docker compose logs dashboard` for an import error. The project ZIPs and `catalog.json` must be present under `examples/saved_projects/`. |
| A project audit says `limited` | Older saved explanation caches lack a creation-time SHA-256. This is a recorded provenance limit, not a missing model or failed prediction check. |
| New model fails validation | Check that it uses the same training feature order, preprocessing and task as the saved project's manifest. |

## Access and safety

Compose binds the website to `127.0.0.1`, so it is accessible on the teacher's own computer. It has no user accounts or automatic cross-computer sync. To make it available to other people, a separate authenticated deployment design is needed. Never expose the current upload endpoint directly to arbitrary public users: loading `.joblib` can execute Python code. Only upload models from trusted sources. The included bundles were exported from the author's local demonstration projects and are intended for this trusted deployment.

The exact project backups are in [`examples/saved_projects/`](../examples/saved_projects/README.md). Separate ready-to-upload model timelines are in [`examples/projects/`](../examples/projects/README.md). Dataset sources and attribution are recorded with those examples.
