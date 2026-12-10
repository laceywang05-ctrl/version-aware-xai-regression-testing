# Dashboard prototype

This local static dashboard presents the unified SHAP and LIME report without
uploading experiment data to an external service.

From the repository root, run:

```bash
python -m http.server 8000 --directory dashboard
```

Then open <http://localhost:8000>. The page initially uses the bundled example
report. Use **Load report JSON** to select
`artifacts/experiment_08_unified_report/reports/summary.json` after generating a
new report.

Opening `index.html` directly is not recommended because browsers may block the
example JSON request for local files.

To serve the latest generated unified report automatically, run:

```bash
PYTHONPATH=src python -m xai_regression serve
```

The local server exposes the selected report and the upload/project APIs. It
binds to `127.0.0.1` by default and does not upload data externally.

## Saved projects and model timeline

Run `PYTHONPATH=src python -m xai_regression serve` and open the dashboard.
The home page has **Create a project** and **Open an existing project**. The
project library searches saved timelines by name, dataset, or model. Opening a
project shows the version performance chart immediately, with hover details for
each saved model. **Version details** opens an aligned model history with upload
times. **Upload version** opens the saved-project upload form. **View results**
opens four result categories; each category leads to focused analysis pages.
The reference and candidate selectors accept any two distinct saved versions,
including a newer reference against an older candidate. The home page also links to a
separate one-off comparison that does not save a project.
In the project library, **More → Delete project** moves a project and all its
saved files to `artifacts/projects/.trash/<project-id>/`. It disappears from the
active list and can be restored under **More filters and project tools →
Recently deleted projects**. No model is rerun during restoration.

Use **Create a project** once to supply its name, task, labelled CSV,
manifest, optional image ZIP, and first trusted `.joblib` model. The server
also accepts multiple historical models at creation. Review their displayed
V2, V3, … order and use the arrow buttons to correct it before submitting.
Every model is evaluated on the fixed dataset before the project is saved, so
an incompatible historical model does not create a partial project. The server
stores the files and prediction snapshots under `artifacts/projects/<project-id>/`
outside the dashboard's static web root. The `artifacts/` directory is ignored
by Git. Later, choose the same project and upload one or more new trusted
`.joblib` models in version order. The server checks every model against the
saved CSV before appending the batch; if one fails, none of that batch is saved.
The total request size is limited to 200 MB by the local server.
Restarting the local server preserves the project history.
Expand **Check evidence across saved projects** to run an on-demand integrity
check over every saved project. The board shows failed, limited and verified
counts; filter by status or task, search names or IDs, and open a project's
detailed checks. Download the full JSON or a CSV of the currently filtered
rows. A damaged project's metadata is reported without stopping checks of the
other projects. This board does not load or execute model files. Its result is
a snapshot: run the checks again after changing saved files. API:
`GET /api/projects/audit`.
Expand **Check saved project evidence** for an on-demand audit of saved
dataset, manifest, optional image ZIP, model bytes, and prediction snapshots.
New projects include creation-time SHA-256 digests for all of these; legacy
projects without a digest show limited verification. The audit also checks
sample alignment and recomputes the headline metric from the saved rows.
If present, human sample reviews and candidate decisions are checked for valid
fields and version or sample references. Their authorship cannot be verified.
It never loads model files or reruns predictions. Download the JSON audit to
retain its detailed status. API: `GET /api/projects/{id}/audit`.
Under **View results → Samples and errors**, open **One sample's history**
and open a sample to save a review status and a short note. The statuses are
Needs review, Investigating, Resolved, Accepted risk, and Unreviewed. The
review changes no predictions. Expand **Review saved samples and track
decisions** to filter saved reviews by status or search sample IDs and notes.
The table shows the prediction and version captured when each review was saved,
the latest saved prediction, and whether that prediction changed. Use
**Prediction changed since review** to find decisions that may need another
look; the saved status and note are never overwritten automatically. A legacy
review without a saved version is labelled **Unknown** until it is saved again.
The change check compares the latest prediction with the prediction at the
last review; it does not claim that every intermediate version was unchanged.
Each row links back to the sample's full version history. **Download matching
reviews (CSV)** exports all matching records, including records beyond the
current 50-row page and the review and latest prediction snapshots. Unreviewed samples
without a note are counted but are not listed as saved review records.
Review notes persist across restarts and are included in complete project
backups. Restore recreates the same notes and validates their sample IDs.
Use **Download complete project backup** on a selected project to save a ZIP
containing its dataset, manifest, optional sample images, all saved trusted
model files, prediction snapshots, version notes, and baseline choice. On a
different local installation, open **Restore a project backup**, select the ZIP,
confirm that its model files are trusted, and restore it as a separate project.
The import checks file names, model and dataset fingerprints, and prediction
alignment before saving anything. Import uses the same 200 MB request limit as
other local uploads; keep these backups private because they include the full
models and labelled data.
Each version card also has an optional short note for recording what changed
in that model. Open **Add version note** or **Edit version note**, enter up to
240 characters, and save. Notes remain with the project across restarts and
later uploads; they can be cleared without changing model predictions.

The project overview line chart shows overall accuracy (classification) or MAE
(regression) in saved version order. For classification, choose an actual class in
the focused results to plot its accuracy
across versions. The panel also shows every earlier version compared with the
latest as rows with comparison bars, the full per-class table, and up to 100
changed samples. For classification, green bars count wrong-to-correct samples
and orange bars count correct-to-wrong samples on a shared scale. For
regression, a green or orange bar shows the magnitude of the MAE change on a
shared scale. Higher accuracy and lower MAE are better; chart axes show the
plotted range.
For tabular projects, expand **How did feature explanations change across
versions?** and click **Calculate and save explanation history**.
When creating a project or uploading new versions, choose **Auto**, **Tree SHAP**,
or **LIME** for tabular classification. The choice is saved with each uploaded
version. Auto calculates both methods where available; a specific choice
calculates only that method. One upload of multiple models applies the same
choice to all models in that batch. The image explanation method still comes
from the manifest, and regression uses permutation importance.
Classification offers Tree SHAP and LIME; regression offers MAE permutation
importance. Tree SHAP uses at most 50 rows, LIME uses 8 deterministic rows,
and regression uses up to 64 fixed rows, 50 features, and three deterministic
shuffles per feature. The calculation runs only when requested and then stays
in the project backup.
Raw importance values from different methods should not be compared directly.
The project upload forms show an explicit method choice for tabular classification.
After **Calculate and save explanation history**, the result page lists, for each
version, the requested method and whether Tree SHAP or LIME actually ran,
was unavailable, or was not selected. The method picker below that status
table changes which saved ranking is displayed; it does not rerun a different
method for versions uploaded with a single-method choice.
The panel compares each version with the project's saved baseline using
accuracy or MAE change, Spearman rank correlation across all features, and overlap
between the top five nonzero features. Tied importances receive tied ranks.
Constant rankings have no defined correlation and show a dash. These values
are descriptive and are not an automatic explanation-regression decision.
The new **Inspect any two saved versions** view lets you choose a reference
and target in either order. It shows the model metric difference, the selected
method's rank correlation and top-five overlap, which features entered or left
the top five, and the largest feature rank moves. A compact chart compares
every saved version's feature ranking with the chosen reference. Positive rank
gain means a feature moved toward rank 1. Switching versions reads the verified
saved explanations and does not load or execute model files again. A missing
method is shown as unavailable rather than silently replaced by another method.
The selected pair's importance bars and full feature-rank changes can be
downloaded as a CSV review.
If a model does not support a method, the view shows why. For image
classification projects with `image_shape`, the same panel calculates a
fixed audit of up to 48 evenly spaced samples across saved versions. Select a target version to
compare with the saved baseline; expand a sample to see its original image
(when an image ZIP was saved) and both explanation maps in a paged image grid.
Display maps retain up to 32×32 spatial cells, while cosine similarity uses
compact 8×8 maps. Grad-CAM's blue-to-red scale denotes lower-to-higher
activation; signed maps use blue for opposition and red for support. Cosine
similarity appears only when the predicted class and explanation method match.
The audit can be downloaded as CSV for all saved versions. It is descriptive
and does not set a drift threshold. Regression additionally
shows a baseline-versus-latest importance bar chart; negative importance can
occur with sampling noise and is displayed numerically.
Saved explanation results are included in project backups. The project evidence
audit checks their structure, alignment, finite values and recorded SHA-256
without executing models. Older results without a digest show limited
verification. If a saved explanation cache is damaged, use **Recompute saved
explanations** in the explanation panel; this loads the project's trusted local
model files again and replaces the cache.
Use **Download all feature ranks (CSV)** for every saved version's raw
importance and rank; unavailable methods leave their cells empty.
Expand **Step-by-step changes between versions** to compare each newly uploaded
version with its immediate predecessor (V1→V2, V2→V3, and so on). Green and
orange bars count cases that improved or worsened on the fixed saved dataset.
The metric beside each pair shows the accuracy or MAE change for that step.
Click **Inspect** on a row to see its individual sample changes.
**Download timeline summary** saves a readable text file with version names,
notes, metrics, the latest-versus-earlier and step-by-step changes, and class changes when
available. It contains aggregate results only; model files and individual
sample rows are not included.
The project overview summarizes the latest version against the immediately
previous saved version. In **View results**, the pair picker starts with the
project's saved baseline and latest version;
use **Inspect saved baseline and latest** for their sample details, or choose
another historical pair. Saving a different baseline updates this default.
For classification projects, expand **Review cases across saved versions** to
triage new errors against the saved baseline, errors that returned after an
intermediate correct version, samples wrong in every version, and fixed errors.
The panel also shows the classes with the most new or remaining errors. Filter
the complete case list by review reason and actual class, then page through 50
rows at a time. **Download matching review cases (CSV)** exports every row
matching the current filters from saved predictions, including the baseline/latest predictions and
which earlier versions were correct. No model files are included. These are
descriptive counts on the fixed labelled dataset, not a significance test.
Select **View history** on a review row, select a sample ID in the changed-samples
table, or expand **Trace one sample through every version** and enter any saved
sample ID. The view shows that sample's
prediction and correctness (or absolute error for regression) for every saved
version. Image projects show their saved preview if one exists. This reads
prediction snapshots and does not rerun the uploaded models.
Expand **Find where the latest version trails its history** for a project-wide
view across all saved versions. Classification projects show each class's best
saved accuracy, latest accuracy and the gap, plus samples that were never
correct, were previously correct but are now wrong, or are correct in the
latest version. Regression projects show how many samples have higher absolute
error in the latest version than their own best saved version, and the mean
per-sample gap. This per-sample best can come from different models, so it is
only a diagnostic. Filter the cases, browse 50 at a time, and open any row's
saved prediction history. The counts use the fixed labelled dataset and do
not rerun models or establish statistical significance.
The version-by-version table shows how many classification samples had never
been correct, lost an earlier correct result, or were correct at that version.
For regression it shows how many samples were behind their own best error up
to each version and the mean gap. Selecting an actual class also focuses the
classification version table on that class, while the headline counts remain
project-wide. **Download matching cases (CSV)** exports all
rows selected by the current status and class filters, including rows beyond
the visible page. No model is rerun for this export.
Use **Across-version stability** to isolate samples whose outcomes changed
direction. Classification marks a sample unstable after two or more switches
between correct and wrong; regression marks it unstable when absolute error
first increases then decreases, or vice versa. Equal-error steps are ignored.
The case list shows the full version path, and the CSV includes every matching
case, not only the current page. The page reads saved predictions only.
Expand **See where the latest version breaks new ground** for a complementary
latest-versus-all-history view. Classification separates first-time correct
cases from newly wrong cases, mixed earlier outcomes, always correct cases,
and never correct cases. It also shows these totals by actual class. Regression
compares each latest absolute error with that sample's earlier best and worst;
ties count as within the earlier range. Filter the paginated cases, view one
sample's full version history (and its saved image when available), or download
all matching cases as CSV. The counts come from saved predictions and do not
rerun any model or establish statistical significance.
Expand **Find samples where saved versions disagree** to inspect every saved
version's prediction on the same sample. For classification, the panel shows
how many versions chose the most common answer, whether that answer is correct,
ties, the actual-class breakdown, and whether the newest version disagrees with
that answer. Filter by outcome, actual class, or newest-version disagreement.
For regression, it shows prediction range, standard deviation, and whether the
newest prediction lies above, below, or inside the earlier range. The sample
list is paginated and ranked by disagreement; **View history** opens all saved
predictions for that sample. **Download matching samples (CSV)** exports every
matching row and its per-version predictions, including rows beyond the current
page. These are descriptive summaries from saved predictions, not a majority
vote for a production decision or a statistical significance test.
Expand **Compare every saved model pair in one matrix** to see all earlier to
later version pairs at once. The matrix shows prediction disagreement or
accuracy change for classification, and mean prediction gap or MAE change for
regression. Click any cell to inspect that pair's exact samples. The panel
highlights the eight pairs with the largest prediction changes, shows a
class-by-version accuracy heatmap for classification, and exports the pair
table and class accuracy table as CSV. Use the version-window selector when a
project has more than 20 saved versions. This view reads saved predictions on
the project's fixed labelled dataset and makes no significance claim.
Expand **Check latest Vn against the saved baseline before release** for a
compact review of the newest model. The check shows the baseline-to-candidate
accuracy or MAE change, counts of improved and regressed samples, classification
classes whose accuracy fell, unresolved human reviews, and reviews whose
prediction changed after the note was saved. Click a sample to open its full
version history. **Download check as JSON** saves the displayed evidence;
**Refresh check** reads the current saved baseline and review notes again.
The endpoint is `GET /api/projects/{id}/candidate-check`. It runs no models,
uses the project's fixed labelled dataset, and never decides whether a model
may be released. The person responsible for the project must interpret the
results and any review notes.
The same panel lets that person save an **Approve**, **Needs work**, or **Defer**
decision with a required reason. The latest decision and up to 20 history
entries are visible. Decisions are local human notes, not an automatic release
gate. If the baseline, latest model, or saved sample reviews change, the
previous decision is marked **Needs recheck**. Decisions are included in the
complete project backup. The API is `GET/POST
/api/projects/{id}/candidate-decisions` (POST fields: `status`, `note`).
The candidate check and any saved pair detail now include a 95% paired
bootstrap interval for accuracy change (percentage points) or MAE change
(target units), based on 5,000 deterministic resamples of the fixed labelled
rows. A two-sided exact McNemar p-value summarizes classification correctness
changes; a two-sided exact sign-test p-value summarizes the direction of
regression absolute-error changes. The latest-versus-history classification
bars display Holm-adjusted p-values across the saved version comparisons.
These results are exploratory; the release decision stays with the user.
Each saved version now shows its latest human decision on the timeline. Expand
**Review human decisions across saved versions** to filter those decisions,
see whether their recorded model pair and review evidence are unchanged, and
download the complete decision history as JSON. The panel identifies the most
recent earlier version with an unchanged **approved** decision and opens a
detailed comparison between it and the latest version. That earlier approval
does not approve the latest version. The endpoints are
`GET /api/projects/{id}/decision-timeline` and
`GET /api/projects/{id}/decision-history.json`.
Use **Inspect Vn** beside any earlier version to see that specific pair's
class accuracy changes and changed predictions (or absolute-error changes for
regression). To inspect two historical versions, choose the earlier and later
versions above the comparison bars and click **Inspect selected pair**. For image
classification projects, the changed-sample rows also
show thumbnails from the saved image ZIP. The ZIP can contain previews for only
some rows; rows without a saved preview show a dash. The pair detail is
calculated from the saved prediction snapshots. Filter classification rows by
correctness transition and actual class, or regression rows by improved versus
worsened absolute error and actual target range. Navigate through changed
samples 100 at a time;
the summary above the table always describes the entire version pair.
The latest-candidate check and pair detail also show accuracy by actual class
for classification, or MAE by actual target range for regression. Each slice
uses the same saved rows for both versions and displays changed-sample counts
and an exploratory two-sided paired p-value, Holm-adjusted across displayed
slices. The regression test uses only the direction of each absolute-error
change, so it does not measure the size of an improvement. Small slices need
careful interpretation. Selecting a slice filters the changed-sample table;
the overall summary and paired evidence remain based on every saved row.
For regression projects, the timeline includes an MAE trend for each target
range across every saved version. Boundaries come from thirds of the fixed
labelled dataset's true target values; equal values stay together, so fewer
than three nonempty ranges may appear.
Expand **Compare later versions with one baseline** to choose an earlier
reference model and see every later version's accuracy change (percentage
points) or MAE change relative to it. Negative MAE change is better. Each row
opens that exact version pair's saved prediction details. For classification,
the same panel shows a class-by-version table of accuracy changes from the
chosen baseline: green cells improved, orange cells regressed, and gray cells
were unchanged at the displayed precision. Hover over a cell to see both
versions' class accuracy and the fixed class sample count. These differences
describe the saved sample and are not significance tests.
Changing the baseline version saves that choice in this project. It remains
selected after restarting the server and after uploading more versions; other
projects keep their own baseline choices. Older projects without a saved choice
use V1. The saved baseline is marked on the project timeline.
For classification projects, expand **Samples wrong in every saved version**
to inspect recurring mistakes across the entire timeline. The heading gives
the count over all saved samples; the table shows up to 30 examples with the
actual label and each version's prediction. Unchanged wrong predictions appear
here even though they are absent from the changed-sample table.
Different projects have independent datasets and histories. Historical one-off
uploads were never persisted and cannot be recovered automatically; add their
original model files as versions in a new project if available. Saved projects
contain trusted serialized models and possibly sensitive datasets, so keep the
local `artifacts/projects` directory private. This local feature is not an
authenticated public upload service.
The Project overview shows one compact card per saved project, including its
latest model, a metric trend, and whether the latest human decision is current.
Use its search, task and decision filters, and sort controls to find a project;
**Open timeline** selects it. **Refresh overview** reloads evidence after edits,
and **Download overview CSV** exports the currently visible cards. The overview
does not load model files or score predictions again. Accuracy changes use
percentage points; regression MAE changes use the dataset's target units.
The **Status** filter also shows active, archived, or needs-attention projects.
Attention is based on open sample review notes or a latest-version decision that
is absent, stale, or not approved (for projects with at least two versions).
Damaged review or decision files are shown as needing attention. Use **Rename**
to change a display name, **Archive** to pause new version uploads while keeping
the project's evidence, and **Restore** to resume uploads. Archived projects
remain selectable and exportable, and their state is included in backups.
Metrics from different projects are descriptive and should not be ranked against
each other when their fixed evaluation datasets differ.

Expand **Review latest candidates across projects** when you want a consolidated
review queue. This panel loads on demand and reads already saved predictions,
sample notes, and human decisions; it never runs uploaded models again. Each
project card shows the latest version against its chosen baseline, its change
from the immediately previous version, paired improved/regressed sample counts,
open or changed reviews, and the weakest classification class when available.
Filter the board, export its visible rows as CSV, or choose **Open candidate
review** to open the selected project's detailed review panel. Results are
descriptive within each project's fixed dataset, and the human decision is
separate from the metric change. If saved comparison evidence is damaged, that
project is flagged without hiding the other projects.

The server also exposes an initial `POST /api/regression/compare` endpoint for
two trusted `.joblib` regressors. It returns MAE, RMSE, R², paired improvement
and worsening counts, an exact paired sign-test result, and per-sample absolute
error changes. The upload page exposes this workflow through the **Prediction
task** selector. Regression mode keeps the two required model files, dataset
and manifest, while hiding classification-only images, additional model ranking
and pixel explanations. Its result panel reports aggregate metrics, paired
outcome counts and a filterable sample error table.

## Compare uploaded classification models

Open **Compare uploaded models** when the dashboard is running through
`xai_regression serve`. The upload workflow accepts:

- two required trusted classifiers plus up to three additional classifiers,
  each named with the `.joblib` extension;
- a labelled CSV with no more than 10,000 rows; and
- a JSON manifest describing the label, optional sample ID, ordered feature
  columns, optional class display names, and an optional image filename column;
- optionally, a ZIP containing PNG, JPEG, WebP or GIF sample images.

For a full 10,000-row image evaluation, `prepare-image-data --limit 10000`
keeps all labelled rows in the CSV and includes up to 1,000 image previews in
the ZIP. Rows without previews still contribute to every prediction metric.
The combined local upload request must fit within 200 MB. Image explanations
are generated for a bounded subset, with individual maps available on demand.
The preparation command accepts the official CIFAR-10 Python archive directly.

Download the example manifest from the page and edit it to match the CSV. Both
models must expose `predict()` and accept the same selected features. Optional
`predict_proba()` output is shown as confidence. One-off comparison files are
processed in memory and are not persisted by the local server. Files submitted
through **Saved projects** are persisted locally.

The sample table also provides confidence-risk triage. The browser defaults to
80% as the high-confidence boundary, and users can change it after a comparison
without rerunning either model. Users can filter candidate-model high-confidence
errors and the narrower set where the baseline was correct but the candidate
became confidently wrong. This descriptive threshold helps prioritize
inspection; it is not a calibrated statistical acceptance rule.

When both models produce explanation maps, the comparison also reports their
cosine similarity. The dashboard automatically uses the held-out benign-retraining
threshold for recognised MNIST (`0.486`) and CIFAR-10 RGB (`0.04665`) image
shapes. Other datasets retain an explicitly labelled exploratory default of
`0.80`. The selected boundary and its source are displayed beside the controls
and can be changed for sensitivity analysis. Values below it are flagged,
including a separate hidden-drift filter for samples whose predicted class stayed the same.
Hidden-drift samples also appear in a compact review gallery above the table.
Each card identifies the sample and similarity score and opens the original
image beside the two model-specific contribution heatmaps.
The maps must come from comparable feature layouts; this score describes model
behavior and does not establish a causal explanation.

After selecting two to five models, choose one as the baseline and another as
the candidate. Only that pair is sent to the local comparison endpoint. To
compare another pair, change the two selectors and run again; the browser keeps
the same dataset, manifest, and optional image ZIP selected.

Each run starts with a collection overview that ranks all selected models by
accuracy and lists pairwise prediction agreement. The remaining panels retain
the detailed baseline-versus-candidate comparison for the selected pair.
Every model card also shows the first 12 characters of its SHA-256 digest; the
full digest, dataset digest and manifest digest are retained in the downloaded
JSON audit artifact so comparisons remain traceable even when filenames are
reused.

That paired comparison includes a two-sided exact McNemar test over discordant
correctness outcomes: samples where V1 alone was correct versus samples where
V2 alone was correct. The page reports the unadjusted p-value and treats
`p < 0.05` as evidence of a paired difference. A larger p-value is labelled
exploratory; it does not prove the two versions are equivalent. The result only
describes the uploaded labelled sample and should be repeated on representative
held-out data.

For models exposing `predict_proba()`, each overview card also reports mean
top-class confidence, the signed confidence-minus-accuracy gap, and ten-bin
top-label expected calibration error (ECE). Lower ECE means the stated
confidence more closely matches observed correctness on the uploaded labelled
sample. These are descriptive diagnostics for that sample, not guarantees for
future data.

Each probabilistic model card includes a compact reliability chart using the
same ten equal-width confidence bins. The blue bar is mean stated confidence,
the green bar is observed accuracy, and the row tooltip gives the bin range and
sample count. Large separation between the two bars identifies locally
miscalibrated confidence ranges; sparse bins should be interpreted cautiously.

A preflight panel runs first and reports compatibility for every model. Formal
comparison proceeds only when all selected models load successfully, accept the
manifest-selected feature columns, and return one prediction per CSV row.

For the selected pair, the class-diagnostics table groups results by true label
and reports each model's accuracy plus the signed candidate-minus-baseline
change. Positive rows are improvements; negative rows are regressions.

The **Where predictions moved** panel groups images by V1 predicted class →
V2 predicted class. Each path shows how many images were fixed, regressed, or
merely moved between two wrong classes. Select a path to inspect only its
images in the sample table; **Show all paths** expands beyond the 12 largest
flows. This summary includes every uploaded sample, while the table initially
displays at most 500 rows.

The following misclassification-path table explains where those errors went,
for example `8 → 3`, and compares the number of occurrences in the baseline and
candidate. A negative error-count change indicates fewer candidate mistakes.

After a successful run, **Download JSON report** saves the compatibility,
multi-model overview, and detailed pair result together. **Download sample
CSV** saves the per-sample labels, predictions, confidence values, and
transition category. Both downloads are generated locally in the browser.

Uploading a JSON manifest is optional. The built-in manifest builder reads the
selected CSV header locally and provides selectors for the label, sample ID,
image filename, and image dimensions. It excludes those metadata columns and
uses the remaining columns as ordered model inputs. Users must still explicitly
confirm that joblib files come from a trusted source.
The one-off upload form also shows **Explanation method for this run** without
opening the manifest builder. When a JSON manifest is uploaded, its method
populates this selector; changing the selector overrides that field for this
run only. The result page displays the requested and actually available
methods separately.

For image display, set `image_column` in the manifest and use that CSV column
to reference the exact relative filename inside the ZIP, for example
`digits/sample-1.png`. The comparison table shows a thumbnail for every
matching sample; selecting it opens the full image. Images are display evidence
only in this first iteration, while the model still receives the ordered
feature columns declared in the manifest.

Joblib files can execute Python while loading. Only use model files from a
trusted source. This stage intentionally supports classification only; the
same upload contract can later be extended with regression and explanation
adapters.

### Ready-to-upload image demonstration

Create all five inputs without downloading an external dataset:

```bash
PYTHONPATH=src python -m xai_regression image-demo
```

Then choose the files under `artifacts/demo_image_upload/` as follows:

| Page field | Generated file |
| --- | --- |
| Model V1 | `model_v1.joblib` |
| Model V2 | `model_v2.joblib` |
| Labelled dataset | `samples.csv` |
| Manifest | `manifest.json` |
| Sample images | `images.zip` |

The bundle uses scikit-learn's offline 8×8 handwritten-digit dataset. Its
sample selection emphasizes both V2 improvements and the smaller number of V2
regressions, making the prediction-level page useful for a live demonstration.

The generated manifest includes `"image_shape": [8, 8]`, enabling a **Compare
maps** action on every sample. Compatible tree models use Tree SHAP. Other
classifiers with `predict_proba()` and `classes_` use a pixel-occlusion fallback.
RGB manifests use `"image_shape": [height, width, 3]`; channel contributions
are combined into a two-dimensional spatial heatmap for comparison.
The dialog names the method used for each model and shows contributions toward
each version's own predicted class: red supports that prediction and blue
opposes it. Each map is normalized independently, so color strength is not
directly comparable. The view does not establish that a highlighted pixel
caused the prediction.

When the generated cross-dataset summary is available, the same command adds a
**Cross-dataset overview** containing the completed SHAP/LIME evidence matrix
for Breast Cancer Wisconsin and binary Wine.

When the final split-and-probe robustness summary is available, it also adds a
**Split robustness** view. This page presents each dataset/split result and the
overall `SPLIT_SENSITIVE` conclusion. The default report is
`artifacts/experiment_27_lime_split_probe_robustness/reports/summary.json`.
