const state = {
  report: null,
  selectedMethod: "SHAP",
  benchmarks: [],
  selectedBenchmark: 0,
  portfolio: null,
  robustness: null,
  uploadComparison: null,
  uploadComparisonFiles: null,
  sampleDisplayLimit: 500,
  selectedPredictionFlow: null,
  showAllPredictionFlows: false,
  modelOverview: null,
  uploadValidation: null,
  regressionComparison: null,
  regressionOverview: null,
  uploadSelectionRevision: 0,
  uploadedManifestCheck: null,
};

const elements = {
  overallStatus: document.querySelector("#overall-status"),
  statusExplanation: document.querySelector("#status-explanation"),
  methodCount: document.querySelector("#method-count"),
  flagCount: document.querySelector("#flag-count"),
  agreementAverage: document.querySelector("#agreement-average"),
  methodCards: document.querySelector("#method-cards"),
  methodTabs: document.querySelector("#method-tabs"),
  metricGrid: document.querySelector("#metric-grid"),
  interpretation: document.querySelector("#interpretation-text"),
  upload: document.querySelector("#report-upload"),
  message: document.querySelector("#load-message"),
  viewTabs: document.querySelectorAll(".view-tab"),
  comparisonView: document.querySelector("#comparison-view"),
  benchmarkView: document.querySelector("#benchmark-view"),
  benchmarkSelector: document.querySelector("#benchmark-selector"),
  benchmarkContext: document.querySelector("#benchmark-context"),
  benchmarkSummary: document.querySelector("#benchmark-summary"),
  scenarioGrid: document.querySelector("#scenario-grid"),
  pairedResults: document.querySelector("#paired-results"),
  benchmarkInterpretation: document.querySelector("#benchmark-interpretation"),
  portfolioView: document.querySelector("#portfolio-view"),
  portfolioCoverage: document.querySelector("#portfolio-coverage"),
  portfolioGrid: document.querySelector("#portfolio-grid"),
  portfolioResults: document.querySelector("#portfolio-results"),
  portfolioInterpretation: document.querySelector("#portfolio-interpretation"),
  portfolioComparability: document.querySelector("#portfolio-comparability"),
  robustnessView: document.querySelector("#robustness-view"),
  robustnessStatus: document.querySelector("#robustness-status"),
  robustnessExplanation: document.querySelector("#robustness-explanation"),
  robustnessSummary: document.querySelector("#robustness-summary"),
  robustnessDatasetGrid: document.querySelector("#robustness-dataset-grid"),
  robustnessResults: document.querySelector("#robustness-results"),
  robustnessInterpretation: document.querySelector("#robustness-interpretation"),
  uploadView: document.querySelector("#upload-view"),
  fullTestProtocol: document.querySelector("#full-test-protocol"),
  fullTestModels: document.querySelector("#full-test-models"),
  fullTestResults: document.querySelector("#full-test-results"),
  fullTestSubsetNote: document.querySelector("#full-test-subset-note"),
  fullTestRunCount: document.querySelector("#full-test-run-count"),
  fullTestMeanGain: document.querySelector("#full-test-mean-gain"),
  fullTestGainRange: document.querySelector("#full-test-gain-range"),
  fullTestImageCount: document.querySelector("#full-test-image-count"),
  fullTestInterpretation: document.querySelector("#full-test-interpretation-text"),
  uploadForm: document.querySelector("#classification-upload-form"),
  uploadTaskSelector: document.querySelector("#upload-task-selector"),
  modelV1Upload: document.querySelector("#model-v1-upload"),
  modelV2Upload: document.querySelector("#model-v2-upload"),
  additionalModelsUpload: document.querySelector("#additional-models-upload"),
  additionalModelNames: document.querySelector("#additional-model-names"),
  baselineModelSelector: document.querySelector("#baseline-model-selector"),
  candidateModelSelector: document.querySelector("#candidate-model-selector"),
  modelCollectionMessage: document.querySelector("#model-collection-message"),
  datasetUpload: document.querySelector("#dataset-upload"),
  manifestUpload: document.querySelector("#manifest-upload"),
  manifestBuilder: document.querySelector("#manifest-builder"),
  manifestBuilderMessage: document.querySelector("#manifest-builder-message"),
  manifestLabelColumn: document.querySelector("#manifest-label-column"),
  manifestIdColumn: document.querySelector("#manifest-id-column"),
  manifestExplanationMethod: document.querySelector("#manifest-explanation-method"),
  manifestImageColumn: document.querySelector("#manifest-image-column"),
  manifestImageHeight: document.querySelector("#manifest-image-height"),
  manifestImageWidth: document.querySelector("#manifest-image-width"),
  manifestImageChannels: document.querySelector("#manifest-image-channels"),
  manifestTrustModels: document.querySelector("#manifest-trust-models"),
  imagesUpload: document.querySelector("#images-upload"),
  uploadReadinessStatus: document.querySelector("#upload-readiness-status"),
  readinessTask: document.querySelector("#readiness-task"),
  readinessDataset: document.querySelector("#readiness-dataset"),
  readinessModelCount: document.querySelector("#readiness-model-count"),
  readinessManifest: document.querySelector("#readiness-manifest"),
  readinessBaseline: document.querySelector("#readiness-baseline"),
  readinessCandidate: document.querySelector("#readiness-candidate"),
  uploadReadinessMessage: document.querySelector("#upload-readiness-message"),
  uploadSubmit: document.querySelector("#run-upload-comparison"),
  uploadMessage: document.querySelector("#upload-comparison-message"),
  uploadValidation: document.querySelector("#upload-validation"),
  uploadValidationSummary: document.querySelector("#upload-validation-summary"),
  uploadValidationGrid: document.querySelector("#upload-validation-grid"),
  candidateVerdict: document.querySelector("#candidate-verdict"),
  candidateVerdictStatus: document.querySelector("#candidate-verdict-status"),
  candidateVerdictMessage: document.querySelector("#candidate-verdict-message"),
  uploadResults: document.querySelector("#upload-results"),
  regressionResults: document.querySelector("#regression-results"),
  downloadRegressionJson: document.querySelector("#download-regression-json"),
  downloadRegressionSummary: document.querySelector("#download-regression-summary"),
  downloadRegressionSamplesCsv: document.querySelector("#download-regression-samples-csv"),
  downloadRegressionRankingCsv: document.querySelector("#download-regression-ranking-csv"),
  regressionModelOverviewGrid: document.querySelector("#regression-model-overview-grid"),
  regressionMetricComparison: document.querySelector("#regression-metric-comparison"),
  regressionBaselineComparison: document.querySelector("#regression-baseline-comparison"),
  regressionSampleComparison: document.querySelector("#regression-sample-comparison"),
  regressionScopeNote: document.querySelector("#regression-scope-note"),
  regressionV1Name: document.querySelector("#regression-v1-name"),
  regressionV2Name: document.querySelector("#regression-v2-name"),
  regressionLegendV1: document.querySelector("#regression-legend-v1"),
  regressionLegendV2: document.querySelector("#regression-legend-v2"),
  regressionV1PredictionHeading: document.querySelector("#regression-v1-prediction-heading"),
  regressionV1ErrorHeading: document.querySelector("#regression-v1-error-heading"),
  regressionV2PredictionHeading: document.querySelector("#regression-v2-prediction-heading"),
  regressionV2ErrorHeading: document.querySelector("#regression-v2-error-heading"),
  regressionV1Mae: document.querySelector("#regression-v1-mae"),
  regressionV2Mae: document.querySelector("#regression-v2-mae"),
  regressionV1Rmse: document.querySelector("#regression-v1-rmse"),
  regressionV2Rmse: document.querySelector("#regression-v2-rmse"),
  regressionV1R2: document.querySelector("#regression-v1-r2"),
  regressionV2R2: document.querySelector("#regression-v2-r2"),
  regressionEvidenceNote: document.querySelector("#regression-evidence-note"),
  regressionOutcomeGrid: document.querySelector("#regression-outcome-grid"),
  regressionParityChart: document.querySelector("#regression-parity-chart"),
  regressionErrorChart: document.querySelector("#regression-error-chart"),
  regressionImportanceResults: document.querySelector("#regression-importance-results"),
  regressionImportanceNote: document.querySelector("#regression-importance-note"),
  regressionOutcomeFilter: document.querySelector("#regression-outcome-filter"),
  regressionSampleResults: document.querySelector("#regression-sample-results"),
  regressionTableNote: document.querySelector("#regression-table-note"),
  modelOverviewGrid: document.querySelector("#model-overview-grid"),
  modelMetricComparison: document.querySelector("#model-metric-comparison"),
  modelBaselineComparison: document.querySelector("#model-baseline-comparison"),
  modelClassComparison: document.querySelector("#model-class-comparison"),
  modelSampleComparison: document.querySelector("#model-sample-comparison"),
  multiModelExplanationConsensus: document.querySelector("#multi-model-explanation-consensus"),
  agreementFirstModel: document.querySelector("#agreement-first-model"),
  agreementSecondModel: document.querySelector("#agreement-second-model"),
  agreementValue: document.querySelector("#agreement-value"),
  agreementMessage: document.querySelector("#agreement-message"),
  transitionHeading: document.querySelector("#transition-heading"),
  transitionV1Heading: document.querySelector("#transition-v1-heading"),
  transitionV2Heading: document.querySelector("#transition-v2-heading"),
  uploadTotal: document.querySelector("#upload-total"),
  uploadV1Accuracy: document.querySelector("#upload-v1-accuracy"),
  uploadV2Accuracy: document.querySelector("#upload-v2-accuracy"),
  uploadV1F1: document.querySelector("#upload-v1-f1"),
  uploadV2F1: document.querySelector("#upload-v2-f1"),
  uploadV1F1Label: document.querySelector("#upload-v1-f1-label"),
  uploadV2F1Label: document.querySelector("#upload-v2-f1-label"),
  uploadV1Label: document.querySelector("#upload-v1-label"),
  uploadV2Label: document.querySelector("#upload-v2-label"),
  uploadAgreement: document.querySelector("#upload-agreement"),
  pairedAccuracyChange: document.querySelector("#paired-accuracy-change"),
  pairedDiscordantCount: document.querySelector("#paired-discordant-count"),
  pairedPValue: document.querySelector("#paired-p-value"),
  pairedEvidenceStatus: document.querySelector("#paired-evidence-status"),
  pairedEvidenceNote: document.querySelector("#paired-evidence-note"),
  v1PredictionHeading: document.querySelector("#v1-prediction-heading"),
  v1ConfidenceHeading: document.querySelector("#v1-confidence-heading"),
  v2PredictionHeading: document.querySelector("#v2-prediction-heading"),
  v2ConfidenceHeading: document.querySelector("#v2-confidence-heading"),
  uploadScopeNote: document.querySelector("#upload-scope-note"),
  uploadTransitionGrid: document.querySelector("#upload-transition-grid"),
  predictionFlowSummary: document.querySelector("#prediction-flow-summary"),
  predictionFlowList: document.querySelector("#prediction-flow-list"),
  predictionFlowShowAll: document.querySelector("#prediction-flow-show-all"),
  predictionFlowClear: document.querySelector("#prediction-flow-clear"),
  classDiagnosticsResults: document.querySelector("#class-diagnostics-results"),
  classV1Heading: document.querySelector("#class-v1-heading"),
  classV2Heading: document.querySelector("#class-v2-heading"),
  confusionDiagnosticsResults: document.querySelector("#confusion-diagnostics-results"),
  confusionV1Heading: document.querySelector("#confusion-v1-heading"),
  confusionV2Heading: document.querySelector("#confusion-v2-heading"),
  confusionEmptyMessage: document.querySelector("#confusion-empty-message"),
  confusionMatrixV1: document.querySelector("#confusion-matrix-v1"),
  confusionMatrixV2: document.querySelector("#confusion-matrix-v2"),
  confusionMatrixV1Title: document.querySelector("#confusion-matrix-v1-title"),
  confusionMatrixV2Title: document.querySelector("#confusion-matrix-v2-title"),
  downloadComparisonJson: document.querySelector("#download-comparison-json"),
  downloadComparisonSummary: document.querySelector("#download-comparison-summary"),
  downloadSamplesCsv: document.querySelector("#download-samples-csv"),
  uploadTransitionFilter: document.querySelector("#upload-transition-filter"),
  sampleTransitionHeaderFilter: document.querySelector("#sample-transition-header-filter"),
  sampleActualFilter: document.querySelector("#sample-actual-filter"),
  sampleV1PredictionFilter: document.querySelector("#sample-v1-prediction-filter"),
  sampleV2PredictionFilter: document.querySelector("#sample-v2-prediction-filter"),
  transitionDetailFilter: document.querySelector("#transition-detail-filter"),
  transitionDetailCount: document.querySelector("#transition-detail-count"),
  transitionDetailResults: document.querySelector("#transition-detail-results"),
  confidenceThresholdInput: document.querySelector("#confidence-threshold-input"),
  explanationThresholdInput: document.querySelector("#explanation-threshold-input"),
  explanationThresholdSource: document.querySelector("#explanation-threshold-source"),
  explanationV1Model: document.querySelector("#explanation-v1-model"),
  explanationV1Method: document.querySelector("#explanation-v1-method"),
  explanationV1Note: document.querySelector("#explanation-v1-note"),
  explanationV2Model: document.querySelector("#explanation-v2-model"),
  explanationV2Method: document.querySelector("#explanation-v2-method"),
  explanationV2Note: document.querySelector("#explanation-v2-note"),
  explanationPolicyNote: document.querySelector("#explanation-policy-note"),
  tabularExplanationPanel: document.querySelector("#tabular-explanation-panel"),
  tabularExplanationGrid: document.querySelector("#tabular-explanation-grid"),
  explanationRouteBanner: document.querySelector("#explanation-route-banner"),
  tabularExplanationLink: document.querySelector("#tabular-explanation-link"),
  imageExplanationLink: document.querySelector("#image-explanation-link"),
  resultBriefPerformance: document.querySelector("#result-brief-performance"),
  resultBriefTransitions: document.querySelector("#result-brief-transitions"),
  resultBriefFailures: document.querySelector("#result-brief-failures"),
  resultBriefExplanations: document.querySelector("#result-brief-explanations"),
  resultBriefImageExplanations: document.querySelector("#result-brief-image-explanations"),
  resultBriefSamples: document.querySelector("#result-brief-samples"),
  resultChartPerformance: document.querySelector("#result-chart-performance"),
  resultChartTransitions: document.querySelector("#result-chart-transitions"),
  resultChartFailures: document.querySelector("#result-chart-failures"),
  resultChartExplanations: document.querySelector("#result-chart-explanations"),
  resultChartImageExplanations: document.querySelector("#result-chart-image-explanations"),
  resultChartSamples: document.querySelector("#result-chart-samples"),
  confidenceRiskSummary: document.querySelector("#confidence-risk-summary"),
  driftGallery: document.querySelector("#drift-gallery"),
  driftGallerySummary: document.querySelector("#drift-gallery-summary"),
  driftGalleryEmpty: document.querySelector("#drift-gallery-empty"),
  uploadSampleResults: document.querySelector("#upload-sample-results"),
  uploadTableNote: document.querySelector("#upload-table-note"),
  uploadShowMoreSamples: document.querySelector("#upload-show-more-samples"),
  uploadLimitations: document.querySelector("#upload-limitations"),
  explanationDialog: document.querySelector("#explanation-dialog"),
  explanationDialogTitle: document.querySelector("#explanation-dialog-title"),
  explanationMeta: document.querySelector("#explanation-meta"),
  explanationOriginal: document.querySelector("#explanation-original"),
  v1Heatmap: document.querySelector("#v1-heatmap"),
  v2Heatmap: document.querySelector("#v2-heatmap"),
  v1HeatmapCaption: document.querySelector("#v1-heatmap-caption"),
  v2HeatmapCaption: document.querySelector("#v2-heatmap-caption"),
  explanationBoundary: document.querySelector("#explanation-boundary"),
  closeExplanationDialog: document.querySelector("#close-explanation-dialog"),
};

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function formatScore(value) {
  return Number(value).toFixed(3);
}

function formatInteger(value) {
  return Number(value).toLocaleString("en-US");
}

function renderFullTestStudy(report) {
  const dataset = report.dataset;
  const protocol = [
    ["Dataset", dataset.name],
    ["Classes", dataset.classes],
    ["Training", formatInteger(dataset.training_images)],
    ["Validation", formatInteger(dataset.validation_images)],
    ["Official test", formatInteger(dataset.official_test_images)],
  ];
  elements.fullTestProtocol.replaceChildren();
  for (const [label, value] of protocol) {
    const card = document.createElement("article");
    const name = document.createElement("span");
    const result = document.createElement("strong");
    name.textContent = label;
    result.textContent = value;
    card.append(name, result);
    elements.fullTestProtocol.append(card);
  }

  elements.fullTestModels.replaceChildren();
  for (const [version, model] of Object.entries(report.models)) {
    const card = document.createElement("article");
    card.innerHTML = `<span>${version.toUpperCase()}</span><h3></h3><dl><div><dt>Channels</dt><dd></dd></div><div><dt>Conv layers</dt><dd></dd></div><div><dt>Parameters</dt><dd></dd></div></dl>`;
    card.querySelector("h3").textContent = model.label;
    const values = [model.widths, model.convolution_layers, formatInteger(model.parameters)];
    card.querySelectorAll("dd").forEach((node, index) => { node.textContent = values[index]; });
    elements.fullTestModels.append(card);
  }

  elements.fullTestResults.replaceChildren();
  for (const run of report.runs) {
    const row = document.createElement("tr");
    const pValue = run.mcnemar_p < 0.001 ? Number(run.mcnemar_p).toExponential(2) : Number(run.mcnemar_p).toFixed(3);
    const values = [
      run.seed,
      formatPercent(run.v1_accuracy),
      formatPercent(run.v2_accuracy),
      `+${(100 * run.accuracy_gain).toFixed(2)} pp`,
      `${formatPercent(run.v1_macro_f1)} / ${formatPercent(run.v2_macro_f1)}`,
      `${formatInteger(run.prediction_changed)} (${formatPercent(run.prediction_changed / dataset.official_test_images)})`,
      `${formatInteger(run.wrong_to_correct)} / ${formatInteger(run.correct_to_wrong)}`,
      `+${(100 * run.ci_lower).toFixed(2)} to +${(100 * run.ci_upper).toFixed(2)} pp`,
      pValue,
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    elements.fullTestResults.append(row);
  }

  const gains = report.runs.map((run) => run.accuracy_gain);
  const mean = gains.reduce((sum, value) => sum + value, 0) / gains.length;
  elements.fullTestRunCount.textContent = report.runs.length;
  elements.fullTestMeanGain.textContent = `+${(100 * mean).toFixed(2)} pp`;
  elements.fullTestGainRange.textContent = `+${(100 * Math.min(...gains)).toFixed(2)} to +${(100 * Math.max(...gains)).toFixed(2)} pp`;
  elements.fullTestImageCount.textContent = formatInteger(dataset.official_test_images);
  elements.fullTestSubsetNote.textContent = report.subset_note;
  elements.fullTestInterpretation.textContent = report.interpretation;
}

function statusClass(status) {
  return status === "REVIEW" ? "review" : "within";
}

function validateReport(report) {
  if (!report || !Array.isArray(report.methods) || !Array.isArray(report.metrics)) {
    throw new Error("This file is not a unified XAI report.");
  }
  if (!report.methods.length || !report.metrics.length) {
    throw new Error("The report does not contain method or metric results.");
  }
  return report;
}

function validateBenchmark(report) {
  if (
    !report ||
    !Array.isArray(report.scenario_results) ||
    !Array.isArray(report.paired_control_comparisons)
  ) {
    throw new Error("This file is not a benchmark summary.");
  }
  if (!report.scenario_results.length) {
    throw new Error("The benchmark does not contain scenario results.");
  }
  return report;
}

function validatePortfolio(report) {
  if (
    !report ||
    !Array.isArray(report.entries) ||
    !report.coverage ||
    typeof report.coverage !== "object"
  ) {
    throw new Error("This file is not a cross-dataset summary.");
  }
  if (!report.entries.length) {
    throw new Error("The cross-dataset summary contains no evidence entries.");
  }
  return report;
}

function validateRobustness(report) {
  if (
    !report ||
    !Array.isArray(report.dataset_summaries) ||
    !Array.isArray(report.split_results) ||
    !Array.isArray(report.split_seeds)
  ) {
    throw new Error("This file is not a split-robustness summary.");
  }
  if (!report.dataset_summaries.length || !report.split_results.length) {
    throw new Error("The split-robustness summary contains no results.");
  }
  return report;
}

function datasetLabel(report) {
  if (report.dataset === "wine_binary") return "Wine (binary)";
  if (report.dataset === "breast_cancer" || !report.dataset) return "Breast cancer";
  return String(report.dataset).replaceAll("_", " ");
}

function scenarioLabel(id) {
  const labels = {
    seed_only_control: "Seed-only control",
    shallow_depth: "Shallow trees",
    larger_leaves: "Larger leaves",
    constrained_candidate: "Combined constraints",
  };
  return labels[id] || String(id).replaceAll("_", " ");
}

function switchView(view) {
  const xai = view === "xai";
  const benchmark = view === "benchmark";
  const portfolio = view === "portfolio";
  const robustness = view === "robustness";
  const upload = view === "upload";
  elements.comparisonView.hidden = !(xai || view === "comparison");
  elements.benchmarkView.hidden = !(xai || benchmark);
  elements.portfolioView.hidden = !(xai || portfolio);
  elements.robustnessView.hidden = !(xai || robustness);
  elements.uploadView.hidden = !upload;
  for (const tab of elements.viewTabs) {
    tab.classList.toggle("active", tab.dataset.view === view);
  }
}

let moduleDetailState = null;

function moduleSections(scope) {
  if (scope === "upload") {
    return [
      ...elements.uploadView.querySelectorAll(":scope > section"),
      ...elements.uploadResults.querySelectorAll(":scope > section"),
    ];
  }
  return [
    ...elements.comparisonView.querySelectorAll(":scope > section"),
    ...elements.benchmarkView.querySelectorAll(":scope > section"),
    ...elements.portfolioView.querySelectorAll(":scope > section"),
    ...elements.robustnessView.querySelectorAll(":scope > section"),
  ];
}

function prepareXaiModuleHome() {
  const hub = elements.comparisonView.querySelector(".module-hub");
  const status = elements.comparisonView.querySelector(".status-panel");
  for (const section of moduleSections("xai")) {
    section.hidden = section !== hub && section !== status;
  }
}

function prepareUploadModuleHome() {
  const hub = elements.uploadResults.querySelector(".module-hub");
  for (const section of elements.uploadResults.querySelectorAll(":scope > section")) {
    section.hidden = section !== hub;
  }
}

function closeModuleDetail() {
  if (!moduleDetailState) return;
  for (const [section, wasHidden] of moduleDetailState.hiddenSections) {
    section.hidden = wasHidden;
  }
  moduleDetailState.toolbar.remove();
  const hub = moduleDetailState.hub;
  moduleDetailState = null;
  document.body.classList.remove("module-detail-mode");
  hub.scrollIntoView({ behavior: "smooth", block: "start" });
}

function openModuleDetail(link) {
  const target = document.querySelector(link.getAttribute("href"));
  const selectedSection = target?.closest("section");
  if (!selectedSection) return;

  if (moduleDetailState) closeModuleDetail();
  const scope = link.closest("#upload-view") ? "upload" : "xai";
  const sections = moduleSections(scope);
  const hiddenSections = new Map(sections.map((section) => [section, section.hidden]));
  for (const section of sections) section.hidden = section !== selectedSection;

  const toolbar = document.createElement("div");
  toolbar.className = "module-detail-toolbar";
  const back = document.createElement("button");
  back.type = "button";
  back.className = "module-back-button";
  back.textContent = "← Back to modules";
  const context = document.createElement("div");
  const label = document.createElement("span");
  label.textContent = scope === "upload" ? "Uploaded model comparison" : "SHAP & LIME evidence";
  const title = document.createElement("strong");
  title.textContent = link.querySelector("h3")?.textContent
    || link.querySelector("strong")?.textContent
    || target.textContent;
  context.append(label, title);
  toolbar.append(back, context);
  back.addEventListener("click", closeModuleDetail);
  selectedSection.before(toolbar);

  moduleDetailState = {
    hiddenSections,
    toolbar,
    hub: link.closest(".module-hub"),
  };
  document.body.classList.add("module-detail-mode");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

for (const link of document.querySelectorAll(".nested-module-actions a, .uploaded-result-card")) {
  link.addEventListener("click", (event) => {
    event.preventDefault();
    openModuleDetail(link);
  });
}

function renderResultMiniChart(container, rows) {
  if (!container) return;
  container.replaceChildren();
  for (const row of rows) {
    const item = document.createElement("div");
    item.className = `result-mini-row ${row.tone || "neutral"}`;
    const label = document.createElement("span");
    label.textContent = row.label;
    label.title = row.label;
    const track = document.createElement("i");
    const fill = document.createElement("b");
    const maximum = Math.max(Number(row.maximum ?? 1), 1e-12);
    fill.style.width = `${Math.min(100, Math.max(0, Number(row.value) / maximum * 100))}%`;
    track.append(fill);
    const value = document.createElement("em");
    value.textContent = row.display;
    item.append(label, track, value);
    container.append(item);
  }
}

const transitionLabels = {
  both_correct: "Both correct",
  v1_correct_v2_wrong: "Correct → wrong",
  v1_wrong_v2_correct: "Wrong → correct",
  both_wrong: "Both wrong",
};

function formatConfidence(value) {
  return value === null || value === undefined ? "Not available" : formatPercent(value);
}

function formatSimilarity(value) {
  return value === null || value === undefined ? "Not available" : Number(value).toFixed(3);
}

function formatNumber(value) {
  return value === null || value === undefined ? "Not available" : Number(value).toFixed(4);
}

function triageThresholds() {
  const confidenceValue = Number(elements.confidenceThresholdInput.value);
  const explanationValue = Number(elements.explanationThresholdInput.value);
  const confidence = Math.min(100, Math.max(50, Number.isFinite(confidenceValue) ? confidenceValue : 80)) / 100;
  const explanation = Math.min(100, Math.max(0, Number.isFinite(explanationValue) ? explanationValue : 80)) / 100;
  return { confidence, explanation };
}

function sampleTriage(sample) {
  const thresholds = triageThresholds();
  const v1HighConfidenceWrong = sample.v1_correct === false
    && sample.v1_confidence !== null && sample.v1_confidence >= thresholds.confidence;
  const v2HighConfidenceWrong = sample.v2_correct === false
    && sample.v2_confidence !== null && sample.v2_confidence >= thresholds.confidence;
  const explanationDrift = sample.explanation_similarity !== null
    && sample.explanation_similarity !== undefined
    && sample.explanation_similarity < thresholds.explanation;
  return {
    v1_high_confidence_wrong: v1HighConfidenceWrong,
    v2_high_confidence_wrong: v2HighConfidenceWrong,
    high_confidence_regression: v2HighConfidenceWrong && sample.transition === "v1_correct_v2_wrong",
    explanation_drift: explanationDrift,
    hidden_explanation_drift: explanationDrift && sample.prediction_changed === false,
  };
}

function uploadedModels() {
  const files = [];
  if (elements.modelV1Upload.files[0]) files.push(elements.modelV1Upload.files[0]);
  if (elements.modelV2Upload.files[0]) files.push(elements.modelV2Upload.files[0]);
  files.push(...Array.from(elements.additionalModelsUpload.files).slice(0, 3));
  return files;
}

function uploadSelectionError(models, manifestFile) {
  const extraCount = elements.additionalModelsUpload.files.length;
  if (extraCount > 3) {
    return `Select at most three additional models. ${extraCount} are selected; remove ${extraCount - 3} before comparing.`;
  }
  const dataset = elements.datasetUpload.files[0];
  const images = elements.uploadTaskSelector.value === "classification"
    ? elements.imagesUpload.files[0] : null;
  const files = [
    ...models.map((file) => [file, ".joblib", "Model"]),
    [dataset, ".csv", "Labelled dataset"],
    [manifestFile, ".json", "Manifest"],
    ...(images ? [[images, ".zip", "Sample images"]] : []),
  ];
  for (const [file, extension, label] of files) {
    if (file && !file.name.toLowerCase().endsWith(extension)) {
      return `${label} ${file.name} must be a ${extension} file.`;
    }
  }
  const totalBytes = files.reduce((sum, [file]) => sum + (file?.size || 0), 0);
  if (totalBytes > 199 * 1024 * 1024) {
    return "Selected files exceed the 199 MB upload allowance. Use fewer or smaller files before comparing.";
  }
  return null;
}

function setInputFiles(input, files) {
  const transfer = new DataTransfer();
  files.forEach((file) => transfer.items.add(file));
  input.files = transfer.files;
}

function resetManifestBuilder() {
  fillColumnSelector(elements.manifestLabelColumn, [], false);
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "Choose CSV first";
  elements.manifestLabelColumn.append(placeholder);
  fillColumnSelector(elements.manifestIdColumn, [], true);
  fillColumnSelector(elements.manifestImageColumn, [], true);
  elements.manifestBuilderMessage.textContent = "Choose a labelled CSV first.";
  elements.manifestBuilder.open = false;
  elements.manifestTrustModels.checked = false;
}

function updateClearUploadButtons() {
  for (const button of document.querySelectorAll("[data-clear-upload]")) {
    const input = document.getElementById(button.dataset.clearUpload);
    button.hidden = !input?.files?.length;
  }
}

function parseCsvHeader(text) {
  const columns = [];
  let value = "";
  let quoted = false;
  let headerEnded = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === '"') {
      if (quoted && text[index + 1] === '"') {
        value += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (character === "," && !quoted) {
      columns.push(value.trim());
      value = "";
    } else if ((character === "\n" || character === "\r") && !quoted) {
      columns.push(value.trim());
      headerEnded = true;
      break;
    } else {
      value += character;
    }
  }
  if (!headerEnded && value) columns.push(value.trim());
  return columns.filter(Boolean);
}

function fillColumnSelector(selector, columns, optional, preferredNames = []) {
  selector.replaceChildren();
  if (optional) {
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "None";
    selector.append(none);
  }
  for (const column of columns) {
    const option = document.createElement("option");
    option.value = column;
    option.textContent = column;
    selector.append(option);
  }
  const preferred = columns.find((column) => preferredNames.includes(column.toLowerCase()));
  if (preferred) selector.value = preferred;
}

async function updateManifestBuilder() {
  const file = elements.datasetUpload.files[0];
  if (!file) return;
  const revision = state.uploadSelectionRevision;
  const columns = parseCsvHeader(await file.slice(0, 65536).text());
  if (revision !== state.uploadSelectionRevision) return;
  if (columns.length < 2) {
    elements.manifestBuilderMessage.textContent = "Could not detect at least two CSV columns.";
    return;
  }
  fillColumnSelector(elements.manifestLabelColumn, columns, false);
  elements.manifestLabelColumn.value = columns.find(
    (column) => ["target", "label", "class", "y"].includes(column.toLowerCase()),
  ) || columns[columns.length - 1];
  fillColumnSelector(elements.manifestIdColumn, columns, true, ["id", "sample_id"]);
  fillColumnSelector(elements.manifestImageColumn, columns, true, ["image", "image_path", "filename"]);
  elements.manifestBuilderMessage.textContent = `${columns.length} columns detected. Confirm the roles below or upload a JSON manifest.`;
  elements.manifestBuilder.open = true;
}

function selectedManifestFile() {
  if (elements.manifestUpload.files[0]) {
    const uploaded = elements.manifestUpload.files[0];
    const checked = state.uploadedManifestCheck;
    if (checked?.file !== uploaded || checked.status !== "checked" || checked.error || !checked.value || typeof checked.value !== "object" || Array.isArray(checked.value)) {
      throw new Error("Wait for the uploaded manifest to be checked, or select a valid JSON manifest.");
    }
    if (elements.uploadTaskSelector.value === "regression") return uploaded;
    const manifest = { ...checked.value, explanation_method: elements.manifestExplanationMethod.value };
    return new File([JSON.stringify(manifest, null, 2)], uploaded.name, { type: "application/json" });
  }
  const labelColumn = elements.manifestLabelColumn.value;
  if (!labelColumn) throw new Error("Choose the CSV label column or upload a manifest.");
  if (!elements.manifestTrustModels.checked) {
    throw new Error("Confirm that the uploaded joblib model files are trusted.");
  }
  const allColumns = Array.from(elements.manifestLabelColumn.options).map((option) => option.value);
  const idColumn = elements.manifestIdColumn.value || null;
  const isRegression = elements.uploadTaskSelector.value === "regression";
  const imageColumn = isRegression ? null : elements.manifestImageColumn.value || null;
  if (new Set(allColumns).size !== allColumns.length) {
    throw new Error("CSV column names must be unique. Rename duplicate columns in the CSV.");
  }
  if (idColumn === labelColumn || imageColumn === labelColumn || (imageColumn && imageColumn === idColumn)) {
    throw new Error("Choose different CSV columns for the label, sample ID, and image filename.");
  }
  const excluded = new Set([labelColumn, idColumn, imageColumn].filter(Boolean));
  const featureColumns = allColumns.filter((column) => !excluded.has(column));
  if (!featureColumns.length) {
    throw new Error("The CSV needs at least one model feature column besides the label and optional metadata.");
  }
  const manifest = {
    task: isRegression ? "regression" : "classification",
    label_column: labelColumn,
    id_column: idColumn,
    image_column: imageColumn,
    feature_columns: featureColumns,
    trusted_model_files: true,
    explanation_method: isRegression ? "auto" : elements.manifestExplanationMethod.value,
  };
  const height = isRegression ? 0 : Number(elements.manifestImageHeight.value);
  const width = isRegression ? 0 : Number(elements.manifestImageWidth.value);
  const channels = isRegression ? 1 : Number(elements.manifestImageChannels.value);
  if (height || width) {
    if (!Number.isInteger(height) || height <= 0 || !Number.isInteger(width) || width <= 0) {
      throw new Error("Enter positive whole numbers for both image height and image width.");
    }
    manifest.image_shape = channels === 1 ? [height, width] : [height, width, channels];
  }
  if (imageColumn && !elements.imagesUpload.files[0]) {
    throw new Error("Upload the image ZIP or set the image filename column to None.");
  }
  return new File(
    [JSON.stringify(manifest, null, 2)],
    "generated-manifest.json",
    { type: "application/json" },
  );
}

function currentUploadedManifestError() {
  const file = elements.manifestUpload.files[0];
  if (!file) return null;
  const check = state.uploadedManifestCheck;
  if (!check || check.file !== file || check.status === "reading") {
    return "Reading uploaded manifest. Please wait.";
  }
  if (check.error) return check.error;
  const manifest = check.value;
  if (!manifest || typeof manifest !== "object" || Array.isArray(manifest)) {
    return "Manifest root must be a JSON object.";
  }
  const task = elements.uploadTaskSelector.value;
  if (manifest.task !== task) {
    return `Manifest task must be ${task} for the selected prediction task.`;
  }
  if (typeof manifest.label_column !== "string" || !manifest.label_column.trim()) {
    return "Manifest requires a non-empty label_column.";
  }
  if (manifest.trusted_model_files !== true) {
    return "Set trusted_model_files to true only for model files you trust.";
  }
  if (manifest.feature_columns !== undefined && manifest.feature_columns !== null) {
    const features = manifest.feature_columns;
    if (!Array.isArray(features) || !features.length) {
      return "feature_columns must be a non-empty JSON list.";
    }
    if (new Set(features).size !== features.length) {
      return "feature_columns cannot contain duplicates.";
    }
  }
  if (task === "classification" && manifest.image_column && !elements.imagesUpload.files[0]) {
    return "Upload the image ZIP or remove image_column from the manifest.";
  }
  return null;
}

function invalidateUploadComparison() {
  state.uploadSelectionRevision += 1;
  const hadResult = Boolean(
    state.uploadComparison || state.regressionComparison
    || state.uploadValidation || elements.uploadSubmit.disabled,
  );
  state.uploadComparison = null;
  state.uploadComparisonFiles = null;
  state.modelOverview = null;
  state.uploadValidation = null;
  state.regressionComparison = null;
  state.regressionOverview = null;
  elements.uploadResults.hidden = true;
  elements.regressionResults.hidden = true;
  elements.uploadValidation.hidden = true;
  elements.candidateVerdict.hidden = true;
  if (elements.explanationDialog.open) elements.explanationDialog.close();
  elements.uploadSubmit.disabled = false;
  elements.uploadSubmit.textContent = "Run local comparison";
  if (hadResult) {
    elements.uploadMessage.className = "upload-comparison-message";
    elements.uploadMessage.textContent = "Inputs changed. Run local comparison again to see results for the current selection.";
  }
}

function updateUploadTask() {
  const isRegression = elements.uploadTaskSelector.value === "regression";
  for (const element of document.querySelectorAll(".classification-only")) {
    element.hidden = isRegression;
  }
  elements.uploadResults.hidden = true;
  elements.regressionResults.hidden = true;
  elements.uploadValidation.hidden = true;
  elements.candidateVerdict.hidden = true;
  elements.uploadMessage.textContent = isRegression
    ? "Upload two regressors and a numeric labelled CSV."
    : "Upload two to five classifiers and a labelled CSV.";
  updateUploadReadiness();
}

function updateUploadReadiness() {
  const models = uploadedModels();
  const dataset = elements.datasetUpload.files[0];
  const baseline = models[Number(elements.baselineModelSelector.value)];
  const candidate = models[Number(elements.candidateModelSelector.value)];
  const differentPair = Boolean(baseline && candidate && baseline !== candidate);
  const manifestReady = Boolean(
    elements.manifestUpload.files[0]
    || (elements.manifestLabelColumn.value && elements.manifestTrustModels.checked),
  );
  let manifestError = null;
  if (elements.manifestUpload.files[0]) {
    manifestError = currentUploadedManifestError();
  } else if (manifestReady) {
    try {
      selectedManifestFile();
    } catch (error) {
      manifestError = error.message;
    }
  }
  const selectionError = uploadSelectionError(models, elements.manifestUpload.files[0]);
  const ready = models.length >= 2 && Boolean(dataset) && differentPair
    && manifestReady && !manifestError && !selectionError;
  elements.readinessTask.textContent = elements.uploadTaskSelector.value === "regression"
    ? "Regression"
    : "Classification";
  elements.readinessDataset.textContent = dataset ? dataset.name : "Not selected";
  elements.readinessModelCount.textContent = `${models.length} selected`;
  elements.readinessManifest.textContent = elements.manifestUpload.files[0]
    ? manifestError ? "Needs attention" : elements.manifestUpload.files[0].name
    : manifestError ? "Needs attention" : manifestReady ? "Built from CSV columns" : "Not ready";
  elements.readinessBaseline.textContent = baseline ? baseline.name : "Not selected";
  elements.readinessCandidate.textContent = candidate ? candidate.name : "Not selected";
  elements.uploadReadinessStatus.textContent = ready ? "Ready to check" : "Incomplete";
  elements.uploadReadinessStatus.className = `readiness-status ${ready ? "ready" : "incomplete"}`;
  const missing = [];
  if (models.length < 2) missing.push("two trusted models");
  if (!dataset) missing.push("a labelled CSV");
  if (models.length >= 2 && !differentPair) missing.push("two different models for V1 and V2");
  if (!manifestReady) missing.push("a manifest or confirmed CSV column mapping");
  elements.uploadReadinessMessage.textContent = ready
    ? "Selections are complete. The next step checks every model before comparison."
    : selectionError || manifestError || `Still needed: ${missing.join(", ")}.`;
  updateClearUploadButtons();
}

function updateModelSelectors() {
  const files = uploadedModels();
  const additional = Array.from(elements.additionalModelsUpload.files);
  elements.additionalModelNames.replaceChildren();
  if (!additional.length) {
    const empty = document.createElement("span");
    empty.className = "selected-file-empty";
    empty.textContent = "No additional models selected";
    elements.additionalModelNames.append(empty);
  } else {
    for (const file of additional) {
      const name = document.createElement("span");
      name.className = "selected-file-name";
      name.title = file.name;
      const label = document.createElement("span");
      label.textContent = file.name;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "remove-additional-model";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove ${file.name}`);
      remove.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        const remaining = Array.from(elements.additionalModelsUpload.files)
          .filter((candidate) => candidate !== file);
        setInputFiles(elements.additionalModelsUpload, remaining);
        invalidateUploadComparison();
        updateModelSelectors();
      });
      name.append(label, remove);
      elements.additionalModelNames.append(name);
    }
  }
  const previousBaseline = elements.baselineModelSelector.value;
  const previousCandidate = elements.candidateModelSelector.value;
  for (const selector of [elements.baselineModelSelector, elements.candidateModelSelector]) {
    selector.replaceChildren();
    files.forEach((file, index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = file.name;
      selector.append(option);
    });
  }
  if (previousBaseline !== "" && files[Number(previousBaseline)]) {
    elements.baselineModelSelector.value = previousBaseline;
  } else if (files.length) {
    elements.baselineModelSelector.value = "0";
  }
  if (previousCandidate !== "" && files[Number(previousCandidate)]) {
    elements.candidateModelSelector.value = previousCandidate;
  } else if (files.length > 1) {
    elements.candidateModelSelector.value = "1";
  }
  const extraCount = elements.additionalModelsUpload.files.length;
  elements.modelCollectionMessage.textContent = extraCount > 3
    ? `Select at most three additional models. Remove ${extraCount - 3} before comparing.`
    : `${files.length} model${files.length === 1 ? "" : "s"} ready; the baseline is compared with every other model, and the candidate gets a detailed comparison.`;
  updateUploadReadiness();
}

function reportModelName(key, fallback) {
  return state.uploadComparison?.models?.[key]?.filename || fallback;
}

function renderReliabilityChart(model) {
  const chart = document.createElement("div");
  chart.className = "reliability-chart";
  chart.setAttribute("aria-label", `Reliability chart for ${model.filename}`);
  if (!model.supports_confidence || !Array.isArray(model.calibration_bins) || !model.calibration_bins.length) {
    chart.textContent = "Probability calibration is unavailable.";
    chart.classList.add("unavailable");
    return chart;
  }
  const legend = document.createElement("div");
  legend.className = "reliability-legend";
  legend.textContent = "Confidence / observed accuracy";
  chart.append(legend);
  for (const bin of model.calibration_bins) {
    const row = document.createElement("div");
    row.className = "reliability-row";
    row.title = `${formatPercent(bin.lower)}–${formatPercent(bin.upper)} · ${bin.samples} sample${bin.samples === 1 ? "" : "s"}`;
    const label = document.createElement("span");
    label.textContent = `${Math.round(bin.upper * 100)}%`;
    const tracks = document.createElement("div");
    tracks.className = "reliability-tracks";
    const confidenceBar = document.createElement("span");
    confidenceBar.className = "confidence-bar";
    confidenceBar.style.width = formatPercent(bin.mean_confidence);
    const accuracyBar = document.createElement("span");
    accuracyBar.className = "accuracy-bar";
    accuracyBar.style.width = formatPercent(bin.accuracy);
    tracks.append(confidenceBar, accuracyBar);
    const count = document.createElement("span");
    count.textContent = `n=${bin.samples}`;
    row.append(label, tracks, count);
    chart.append(row);
  }
  return chart;
}

function renderMultiModelMetrics(container, models, metrics) {
  if (!container) return;
  container.replaceChildren();
  const ordered = [...models].sort((a, b) => a.index - b.index);
  for (const metric of metrics) {
    const values = ordered.map((model) => model[metric.key] == null ? NaN : Number(model[metric.key]));
    const finite = values.filter(Number.isFinite);
    if (!finite.length) continue;
    const minimum = metric.percent ? 0 : Math.min(0, ...finite);
    const maximum = metric.percent ? 1 : Math.max(...finite);
    const panel = document.createElement("section");
    panel.className = "multi-model-metric";
    const heading = document.createElement("h3");
    heading.textContent = `${metric.label} · ${metric.direction}`;
    panel.append(heading);
    const sorted = ordered.map((model, index) => ({ model, value: values[index] })).sort((left, right) => {
      if (!Number.isFinite(left.value)) return 1;
      if (!Number.isFinite(right.value)) return -1;
      return metric.direction === "lower is better" ? left.value - right.value : right.value - left.value;
    });
    sorted.forEach(({ model, value }) => {
      const row = document.createElement("div");
      row.className = "multi-model-metric-row";
      const name = document.createElement("span");
      name.textContent = model.filename;
      name.title = model.filename;
      const track = document.createElement("span");
      track.className = "multi-model-metric-track";
      const fill = document.createElement("span");
      fill.className = "multi-model-metric-fill";
      fill.style.width = `${Number.isFinite(value) && maximum > minimum ? Math.max(2, 100 * (value - minimum) / (maximum - minimum)) : 0}%`;
      track.append(fill);
      const number = document.createElement("strong");
      number.textContent = Number.isFinite(value) ? (metric.percent ? formatPercent(value) : formatNumber(value)) : "—";
      row.append(name, track, number);
      panel.append(row);
    });
    container.append(panel);
  }
}

function renderMultiModelTable(container, title, note, headings, rows, collapsible = false) {
  if (!container) return;
  container.replaceChildren();
  if (!rows.length) return;
  const section = document.createElement(collapsible ? "details" : "section");
  section.className = `multi-model-detail${collapsible ? " multi-model-collapsible" : ""}`;
  const heading = document.createElement(collapsible ? "summary" : "h3");
  heading.textContent = collapsible ? `${title} · ${rows.length} examples` : title;
  const description = document.createElement("p");
  description.textContent = note;
  const scroll = document.createElement("div");
  scroll.className = "table-scroll";
  const table = document.createElement("table");
  table.className = "comparison-table multi-model-table";
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  for (const label of headings) {
    const cell = document.createElement("th");
    cell.textContent = label;
    headerRow.append(cell);
  }
  thead.append(headerRow);
  const tbody = document.createElement("tbody");
  for (const values of rows) {
    const row = document.createElement("tr");
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = typeof value === "object" ? value.text : value;
      if (typeof value === "object" && value.className) cell.className = value.className;
      row.append(cell);
    }
    tbody.append(row);
  }
  table.append(thead, tbody);
  scroll.append(table);
  section.append(heading, description, scroll);
  container.append(section);
}

function renderAgreementSelection() {
  const report = state.modelOverview;
  if (!report) return;
  const first = Number(elements.agreementFirstModel.value);
  const second = Number(elements.agreementSecondModel.value);
  if (first === second) {
    elements.agreementValue.textContent = "—";
    elements.agreementMessage.textContent = "Choose two different models.";
    return;
  }
  const pair = report.pairwise_agreements.find((item) =>
    item.left_index === Math.min(first, second) && item.right_index === Math.max(first, second));
  elements.agreementValue.textContent = pair ? formatPercent(pair.agreement) : "—";
  elements.agreementMessage.textContent = pair
    ? "Percentage of labelled samples for which both models predicted the same class."
    : "Agreement is unavailable for this pair.";
}

function renderBaselineComparison(report, baselineIndex, regression = false) {
  const baseline = report.models[baselineIndex];
  const container = regression ? elements.regressionBaselineComparison : elements.modelBaselineComparison;
  if (!baseline) return;
  const others = report.models.filter((model) => model.index !== baselineIndex);
  const rows = others.map((model) => {
    const left = Math.min(baselineIndex, model.index);
    const right = Math.max(baselineIndex, model.index);
    const pair = (regression ? report.pairwise_error_changes : report.pairwise_agreements)
      ?.find((item) => item.left_index === left && item.right_index === right);
    if (regression) {
      const improved = pair ? (baselineIndex === left ? pair.right_improved_count : pair.right_worsened_count) : null;
      const worsened = pair ? (baselineIndex === left ? pair.right_worsened_count : pair.right_improved_count) : null;
      return [model.filename, formatNumber(model.mae), formatNumber(model.mae - baseline.mae), String(improved ?? "—"), String(worsened ?? "—")];
    }
    const improved = pair ? (baselineIndex === left ? pair.left_wrong_right_correct : pair.left_correct_right_wrong) : null;
    const regressed = pair ? (baselineIndex === left ? pair.left_correct_right_wrong : pair.left_wrong_right_correct) : null;
    const change = (100 * (model.accuracy - baseline.accuracy)).toFixed(1);
    return [model.filename, formatPercent(model.accuracy), `${Number(change) > 0 ? "+" : ""}${change} pp`, String(improved ?? "—"), String(regressed ?? "—")];
  });
  renderMultiModelTable(
    container,
    `All models compared with ${baseline.filename}`,
    regression
      ? "Improved and worsened count samples with lower or higher absolute error than the chosen baseline."
      : "Improved means baseline wrong and comparison model correct; regressed means the reverse.",
    regression
      ? ["Comparison model", "MAE", "MAE change", "Improved", "Worsened"]
      : ["Comparison model", "Accuracy", "Accuracy change", "Improved", "Regressed"],
    rows,
  );
}

function renderModelOverview(report) {
  if (!report || !Array.isArray(report.models) || !Array.isArray(report.pairwise_agreements)) {
    throw new Error("The server returned an invalid multi-model overview.");
  }
  state.modelOverview = report;
  renderBaselineComparison(report, Number(elements.baselineModelSelector.value));
  renderMultiModelMetrics(elements.modelMetricComparison, report.models, [
    { key: "accuracy", label: "Accuracy", direction: "higher is better", percent: true },
    { key: "macro_f1", label: "Macro F1", direction: "higher is better", percent: true },
    { key: "expected_calibration_error", label: "ECE (models with probabilities)", direction: "lower is better", percent: true },
  ]);
  const orderedModels = [...report.models].sort((a, b) => a.index - b.index);
  renderMultiModelTable(
    elements.modelClassComparison,
    "Accuracy by actual class · all models",
    "Each column uses the same labelled rows for that class.",
    ["Actual class", "Samples", ...orderedModels.map((model) => model.filename)],
    (report.class_comparison || []).map((item) => [item.label, String(item.count), ...orderedModels.map((model) => formatPercent(item.accuracies[model.index]))]),
  );
  renderMultiModelTable(
    elements.modelSampleComparison,
    "Same samples · all model predictions",
    "Up to 30 examples, with disagreements shown first. ✓ means the prediction matches the actual label.",
    ["Sample", "Actual", ...orderedModels.map((model) => model.filename)],
    (report.sample_comparison || []).map((item) => [item.sample_id, item.actual, ...orderedModels.map((model) => ({
      text: `${item.predictions[model.index]} ${item.correct[model.index] ? "✓" : "✕"}`,
      className: item.correct[model.index] ? "prediction-correct" : "prediction-wrong",
    }))]),
    true,
  );
  elements.modelOverviewGrid.replaceChildren();
  const models = [...report.models].sort((left, right) => left.rank - right.rank);
  for (const model of models) {
    const card = document.createElement("article");
    card.className = `model-overview-card${model.index === report.best_model_index ? " best" : ""}`;
    const rank = document.createElement("span");
    rank.className = "rank";
    rank.textContent = model.index === report.best_model_index ? `Rank ${model.rank} · Best accuracy` : `Rank ${model.rank}`;
    const name = document.createElement("strong");
    name.textContent = model.filename;
    const fingerprint = document.createElement("small");
    fingerprint.className = "artifact-fingerprint";
    fingerprint.textContent = model.short_sha256
      ? `SHA-256 ${model.short_sha256}`
      : "Fingerprint unavailable";
    fingerprint.title = model.sha256 || "";
    const accuracy = document.createElement("span");
    accuracy.className = "accuracy";
    accuracy.textContent = `Accuracy ${formatPercent(model.accuracy)}`;
    const metrics = document.createElement("div");
    metrics.className = "model-metrics";
    const f1Metric = document.createElement("span");
    f1Metric.textContent = `Macro F1 ${formatPercent(model.macro_f1)}`;
    if (model.index === report.best_macro_f1_index) f1Metric.classList.add("best-metric");
    metrics.append(f1Metric);
    const count = document.createElement("small");
    count.textContent = `${model.correct_count} of ${report.dataset.rows} samples correct`;
    const calibration = document.createElement("div");
    calibration.className = "calibration-summary";
    if (model.supports_confidence) {
      const gapDirection = model.confidence_gap > 0 ? "overconfident" : model.confidence_gap < 0 ? "underconfident" : "aligned";
      calibration.textContent = `Mean confidence ${formatPercent(model.mean_confidence)} · ECE ${formatPercent(model.expected_calibration_error)} · ${gapDirection} by ${formatPercent(Math.abs(model.confidence_gap))}`;
    } else {
      calibration.textContent = "Calibration unavailable: model has no probability output";
    }
    const calibrationDetails = document.createElement("details");
    calibrationDetails.className = "calibration-details";
    const calibrationToggle = document.createElement("summary");
    calibrationToggle.textContent = "Confidence by bin";
    calibrationDetails.append(calibrationToggle, renderReliabilityChart(model));
    card.append(rank, name, fingerprint, accuracy, metrics, count, calibration, calibrationDetails);
    elements.modelOverviewGrid.append(card);
  }
  for (const selector of [elements.agreementFirstModel, elements.agreementSecondModel]) {
    selector.replaceChildren();
    orderedModels.forEach((model) => {
      const option = document.createElement("option");
      option.value = String(model.index);
      option.textContent = model.filename;
      selector.append(option);
    });
  }
  elements.agreementFirstModel.value = elements.baselineModelSelector.value;
  elements.agreementSecondModel.value = elements.candidateModelSelector.value;
  renderAgreementSelection();
}

function renderRegressionModelOverview(report) {
  if (!report || report.task !== "regression" || !Array.isArray(report.models)) {
    throw new Error("The server returned an invalid regression model overview.");
  }
  state.regressionOverview = report;
  renderBaselineComparison(report, Number(elements.baselineModelSelector.value), true);
  renderMultiModelMetrics(elements.regressionMetricComparison, report.models, [
    { key: "mae", label: "MAE", direction: "lower is better" },
    { key: "rmse", label: "RMSE", direction: "lower is better" },
    { key: "r2", label: "R²", direction: "higher is better" },
  ]);
  const orderedModels = [...report.models].sort((a, b) => a.index - b.index);
  renderMultiModelTable(
    elements.regressionSampleComparison,
    "Same samples · all model predictions",
    "Up to 30 labelled rows with the largest gap between model absolute errors. Each model cell shows prediction and absolute error; lower error is better.",
    ["Sample", "Actual", ...orderedModels.map((model) => model.filename)],
    (report.sample_comparison || []).map((item) => [item.sample_id, formatNumber(item.actual), ...orderedModels.map((model) =>
      `${formatNumber(item.predictions[model.index])} (error ${formatNumber(item.absolute_errors[model.index])})`)]),
    true,
  );
  elements.regressionModelOverviewGrid.replaceChildren();
  const models = [...report.models].sort((left, right) => left.rank - right.rank);
  for (const model of models) {
    const card = document.createElement("article");
    card.className = `model-overview-card${model.index === report.best_model_index ? " best" : ""}`;
    const rank = document.createElement("span");
    rank.className = "rank";
    rank.textContent = model.index === report.best_model_index ? `Rank ${model.rank} · Lowest MAE` : `Rank ${model.rank}`;
    const name = document.createElement("strong");
    name.textContent = model.filename;
    const fingerprint = document.createElement("small");
    fingerprint.className = "artifact-fingerprint";
    fingerprint.textContent = model.short_sha256
      ? `SHA-256 ${model.short_sha256}`
      : "Fingerprint unavailable";
    fingerprint.title = model.sha256 || "";
    const mae = document.createElement("span");
    mae.className = "accuracy";
    mae.textContent = `MAE ${formatNumber(model.mae)}`;
    const metrics = document.createElement("small");
    metrics.textContent = `RMSE ${formatNumber(model.rmse)} · R² ${formatNumber(model.r2)}`;
    card.append(rank, name, fingerprint, mae, metrics);
    elements.regressionModelOverviewGrid.append(card);
  }
}

function renderUploadValidation(report) {
  if (!report || !Array.isArray(report.models) || typeof report.ready !== "boolean") {
    throw new Error("The server returned an invalid compatibility report.");
  }
  state.uploadValidation = report;
  elements.uploadValidation.classList.toggle("ready", report.ready);
  elements.uploadValidation.classList.toggle("blocked", !report.ready);
  elements.uploadValidationSummary.textContent = report.ready
    ? report.task === "regression"
      ? `All ${report.models.length} regression models accept ${report.dataset.feature_count} features and return finite numeric predictions.`
      : `All ${report.models.length} models accept ${report.dataset.feature_count} features and are ready.`
    : "At least one model is incompatible. Resolve the highlighted item before comparing.";
  elements.uploadValidationGrid.replaceChildren();
  for (const model of report.models) {
    const card = document.createElement("article");
    card.className = `validation-card ${model.compatible ? "compatible" : "incompatible"}`;
    const name = document.createElement("strong");
    name.textContent = model.filename;
    const status = document.createElement("span");
    status.className = "validation-status";
    status.textContent = model.compatible ? "Compatible" : "Needs attention";
    const detail = document.createElement("span");
    detail.textContent = model.compatible
      ? report.task === "regression"
        ? `${model.model_type} · numeric prediction ready`
        : `${model.model_type}${model.supports_confidence ? " · confidence available" : " · no probability confidence"}`
      : model.message;
    card.append(name, status, detail);
    elements.uploadValidationGrid.append(card);
  }
  elements.uploadValidation.hidden = false;
}

function candidateVerdictData(task, summary, v1Name, v2Name) {
  let verdict = "inconclusive";
  let message;
  let evidence;
  if (task === "classification") {
    if (summary.mcnemar_significant && summary.accuracy_change > 0) verdict = "improvement";
    if (summary.mcnemar_significant && summary.accuracy_change < 0) verdict = "regression";
    message = verdict === "improvement"
      ? `${v2Name} has significantly higher paired accuracy than ${v1Name} on the supplied labelled samples.`
      : verdict === "regression"
        ? `${v2Name} has significantly lower paired accuracy than ${v1Name} on the supplied labelled samples.`
        : `The observed accuracy difference between ${v1Name} and ${v2Name} is not statistically conclusive on these samples.`;
    evidence = {
      method: "exact_mcnemar",
      alpha: summary.mcnemar_alpha,
      p_value: summary.mcnemar_exact_p,
      accuracy_change: summary.accuracy_change,
    };
  } else {
    if (summary.mae_change_ci_95.upper < 0) verdict = "improvement";
    if (summary.mae_change_ci_95.lower > 0) verdict = "regression";
    message = verdict === "improvement"
      ? `${v2Name} has a supported reduction in MAE compared with ${v1Name} on the supplied labelled samples.`
      : verdict === "regression"
        ? `${v2Name} has a supported increase in MAE compared with ${v1Name} on the supplied labelled samples.`
        : `The paired MAE interval for ${v1Name} and ${v2Name} crosses zero, so the direction is not conclusive.`;
    evidence = {
      method: summary.mae_change_ci_95.method,
      confidence_level: 0.95,
      mae_change: summary.mae_change,
      interval_lower: summary.mae_change_ci_95.lower,
      interval_upper: summary.mae_change_ci_95.upper,
      resamples: summary.mae_change_ci_95.resamples,
    };
  }
  return {
    task,
    verdict,
    label: verdict === "improvement"
    ? "Improvement supported"
      : verdict === "regression" ? "Regression supported" : "Inconclusive",
    baseline_model: v1Name,
    candidate_model: v2Name,
    message,
    evidence,
    limitation: "Evidence for review, not an automatic deployment decision.",
  };
}

function renderCandidateVerdict(task, summary, v1Name, v2Name) {
  const result = candidateVerdictData(task, summary, v1Name, v2Name);
  elements.candidateVerdict.className = `content-section candidate-verdict supported-${result.verdict}`;
  elements.candidateVerdictStatus.className = `candidate-verdict-status ${result.verdict}`;
  elements.candidateVerdictStatus.textContent = result.label;
  elements.candidateVerdictMessage.textContent = `${result.message} This is evidence for review, not an automatic deployment decision.`;
  elements.candidateVerdict.hidden = false;
}

function downloadLocalFile(filename, content, mediaType) {
  const blob = new Blob([content], { type: mediaType });
  const link = document.createElement("a");
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function exportTimestamp() {
  return new Date().toISOString().replace(/[:.]/g, "-");
}

function comparisonForExport() {
  const thresholds = triageThresholds();
  const samples = state.uploadComparison.samples.map((sample) => ({
    ...sample,
    ...sampleTriage(sample),
  }));
  return {
    ...state.uploadComparison,
    summary: {
      ...state.uploadComparison.summary,
      high_confidence_threshold: thresholds.confidence,
      explanation_similarity_threshold: thresholds.explanation,
      v2_high_confidence_wrong_count: samples.filter((sample) => sample.v2_high_confidence_wrong).length,
      high_confidence_regression_count: samples.filter((sample) => sample.high_confidence_regression).length,
      explanation_drift_count: samples.filter((sample) => sample.explanation_drift).length,
      hidden_explanation_drift_count: samples.filter((sample) => sample.hidden_explanation_drift).length,
    },
    samples,
  };
}

function explanationPolicyForExport(report = state.uploadComparison) {
  const summary = report?.summary || {};
  const v1 = report?.explanations?.v1 || {};
  const v2 = report?.explanations?.v2 || {};
  return {
    baseline: {
      model: report?.models?.v1?.filename || "Model V1",
      method: v1.method || null,
      label: v1.label || "Explanation unavailable",
      note: v1.note || null,
    },
    candidate: {
      model: report?.models?.v2?.filename || "Model V2",
      method: v2.method || null,
      label: v2.label || "Explanation unavailable",
      note: v2.note || null,
    },
    similarity_threshold: summary.explanation_similarity_threshold ?? null,
    threshold_source: summary.explanation_similarity_threshold_source || null,
    calibrated: Boolean(summary.explanation_similarity_threshold_calibrated),
    automatic_review_enabled: Boolean(summary.explanation_similarity_threshold_calibrated),
    interpretation: summary.explanation_similarity_threshold_calibrated
      ? "Method-compatible calibrated threshold; explanation drift can enter automatic review."
      : "Visual comparison only; explanation drift counts are exploratory and do not trigger confirmatory review.",
  };
}

function downloadComparisonJson() {
  if (!state.uploadComparison || !state.modelOverview) return;
  const artifact = {
    triage_settings: triageThresholds(),
    exported_at: new Date().toISOString(),
    validation: state.uploadValidation,
    overview: state.modelOverview,
    candidate_verdict: candidateVerdictData(
      "classification",
      state.uploadComparison.summary,
      state.uploadComparison.models?.v1?.filename || "Model V1",
      state.uploadComparison.models?.v2?.filename || "Model V2",
    ),
    explanation_policy: explanationPolicyForExport(),
    comparison: comparisonForExport(),
  };
  downloadLocalFile(
    `xai-comparison-${exportTimestamp()}.json`,
    JSON.stringify(artifact, null, 2),
    "application/json",
  );
}

function downloadComparisonSummary() {
  if (!state.uploadComparison) return;
  const report = comparisonForExport();
  const summary = report.summary;
  const v1Name = report.models?.v1?.filename || "Model V1";
  const v2Name = report.models?.v2?.filename || "Model V2";
  const verdict = candidateVerdictData("classification", summary, v1Name, v2Name);
  const explanationPolicy = explanationPolicyForExport(report);
  const lines = [
    "# Classification model comparison summary",
    "",
    `- Baseline (V1): ${v1Name}`,
    `- Candidate (V2): ${v2Name}`,
    `- Labelled samples: ${summary.total_samples}`,
    `- V1 accuracy: ${formatPercent(summary.v1_accuracy)}`,
    `- V2 accuracy: ${formatPercent(summary.v2_accuracy)}`,
    `- V1 macro F1: ${formatPercent(summary.v1_macro_f1)}`,
    `- V2 macro F1: ${formatPercent(summary.v2_macro_f1)}`,
    `- Accuracy change: ${summary.accuracy_change > 0 ? "+" : ""}${formatPercent(summary.accuracy_change)}`,
    `- Prediction agreement: ${formatPercent(summary.prediction_agreement)}`,
    "",
    "## Paired evidence conclusion",
    "",
    `**${verdict.label}.** ${verdict.message}`,
    "",
    `Exact McNemar p-value: ${formatPValue(summary.mcnemar_exact_p)} (alpha ${summary.mcnemar_alpha}).`,
    "",
    "## Explanation method and review policy",
    "",
    `- V1 method: ${explanationPolicy.baseline.label}`,
    `- V2 method: ${explanationPolicy.candidate.label}`,
    `- Similarity threshold: ${explanationPolicy.similarity_threshold === null ? "Unavailable" : formatSimilarity(explanationPolicy.similarity_threshold)}`,
    `- Threshold source: ${explanationPolicy.threshold_source || "Not supplied"}`,
    `- Calibrated: ${explanationPolicy.calibrated ? "Yes" : "No"}`,
    `- Automatic explanation review: ${explanationPolicy.automatic_review_enabled ? "Enabled" : "Disabled"}`,
    `- Interpretation: ${explanationPolicy.interpretation}`,
    "",
    "## Sample transitions",
    "",
    `- Both correct: ${summary.both_correct}`,
    `- Wrong to correct: ${summary.v1_wrong_v2_correct}`,
    `- Correct to wrong: ${summary.v1_correct_v2_wrong}`,
    `- Both wrong: ${summary.both_wrong}`,
    "",
    "## Interpretation boundary",
    "",
    verdict.limitation,
    "The result describes only the supplied labelled sample and uploaded model artifacts.",
    "",
  ];
  downloadLocalFile(
    `xai-comparison-summary-${exportTimestamp()}.md`,
    lines.join("\n"),
    "text/markdown;charset=utf-8",
  );
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function downloadSamplesCsv() {
  if (!state.uploadComparison) return;
  const columns = [
    "v1_model", "v2_model", "sample_id", "actual", "v1_prediction", "v1_confidence",
    "v2_prediction", "v2_confidence", "transition", "prediction_changed",
    "v1_high_confidence_wrong", "v2_high_confidence_wrong", "high_confidence_regression",
    "explanation_similarity", "explanation_drift", "hidden_explanation_drift",
  ];
  const rows = state.uploadComparison.samples.map((sample) => {
    const record = {
      ...sample,
      ...sampleTriage(sample),
      v1_model: reportModelName("v1", "Model V1"),
      v2_model: reportModelName("v2", "Model V2"),
    };
    return columns.map((column) => csvCell(record[column])).join(",");
  });
  downloadLocalFile(
    `xai-samples-${exportTimestamp()}.csv`,
    `${columns.join(",")}\n${rows.join("\n")}\n`,
    "text/csv;charset=utf-8",
  );
}

function downloadRegressionJson() {
  if (!state.regressionComparison || !state.regressionOverview) return;
  downloadLocalFile(
    `xai-regression-comparison-${exportTimestamp()}.json`,
    JSON.stringify({
      exported_at: new Date().toISOString(),
      overview: state.regressionOverview,
      validation: state.uploadValidation,
      candidate_verdict: candidateVerdictData(
        "regression",
        state.regressionComparison.summary,
        state.regressionComparison.models?.v1?.filename || "Model V1",
        state.regressionComparison.models?.v2?.filename || "Model V2",
      ),
      comparison: state.regressionComparison,
    }, null, 2),
    "application/json",
  );
}

function downloadRegressionSummary() {
  if (!state.regressionComparison) return;
  const report = state.regressionComparison;
  const summary = report.summary;
  const v1Name = report.models?.v1?.filename || "Model V1";
  const v2Name = report.models?.v2?.filename || "Model V2";
  const verdict = candidateVerdictData("regression", summary, v1Name, v2Name);
  const interval = summary.mae_change_ci_95;
  const lines = [
    "# Regression model comparison summary",
    "",
    `- Baseline (V1): ${v1Name}`,
    `- Candidate (V2): ${v2Name}`,
    `- Labelled samples: ${summary.total_samples}`,
    `- V1 MAE: ${formatNumber(summary.v1.mae)}`,
    `- V2 MAE: ${formatNumber(summary.v2.mae)}`,
    `- MAE change: ${summary.mae_change > 0 ? "+" : ""}${formatNumber(summary.mae_change)}`,
    `- MAE change 95% CI: ${formatNumber(interval.lower)} to ${formatNumber(interval.upper)}`,
    `- V1 RMSE / R²: ${formatNumber(summary.v1.rmse)} / ${formatNumber(summary.v1.r2)}`,
    `- V2 RMSE / R²: ${formatNumber(summary.v2.rmse)} / ${formatNumber(summary.v2.r2)}`,
    "",
    "## Paired evidence conclusion",
    "",
    `**${verdict.label}.** ${verdict.message}`,
    "",
    "## Sample-level error changes",
    "",
    `- Improved: ${summary.improved_count}`,
    `- Worsened: ${summary.worsened_count}`,
    `- Unchanged: ${summary.unchanged_count}`,
    "",
    "## Interpretation boundary",
    "",
    verdict.limitation,
    "The result describes only the supplied labelled sample and uploaded model artifacts.",
    "",
  ];
  downloadLocalFile(
    `xai-regression-summary-${exportTimestamp()}.md`,
    lines.join("\n"),
    "text/markdown;charset=utf-8",
  );
}

function downloadRegressionSamplesCsv() {
  if (!state.regressionComparison) return;
  const columns = [
    "v1_model", "v2_model", "sample_id", "actual", "v1_prediction",
    "v1_absolute_error", "v2_prediction", "v2_absolute_error",
    "absolute_error_change", "outcome",
  ];
  const rows = state.regressionComparison.samples.map((sample) => {
    const record = {
      ...sample,
      v1_model: state.regressionComparison.models?.v1?.filename || "Model V1",
      v2_model: state.regressionComparison.models?.v2?.filename || "Model V2",
    };
    return columns.map((column) => csvCell(record[column])).join(",");
  });
  downloadLocalFile(
    `xai-regression-samples-${exportTimestamp()}.csv`,
    `${columns.join(",")}\n${rows.join("\n")}\n`,
    "text/csv;charset=utf-8",
  );
}

function downloadRegressionRankingCsv() {
  if (!state.regressionOverview) return;
  const columns = ["rank", "filename", "mae", "rmse", "r2"];
  const rows = [...state.regressionOverview.models]
    .sort((left, right) => left.rank - right.rank)
    .map((model) => columns.map((column) => csvCell(model[column])).join(","));
  downloadLocalFile(
    `xai-regression-ranking-${exportTimestamp()}.csv`,
    `${columns.join(",")}\n${rows.join("\n")}\n`,
    "text/csv;charset=utf-8",
  );
}

function renderPixelHeatmap(container, values) {
  container.replaceChildren();
  if (!Array.isArray(values) || !values.length || !Array.isArray(values[0])) {
    container.textContent = "Explanation unavailable";
    container.classList.add("unavailable");
    return;
  }
  container.classList.remove("unavailable");
  container.style.gridTemplateColumns = `repeat(${values[0].length}, 1fr)`;
  for (const row of values) {
    for (const rawValue of row) {
      const value = Number(rawValue);
      const cell = document.createElement("span");
      const intensity = Math.min(1, Math.abs(value));
      cell.style.background = value >= 0
        ? `rgba(239, 100, 54, ${0.08 + intensity * 0.92})`
        : `rgba(40, 125, 174, ${0.08 + intensity * 0.92})`;
      cell.title = `Normalized contribution: ${value.toFixed(3)}`;
      container.append(cell);
    }
  }
}

function openExplanation(sample) {
  elements.explanationDialogTitle.textContent = `Sample ${sample.sample_id}`;
  elements.explanationMeta.replaceChildren();
  const facts = [
    `Actual: ${sample.actual}`,
    `V1: ${sample.v1_prediction} (${formatConfidence(sample.v1_confidence)})`,
    `V2: ${sample.v2_prediction} (${formatConfidence(sample.v2_confidence)})`,
    transitionLabels[sample.transition] || sample.transition,
    `Explanation similarity: ${formatSimilarity(sample.explanation_similarity)}`,
  ];
  for (const fact of facts) {
    const item = document.createElement("span");
    item.textContent = fact;
    elements.explanationMeta.append(item);
  }
  elements.explanationOriginal.src = sample.image_data_url || "";
  elements.explanationOriginal.hidden = !sample.image_data_url;
  renderPixelHeatmap(elements.v1Heatmap, sample.v1_explanation);
  renderPixelHeatmap(elements.v2Heatmap, sample.v2_explanation);
  const v1Method = state.uploadComparison.explanations?.v1?.label || "Explanation";
  const v2Method = state.uploadComparison.explanations?.v2?.label || "Explanation";
  elements.v1HeatmapCaption.textContent = `${reportModelName("v1", "Model V1")} · ${v1Method} toward “${sample.v1_prediction}”`;
  elements.v2HeatmapCaption.textContent = `${reportModelName("v2", "Model V2")} · ${v2Method} toward “${sample.v2_prediction}”`;
  elements.v1Heatmap.title = state.uploadComparison.explanations?.v1?.note || "";
  elements.v2Heatmap.title = state.uploadComparison.explanations?.v2?.note || "";
  elements.explanationBoundary.textContent = state.uploadComparison.explanations?.interpretation
    || "The map describes feature contributions, not causal effects.";
  elements.explanationDialog.showModal();
}

async function generateSampleExplanation(sample, sampleIndex, button) {
  const files = state.uploadComparisonFiles;
  if (!files) return;
  const revision = state.uploadSelectionRevision;
  button.disabled = true;
  button.textContent = "Generating…";
  try {
    const form = new FormData();
    form.append("model_v1", files.modelV1);
    form.append("model_v2", files.modelV2);
    form.append("dataset", files.dataset);
    form.append("manifest", files.manifest);
    form.append("sample_index", String(sampleIndex));
    const result = await fetchUploadReport(
      "/api/classification/sample-explanation", () => form, "Sample explanation",
    );
    if (revision !== state.uploadSelectionRevision) return;
    sample.v1_explanation = result.v1_explanation;
    sample.v2_explanation = result.v2_explanation;
    sample.explanation_similarity = result.explanation_similarity;
    button.textContent = "Compare maps";
    button.disabled = false;
    openExplanation(sample);
    renderUploadSamples();
  } catch (error) {
    if (revision !== state.uploadSelectionRevision) return;
    button.textContent = "Retry maps";
    button.disabled = false;
    button.title = error.message;
    elements.uploadTableNote.textContent = `Could not generate sample heatmaps: ${error.message}`;
  }
}

function fillSampleClassFilter(selector, samples, field, allLabel) {
  selector.replaceChildren(new Option(allLabel, "all"));
  const classes = [...new Set(samples.map((sample) => String(sample[field])))].sort(
    (left, right) => left.localeCompare(right, undefined, {numeric: true}),
  );
  for (const className of classes) selector.add(new Option(className, className));
}

function renderUploadSamples() {
  const report = state.uploadComparison;
  if (!report) return;
  const selected = elements.uploadTransitionFilter.value;
  const matching = report.samples.filter((sample) => {
    if (elements.sampleActualFilter.value !== "all"
      && String(sample.actual) !== elements.sampleActualFilter.value) return false;
    if (elements.sampleV1PredictionFilter.value !== "all"
      && String(sample.v1_prediction) !== elements.sampleV1PredictionFilter.value) return false;
    if (elements.sampleV2PredictionFilter.value !== "all"
      && String(sample.v2_prediction) !== elements.sampleV2PredictionFilter.value) return false;
    if (state.selectedPredictionFlow && (
      sample.v1_prediction !== state.selectedPredictionFlow.from
      || sample.v2_prediction !== state.selectedPredictionFlow.to
    )) return false;
    const triage = sampleTriage(sample);
    if (selected === "all") return true;
    if (selected === "v2_high_confidence_wrong") return triage.v2_high_confidence_wrong;
    if (selected === "high_confidence_regression") return triage.high_confidence_regression;
    if (selected === "explanation_drift") return triage.explanation_drift;
    if (selected === "hidden_explanation_drift") return triage.hidden_explanation_drift;
    return sample.transition === selected;
  });
  const displayed = matching.slice(0, state.sampleDisplayLimit);
  elements.uploadSampleResults.replaceChildren();
  for (const sample of displayed) {
    const triage = sampleTriage(sample);
    const row = document.createElement("tr");
    if (sample.transition === "v1_correct_v2_wrong") row.className = "regression-row";
    if (sample.transition === "v1_wrong_v2_correct") row.className = "improvement-row";
    if (triage.v2_high_confidence_wrong) row.classList.add("high-confidence-risk-row");
    if (triage.hidden_explanation_drift) row.classList.add("explanation-drift-row");
    const imageCell = document.createElement("td");
    if (sample.image_data_url) {
      const link = document.createElement("a");
      link.href = sample.image_data_url;
      link.target = "_blank";
      link.rel = "noopener";
      link.title = `Open ${sample.image_name || "sample image"}`;
      const thumbnail = document.createElement("img");
      thumbnail.className = "sample-thumbnail";
      thumbnail.src = sample.image_data_url;
      thumbnail.alt = `Sample ${sample.sample_id}`;
      link.append(thumbnail);
      imageCell.append(link);
    } else {
      imageCell.textContent = "—";
    }
    row.append(imageCell);
    const values = [
      sample.sample_id,
      sample.actual,
      sample.v1_prediction,
      formatConfidence(sample.v1_confidence),
      sample.v2_prediction,
      formatConfidence(sample.v2_confidence),
      formatSimilarity(sample.explanation_similarity),
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    const transitionCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `transition-pill ${sample.transition}`;
    badge.textContent = transitionLabels[sample.transition] || sample.transition;
    transitionCell.append(badge);
    row.append(transitionCell);
    const explanationCell = document.createElement("td");
    const explanationButton = document.createElement("button");
    explanationButton.className = "explanation-button";
    explanationButton.type = "button";
    const available = Array.isArray(sample.v1_explanation) && Array.isArray(sample.v2_explanation);
    const canGenerate = !available && Boolean(state.uploadComparisonFiles)
      && Array.isArray(report.explanations?.image_shape)
      && report.explanations?.v1?.method !== "unavailable"
      && report.explanations?.v2?.method !== "unavailable";
    explanationButton.textContent = available ? "Compare maps" : canGenerate ? "Generate maps" : "Unavailable";
    explanationButton.disabled = !available && !canGenerate;
    if (available) explanationButton.addEventListener("click", () => openExplanation(sample));
    if (canGenerate) explanationButton.addEventListener("click", () =>
      generateSampleExplanation(sample, report.samples.indexOf(sample), explanationButton));
    explanationCell.append(explanationButton);
    row.append(explanationCell);
    elements.uploadSampleResults.append(row);
  }
  const pathPrefix = state.selectedPredictionFlow
    ? `${state.selectedPredictionFlow.from} → ${state.selectedPredictionFlow.to}: ` : "";
  elements.uploadTableNote.textContent = pathPrefix + (matching.length > displayed.length
    ? `Showing the first ${displayed.length} of ${matching.length} matching samples.`
    : `Showing ${matching.length} matching sample${matching.length === 1 ? "" : "s"}.`);
  elements.uploadShowMoreSamples.hidden = matching.length <= displayed.length;
}

function renderTransitionDetails() {
  const report = state.uploadComparison;
  if (!report) return;
  const selected = elements.transitionDetailFilter.value;
  const matching = report.samples.filter((sample) => selected === "all" || sample.transition === selected);
  const displayed = matching.slice(0, 100);
  elements.transitionDetailResults.replaceChildren();
  for (const sample of displayed) {
    const row = document.createElement("tr");
    if (sample.transition === "v1_correct_v2_wrong") row.className = "regression-row";
    if (sample.transition === "v1_wrong_v2_correct") row.className = "improvement-row";
    for (const value of [sample.sample_id, sample.actual, sample.v1_prediction, sample.v2_prediction]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    const transitionCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `transition-pill ${sample.transition}`;
    badge.textContent = transitionLabels[sample.transition] || sample.transition;
    transitionCell.append(badge);
    row.append(transitionCell);
    elements.transitionDetailResults.append(row);
  }
  elements.transitionDetailCount.textContent = `Showing ${displayed.length} of ${matching.length} matching samples`;
}

function renderPredictionFlows() {
  const report = state.uploadComparison;
  if (!report) return;
  const groups = new Map();
  for (const sample of report.samples) {
    if (sample.v1_prediction === sample.v2_prediction) continue;
    const key = JSON.stringify([sample.v1_prediction, sample.v2_prediction]);
    if (!groups.has(key)) groups.set(key, {
      from: sample.v1_prediction, to: sample.v2_prediction,
      improved: 0, regressed: 0, changedWrongClass: 0, count: 0,
    });
    const group = groups.get(key);
    group.count += 1;
    if (sample.transition === "v1_wrong_v2_correct") group.improved += 1;
    else if (sample.transition === "v1_correct_v2_wrong") group.regressed += 1;
    else group.changedWrongClass += 1;
  }
  const paths = [...groups.values()].sort((a, b) => b.count - a.count ||
    String(a.from).localeCompare(String(b.from)) || String(a.to).localeCompare(String(b.to)));
  const changed = paths.reduce((sum, path) => sum + path.count, 0);
  const improved = paths.reduce((sum, path) => sum + path.improved, 0);
  const regressed = paths.reduce((sum, path) => sum + path.regressed, 0);
  const changedWrongClass = changed - improved - regressed;
  elements.predictionFlowSummary.textContent = `${changed} of ${report.samples.length} images changed predicted class · ${improved} became correct · ${regressed} became wrong · ${changedWrongClass} changed between wrong classes.`;
  elements.predictionFlowList.replaceChildren();
  for (const path of (state.showAllPredictionFlows ? paths : paths.slice(0, 12))) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "prediction-flow-row";
    if (state.selectedPredictionFlow?.from === path.from && state.selectedPredictionFlow?.to === path.to) {
      button.classList.add("selected");
    }
    const imageCount = `${path.count} image${path.count === 1 ? "" : "s"}`;
    button.setAttribute("aria-label", `${path.from} to ${path.to}, ${imageCount}; inspect samples`);
    const label = document.createElement("strong");
    label.textContent = `${path.from} → ${path.to}`;
    const count = document.createElement("span");
    count.className = "prediction-flow-count";
    count.textContent = imageCount;
    const track = document.createElement("span");
    track.className = "prediction-flow-track";
    for (const [kind, value] of [["improved", path.improved], ["regressed", path.regressed], ["changed-wrong", path.changedWrongClass]]) {
      if (!value) continue;
      const segment = document.createElement("i");
      segment.className = kind;
      segment.style.width = `${100 * value / path.count}%`;
      track.append(segment);
    }
    const detail = document.createElement("small");
    detail.textContent = `${path.improved} fixed · ${path.regressed} regressed · ${path.changedWrongClass} wrong class changed`;
    button.append(label, count, track, detail);
    button.addEventListener("click", () => {
      state.selectedPredictionFlow = {from: path.from, to: path.to};
      elements.uploadTransitionFilter.value = "all";
      elements.sampleTransitionHeaderFilter.value = "all";
      renderPredictionFlows();
      renderUploadSamples();
      document.querySelector("#sample-results-heading").scrollIntoView({behavior: "smooth", block: "start"});
    });
    elements.predictionFlowList.append(button);
  }
  elements.predictionFlowShowAll.hidden = paths.length <= 12;
  elements.predictionFlowShowAll.textContent = state.showAllPredictionFlows ? "Show top 12 paths" : `Show all ${paths.length} paths`;
  elements.predictionFlowClear.hidden = !state.selectedPredictionFlow;
}

function renderDriftGallery() {
  if (!state.uploadComparison) return;
  const threshold = triageThresholds().explanation;
  const matching = state.uploadComparison.samples.filter(
    (sample) => sampleTriage(sample).hidden_explanation_drift,
  );
  elements.driftGallery.replaceChildren();
  elements.driftGallerySummary.textContent =
    `Showing up to six cases below ${formatPercent(threshold)} similarity where the predicted class stayed unchanged.`;
  elements.driftGalleryEmpty.hidden = matching.length > 0;
  elements.driftGalleryEmpty.textContent = matching.length
    ? ""
    : "No hidden explanation-drift cases were found at the current threshold.";
  for (const sample of matching.slice(0, 6)) {
    const card = document.createElement("article");
    card.className = "drift-card";
    if (sample.image_data_url) {
      const image = document.createElement("img");
      image.className = "sample-thumbnail";
      image.src = sample.image_data_url;
      image.alt = `Sample ${sample.sample_id}`;
      card.append(image);
    } else {
      const placeholder = document.createElement("div");
      placeholder.className = "sample-thumbnail sample-placeholder";
      placeholder.textContent = "No image";
      card.append(placeholder);
    }
    const copy = document.createElement("div");
    copy.className = "drift-card-copy";
    const title = document.createElement("strong");
    title.textContent = `Sample ${sample.sample_id} · ${formatSimilarity(sample.explanation_similarity)}`;
    const detail = document.createElement("span");
    detail.textContent = `Both models predicted ${sample.v1_prediction}; actual class ${sample.actual}.`;
    const button = document.createElement("button");
    button.className = "explanation-button";
    button.type = "button";
    button.textContent = "Compare heatmaps";
    button.addEventListener("click", () => openExplanation(sample));
    copy.append(title, detail, button);
    card.append(copy);
    elements.driftGallery.append(card);
  }
}

function renderTriageSummary() {
  if (!state.uploadComparison) return;
  const report = state.uploadComparison;
  const thresholds = triageThresholds();
  const triage = report.samples.map(sampleTriage);
  const candidateRiskCount = triage.filter((item) => item.v2_high_confidence_wrong).length;
  const regressionRiskCount = triage.filter((item) => item.high_confidence_regression).length;
  const hiddenDriftCount = triage.filter((item) => item.hidden_explanation_drift).length;
  const explanationCount = report.samples.filter(
    (sample) => sample.explanation_similarity !== null && sample.explanation_similarity !== undefined,
  ).length;
  const v1Name = report.models?.v1?.filename || "Model V1";
  const v2Name = report.models?.v2?.filename || "Model V2";
  elements.confidenceRiskSummary.textContent =
    `${v2Name} made ${candidateRiskCount} wrong prediction${candidateRiskCount === 1 ? "" : "s"} `
    + `at or above ${formatPercent(thresholds.confidence)} confidence; ${regressionRiskCount} were regressions from a correct ${v1Name} result. `
    + `${explanationCount} samples had comparable explanation maps; ${hiddenDriftCount} kept the same prediction with similarity below ${formatPercent(thresholds.explanation)}.`;
  renderDriftGallery();
}

function renderTabularExplanations(report, v1Name, v2Name) {
  const explanations = report.feature_explanations;
  const methodGroups = explanations?.methods
    ? Object.entries(explanations.methods).map(([key, value]) => ({ key, ...value }))
    : explanations ? [{
      key: explanations.v1?.method || "explanation",
      label: explanations.v1?.label || "Explanation",
      v1: explanations.v1,
      v2: explanations.v2,
    }] : [];
  const availableGroups = methodGroups.filter((group) =>
    [group.v1, group.v2].every(
      (item) => item?.available && Array.isArray(item.features) && item.features.length,
    ));
  const available = availableGroups.length > 0;
  elements.tabularExplanationPanel.hidden = !available;
  elements.tabularExplanationLink.hidden = !available;
  elements.imageExplanationLink.hidden = Boolean(available);
  elements.tabularExplanationGrid.replaceChildren();
  elements.multiModelExplanationConsensus.replaceChildren();
  if (!available) return;
  const consensus = state.modelOverview?.explanation_consensus;
  if (consensus?.model_count >= 2 && Array.isArray(consensus.features)) {
    const panel = document.createElement("section");
    panel.className = "multi-model-explanation-consensus";
    const title = document.createElement("h3");
    title.textContent = `Shared feature ranking across ${consensus.model_count} distinct models`;
    const note = document.createElement("p");
    note.textContent = `Exploratory LIME ranking on the same ${consensus.sample_rows_per_model} rows per compatible model. Bars count how many distinct models put a feature in their top five; this is a ranking summary, not a combined prediction.${consensus.duplicate_model_count ? ` ${consensus.duplicate_model_count} byte-identical uploaded model${consensus.duplicate_model_count === 1 ? " was" : "s were"} excluded from the vote.` : ""}`;
    panel.append(title, note);
    for (const item of consensus.features.slice(0, 7)) {
      const row = document.createElement("div");
      row.className = "consensus-feature-row";
      const label = document.createElement("span");
      label.textContent = item.feature;
      const track = document.createElement("i");
      const fill = document.createElement("b");
      fill.style.width = `${100 * item.top_five_votes / consensus.model_count}%`;
      track.append(fill);
      const count = document.createElement("strong");
      count.textContent = `${item.top_five_votes}/${consensus.model_count} models`;
      row.append(label, track, count);
      panel.append(row);
    }
    const models = document.createElement("p");
    models.className = "consensus-model-list";
    models.textContent = consensus.models.map((item) => {
      const name = state.modelOverview.models.find((model) => model.index === item.index)?.filename || `Model ${item.index + 1}`;
      return `${name}: ${item.top_features.slice(0, 3).join(", ")}`;
    }).join("  ·  ");
    panel.append(models);
    elements.multiModelExplanationConsensus.append(panel);
  }
  const requested = report.explanations?.requested_method || "auto";
  const usedMethods = availableGroups.map((group) => group.label);
  const comparisonNote = usedMethods.length > 1
    ? "Both methods used the same models and rows; compare feature rankings rather than raw scales."
    : "The same method was applied to both models for a fair comparison.";
  elements.explanationRouteBanner.className = `explanation-route-banner ${usedMethods.length === 1 && usedMethods[0] === "LIME" ? "lime" : "shap"}`;
  elements.explanationRouteBanner.textContent = `Requested: ${requested.toUpperCase()} · Available: ${usedMethods.join(" + ")} · ${comparisonNote}`;
  elements.resultBriefExplanations.textContent = "Feature rankings are available for both models.";
  renderResultMiniChart(elements.resultChartExplanations, usedMethods.map((method) => ({
    label: method,
    value: 1,
    maximum: 1,
    display: "Ready",
    tone: "available",
  })));
  for (const group of availableGroups) {
    const methodSection = document.createElement("section");
    methodSection.className = `tabular-method-group method-${group.key === "lime" ? "lime" : "shap"}`;
    const methodHeading = document.createElement("div");
    methodHeading.className = "tabular-method-title";
    const heading = document.createElement("h3");
    heading.textContent = group.label;
    const description = document.createElement("p");
    description.textContent = group.key === "lime"
      ? "Local surrogate explanations aggregated across deterministic uploaded rows."
      : "Tree-structure contributions aggregated across all uploaded rows.";
    methodHeading.append(heading, description);
    const pair = document.createElement("div");
    pair.className = "tabular-explanation-pair";
    for (const [key, modelName] of [["v1", v1Name], ["v2", v2Name]]) {
      const explanation = group[key];
      const card = document.createElement("article");
      const cardHeading = document.createElement("div");
      cardHeading.className = "tabular-explanation-heading";
      const title = document.createElement("h4");
      title.textContent = modelName;
      const method = document.createElement("strong");
      method.textContent = group.label;
      cardHeading.append(title, method);
      card.append(cardHeading);
      const features = (explanation.features || []).slice(0, 10);
      const maximum = Math.max(1e-12, ...features.map((item) => Math.abs(item.importance)));
      for (const item of features) {
        const row = document.createElement("div");
        row.className = "tabular-feature-row";
        const label = document.createElement("span");
        label.textContent = item.feature;
        const track = document.createElement("i");
        const fill = document.createElement("b");
        fill.style.width = `${Math.abs(item.importance) / maximum * 100}%`;
        track.append(fill);
        const value = document.createElement("em");
        value.textContent = formatNumber(item.importance);
        row.append(label, track, value);
        card.append(row);
      }
      const note = document.createElement("p");
      note.textContent = explanation.note || "";
      card.append(note);
      pair.append(card);
    }
    methodSection.append(methodHeading, pair);
    elements.tabularExplanationGrid.append(methodSection);
  }
}

function renderUploadComparison(report) {
  if (
    !report || report.task !== "classification" || !report.summary
    || !Array.isArray(report.samples) || !Array.isArray(report.class_diagnostics)
    || !Array.isArray(report.confusion_diagnostics)
    || !Array.isArray(report.confusion_matrices?.labels)
    || !Array.isArray(report.confusion_matrices?.v1)
    || !Array.isArray(report.confusion_matrices?.v2)
  ) {
    throw new Error("The server returned an invalid classification comparison.");
  }
  state.uploadComparison = report;
  const summary = report.summary;
  const v1Name = report.models?.v1?.filename || "Model V1";
  const v2Name = report.models?.v2?.filename || "Model V2";
  elements.transitionHeading.textContent = `What changed from ${v1Name} to ${v2Name}?`;
  elements.transitionV1Heading.textContent = `${v1Name} prediction`;
  elements.transitionV2Heading.textContent = `${v2Name} prediction`;
  const accuracyDelta = summary.v2_accuracy - summary.v1_accuracy;
  const significance = summary.mcnemar_significant
    ? `statistically separated (p=${Number(summary.mcnemar_exact_p).toExponential(2)})`
    : `exploratory (p=${Number(summary.mcnemar_exact_p).toFixed(3)})`;
  elements.resultBriefPerformance.textContent =
    `Accuracy change ${accuracyDelta >= 0 ? "+" : ""}${formatPercent(accuracyDelta)} · ${significance}.`;
  renderResultMiniChart(elements.resultChartPerformance, [
    { label: "Baseline", value: summary.v1_accuracy, maximum: 1, display: formatPercent(summary.v1_accuracy), tone: "neutral" },
    { label: "Candidate", value: summary.v2_accuracy, maximum: 1, display: formatPercent(summary.v2_accuracy), tone: accuracyDelta >= 0 ? "improved" : "regressed" },
  ]);
  elements.resultBriefTransitions.textContent = "Correctness changes on the same labelled samples.";
  const changedMaximum = Math.max(1, summary.v1_wrong_v2_correct, summary.v1_correct_v2_wrong);
  renderResultMiniChart(elements.resultChartTransitions, [
    { label: "Improved", value: summary.v1_wrong_v2_correct, maximum: changedMaximum, display: summary.v1_wrong_v2_correct, tone: "improved" },
    { label: "Regressed", value: summary.v1_correct_v2_wrong, maximum: changedMaximum, display: summary.v1_correct_v2_wrong, tone: "regressed" },
    { label: "Agreement", value: summary.prediction_agreement, maximum: 1, display: formatPercent(summary.prediction_agreement), tone: "neutral" },
  ]);
  const weakestClass = [...report.class_diagnostics]
    .sort((left, right) => left.v2_f1 - right.v2_f1)[0];
  const largestErrorPath = [...report.confusion_diagnostics].sort(
    (left, right) => Math.abs(right.error_change) - Math.abs(left.error_change),
  )[0];
  elements.resultBriefFailures.textContent = weakestClass
    ? `Candidate's weakest class: ${weakestClass.class_label}.`
    : "No class-level failure summary was returned.";
  renderResultMiniChart(elements.resultChartFailures, weakestClass ? [
    { label: `${weakestClass.class_label} F1`, value: weakestClass.v2_f1, maximum: 1, display: formatPercent(weakestClass.v2_f1), tone: "risk" },
    ...(largestErrorPath ? [{
      label: `${largestErrorPath.actual_class} → ${largestErrorPath.predicted_class}`,
      value: Math.abs(largestErrorPath.error_change),
      maximum: Math.max(1, Math.abs(largestErrorPath.error_change)),
      display: `${largestErrorPath.error_change > 0 ? "+" : ""}${largestErrorPath.error_change}`,
      tone: largestErrorPath.error_change > 0 ? "regressed" : "improved",
    }] : []),
  ] : []);
  const briefThreshold = summary.high_confidence_threshold ?? 0.8;
  const briefTriage = report.samples.map((sample) => sampleTriage(sample));
  const highConfidenceWrong = briefTriage.filter((item) => item.v2_high_confidence_wrong).length;
  const correctnessRegressions = report.samples.filter(
    (sample) => sample.transition === "v1_correct_v2_wrong",
  ).length;
  elements.resultBriefSamples.textContent = `Candidate errors use a ${formatPercent(briefThreshold)} confidence cutoff.`;
  renderResultMiniChart(elements.resultChartSamples, [
    { label: "Regressions", value: correctnessRegressions, maximum: summary.total_samples, display: correctnessRegressions, tone: "regressed" },
    { label: "High-conf. errors", value: highConfidenceWrong, maximum: summary.total_samples, display: highConfidenceWrong, tone: "risk" },
    { label: "Reviewed samples", value: summary.total_samples, maximum: summary.total_samples, display: summary.total_samples, tone: "neutral" },
  ]);
  const imageMethods = [...new Set([
    report.explanations?.v1?.label,
    report.explanations?.v2?.label,
  ].filter(Boolean))];
  elements.resultBriefImageExplanations.textContent = imageMethods.length
    ? `${imageMethods.join(" and ")} maps generated for the selected model pair.`
    : "No compatible image explanation method was available.";
  renderResultMiniChart(elements.resultChartImageExplanations, imageMethods.map((method) => ({
    label: method,
    value: 1,
    maximum: 1,
    display: "Ready",
    tone: "available",
  })));
  elements.uploadTotal.textContent = summary.total_samples;
  elements.uploadV1Accuracy.textContent = formatPercent(summary.v1_accuracy);
  elements.uploadV2Accuracy.textContent = formatPercent(summary.v2_accuracy);
  elements.uploadV1F1.textContent = formatPercent(summary.v1_macro_f1);
  elements.uploadV2F1.textContent = formatPercent(summary.v2_macro_f1);
  elements.uploadAgreement.textContent = formatPercent(summary.prediction_agreement);
  elements.pairedAccuracyChange.textContent = `${summary.accuracy_change > 0 ? "+" : ""}${formatPercent(summary.accuracy_change)}`;
  elements.pairedDiscordantCount.textContent = summary.discordant_correctness_count;
  elements.pairedPValue.textContent = summary.mcnemar_exact_p < 0.001
    ? Number(summary.mcnemar_exact_p).toExponential(2)
    : Number(summary.mcnemar_exact_p).toFixed(3);
  const pairedDirection = summary.accuracy_change > 0 ? "improvement" : summary.accuracy_change < 0 ? "regression" : "difference";
  elements.pairedEvidenceStatus.textContent = summary.mcnemar_significant
    ? `Evidence of ${pairedDirection}`
    : "Exploratory";
  elements.pairedEvidenceStatus.className = summary.mcnemar_significant ? "evidence-strong" : "evidence-exploratory";
  elements.pairedEvidenceNote.textContent = summary.mcnemar_significant
    ? `The paired difference is significant at α=${summary.mcnemar_alpha}. This describes the uploaded labelled sample.`
    : `The paired difference did not reach α=${summary.mcnemar_alpha}. Treat the observed change as exploratory.`;
  renderCandidateVerdict("classification", summary, v1Name, v2Name);
  elements.uploadV1Label.textContent = `${v1Name} accuracy`;
  elements.uploadV2Label.textContent = `${v2Name} accuracy`;
  elements.uploadV1F1Label.textContent = `${v1Name} macro F1`;
  elements.uploadV2F1Label.textContent = `${v2Name} macro F1`;
  elements.v1PredictionHeading.textContent = `${v1Name} prediction`;
  elements.v1ConfidenceHeading.textContent = `${v1Name} confidence`;
  elements.v2PredictionHeading.textContent = `${v2Name} prediction`;
  elements.v2ConfidenceHeading.textContent = `${v2Name} confidence`;
  elements.classV1Heading.textContent = `${v1Name} accuracy`;
  elements.classV2Heading.textContent = `${v2Name} accuracy`;
  elements.confusionV1Heading.textContent = `${v1Name} errors`;
  elements.confusionV2Heading.textContent = `${v2Name} errors`;
  elements.confusionMatrixV1Title.textContent = v1Name;
  elements.confusionMatrixV2Title.textContent = v2Name;
  elements.uploadScopeNote.textContent = report.dataset?.note
    || "Accuracy summarizes the supplied samples; the table shows the concrete changes behind it.";
  elements.confidenceThresholdInput.value = String((summary.high_confidence_threshold ?? 0.8) * 100);
  elements.explanationThresholdInput.value = String((summary.explanation_similarity_threshold ?? 0.8) * 100);
  const thresholdKind = summary.explanation_similarity_threshold_calibrated
    ? "Calibrated threshold"
    : "Exploratory threshold";
  const thresholdSource = summary.explanation_similarity_threshold_source
    || "No dataset-specific calibration metadata was supplied";
  elements.explanationThresholdSource.textContent =
    `${thresholdKind}: ${formatPercent(summary.explanation_similarity_threshold ?? 0.8)} · ${thresholdSource}. You can adjust it for sensitivity analysis.`;
  const v1Explanation = report.explanations?.v1 || {};
  const v2Explanation = report.explanations?.v2 || {};
  elements.explanationV1Model.textContent = v1Name;
  elements.explanationV2Model.textContent = v2Name;
  elements.explanationV1Method.textContent = v1Explanation.label || "Explanation unavailable";
  elements.explanationV2Method.textContent = v2Explanation.label || "Explanation unavailable";
  elements.explanationV1Note.textContent = v1Explanation.note || "No explanation metadata was returned.";
  elements.explanationV2Note.textContent = v2Explanation.note || "No explanation metadata was returned.";
  elements.explanationPolicyNote.textContent = summary.explanation_similarity_threshold_calibrated
    ? "Automatic review uses a method-compatible calibrated threshold."
    : "Visual comparison only: this method has no confirmatory calibrated threshold; drift counts are exploratory.";
  elements.explanationPolicyNote.className = summary.explanation_similarity_threshold_calibrated
    ? "explanation-policy-note calibrated"
    : "explanation-policy-note exploratory";
  renderTabularExplanations(report, v1Name, v2Name);
  renderTriageSummary();

  const transitions = [
    ["both_correct", "Both correct"],
    ["v1_wrong_v2_correct", "Wrong → correct"],
    ["v1_correct_v2_wrong", "Correct → wrong"],
    ["both_wrong", "Both wrong"],
  ];
  elements.uploadTransitionGrid.replaceChildren();
  for (const [key, label] of transitions) {
    const card = document.createElement("article");
    card.className = `transition-card ${key}`;
    const name = document.createElement("span");
    const value = document.createElement("strong");
    name.textContent = label;
    value.textContent = summary[key];
    card.append(name, value);
    elements.uploadTransitionGrid.append(card);
  }
  state.selectedPredictionFlow = null;
  state.showAllPredictionFlows = false;
  renderPredictionFlows();

  elements.classDiagnosticsResults.replaceChildren();
  const classDiagnostics = [...(report.class_diagnostics || [])].sort(
    (left, right) => right.f1_change - left.f1_change,
  );
  for (const item of classDiagnostics) {
    const row = document.createElement("tr");
    for (const value of [
      item.class_label,
      item.samples,
      formatPercent(item.v1_accuracy),
      formatPercent(item.v1_precision),
      formatPercent(item.v1_recall),
      formatPercent(item.v1_f1),
      formatPercent(item.v2_accuracy),
      formatPercent(item.v2_precision),
      formatPercent(item.v2_recall),
      formatPercent(item.v2_f1),
    ]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    const changeCell = document.createElement("td");
    const change = document.createElement("span");
    const direction = item.f1_change > 0
      ? "improved"
      : item.f1_change < 0 ? "regressed" : "unchanged";
    change.className = `class-change ${direction}`;
    change.textContent = `${item.f1_change > 0 ? "+" : ""}${formatPercent(item.f1_change)}`;
    changeCell.append(change);
    row.append(changeCell);
    elements.classDiagnosticsResults.append(row);
  }

  const renderConfusionMatrix = (container, values) => {
    const labels = report.confusion_matrices?.labels || [];
    container.replaceChildren();
    const table = document.createElement("table");
    table.className = "confusion-matrix";
    const header = document.createElement("tr");
    const corner = document.createElement("th");
    corner.textContent = "Actual ↓ / Predicted →";
    header.append(corner);
    for (const label of labels) {
      const cell = document.createElement("th");
      cell.textContent = label;
      header.append(cell);
    }
    const head = document.createElement("thead");
    head.append(header);
    table.append(head);
    const body = document.createElement("tbody");
    const maximum = Math.max(1, ...values.flat());
    values.forEach((rowValues, rowIndex) => {
      const row = document.createElement("tr");
      const label = document.createElement("th");
      label.textContent = labels[rowIndex];
      row.append(label);
      rowValues.forEach((value, columnIndex) => {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        cell.style.setProperty("--cell-strength", String(value / maximum));
        cell.className = rowIndex === columnIndex ? "matrix-correct" : "matrix-error";
        row.append(cell);
      });
      body.append(row);
    });
    table.append(body);
    container.append(table);
  };
  renderConfusionMatrix(elements.confusionMatrixV1, report.confusion_matrices?.v1 || []);
  renderConfusionMatrix(elements.confusionMatrixV2, report.confusion_matrices?.v2 || []);

  elements.confusionDiagnosticsResults.replaceChildren();
  elements.confusionEmptyMessage.hidden = report.confusion_diagnostics.length > 0;
  for (const item of report.confusion_diagnostics) {
    const row = document.createElement("tr");
    for (const value of [
      item.actual_class,
      item.predicted_class,
      item.v1_count,
      item.v2_count,
    ]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    const changeCell = document.createElement("td");
    const change = document.createElement("span");
    const direction = item.error_change < 0
      ? "reduced"
      : item.error_change > 0 ? "increased" : "unchanged";
    change.className = `error-change ${direction}`;
    change.textContent = `${item.error_change > 0 ? "+" : ""}${item.error_change}`;
    changeCell.append(change);
    row.append(changeCell);
    elements.confusionDiagnosticsResults.append(row);
  }

  elements.uploadLimitations.replaceChildren();
  for (const limitation of report.limitations || []) {
    const item = document.createElement("li");
    item.textContent = limitation;
    elements.uploadLimitations.append(item);
  }
  elements.uploadTransitionFilter.value = "all";
  state.sampleDisplayLimit = 500;
  elements.sampleTransitionHeaderFilter.value = "all";
  fillSampleClassFilter(elements.sampleActualFilter, report.samples, "actual", "All classes");
  fillSampleClassFilter(elements.sampleV1PredictionFilter, report.samples, "v1_prediction", "All predictions");
  fillSampleClassFilter(elements.sampleV2PredictionFilter, report.samples, "v2_prediction", "All predictions");
  elements.transitionDetailFilter.value = "all";
  renderTransitionDetails();
  renderUploadSamples();
  elements.uploadResults.hidden = false;
  prepareUploadModuleHome();
  elements.uploadResults.querySelector(".module-hub").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderRegressionSamples() {
  if (!state.regressionComparison) return;
  const selected = elements.regressionOutcomeFilter.value;
  const matching = state.regressionComparison.samples.filter(
    (sample) => selected === "all" || sample.outcome === selected,
  );
  elements.regressionSampleResults.replaceChildren();
  for (const sample of matching.slice(0, 500)) {
    const row = document.createElement("tr");
    row.className = `${sample.outcome}-row`;
    const values = [
      sample.sample_id,
      formatNumber(sample.actual),
      formatNumber(sample.v1_prediction),
      formatNumber(sample.v1_absolute_error),
      formatNumber(sample.v2_prediction),
      formatNumber(sample.v2_absolute_error),
      `${sample.absolute_error_change > 0 ? "+" : ""}${formatNumber(sample.absolute_error_change)}`,
      sample.outcome,
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    elements.regressionSampleResults.append(row);
  }
  elements.regressionTableNote.textContent = matching.length > 500
    ? `Showing the first 500 of ${matching.length} matching samples.`
    : `Showing ${matching.length} matching sample${matching.length === 1 ? "" : "s"}.`;
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

function regressionChartSamples(samples, limit = 180) {
  if (samples.length <= limit) return samples;
  const step = (samples.length - 1) / (limit - 1);
  return Array.from({ length: limit }, (_, index) => samples[Math.round(index * step)]);
}

function renderRegressionCharts(samples) {
  const width = 560;
  const height = 300;
  const padding = 38;
  const plotted = regressionChartSamples(samples);
  const values = plotted.flatMap((sample) => [sample.actual, sample.v1_prediction, sample.v2_prediction]);
  let minimum = Math.min(...values);
  let maximum = Math.max(...values);
  if (minimum === maximum) { minimum -= 1; maximum += 1; }
  const scaleX = (value) => padding + ((value - minimum) / (maximum - minimum)) * (width - padding * 2);
  const scaleY = (value) => height - padding - ((value - minimum) / (maximum - minimum)) * (height - padding * 2);

  elements.regressionParityChart.replaceChildren();
  elements.regressionParityChart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  elements.regressionParityChart.append(
    svgElement("line", { x1: padding, y1: height - padding, x2: width - padding, y2: padding, class: "parity-reference" }),
  );
  for (const sample of plotted) {
    elements.regressionParityChart.append(
      svgElement("circle", { cx: scaleX(sample.actual), cy: scaleY(sample.v1_prediction), r: 3.2, class: "parity-v1" }),
      svgElement("circle", { cx: scaleX(sample.actual), cy: scaleY(sample.v2_prediction), r: 3.2, class: "parity-v2" }),
    );
  }
  const parityLabels = [
    [padding, height - 12, `Actual ${formatNumber(minimum)}`],
    [width - padding, height - 12, `Actual ${formatNumber(maximum)}`],
    [8, padding + 4, `Pred. ${formatNumber(maximum)}`],
  ];
  for (const [x, y, label] of parityLabels) {
    const text = svgElement("text", { x, y, class: "chart-axis-label" });
    text.textContent = label;
    elements.regressionParityChart.append(text);
  }

  const ordered = [...samples].sort((a, b) => a.absolute_error_change - b.absolute_error_change);
  const errorSamples = regressionChartSamples(ordered);
  const largestChange = Math.max(1e-12, ...errorSamples.map((sample) => Math.abs(sample.absolute_error_change)));
  const zeroY = height / 2;
  const barWidth = (width - padding * 2) / Math.max(errorSamples.length, 1);
  elements.regressionErrorChart.replaceChildren();
  elements.regressionErrorChart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  elements.regressionErrorChart.append(svgElement("line", { x1: padding, y1: zeroY, x2: width - padding, y2: zeroY, class: "error-zero-line" }));
  errorSamples.forEach((sample, index) => {
    const magnitude = Math.abs(sample.absolute_error_change) / largestChange * (height / 2 - padding);
    const y = sample.absolute_error_change >= 0 ? zeroY - magnitude : zeroY;
    elements.regressionErrorChart.append(svgElement("rect", {
      x: padding + index * barWidth,
      y,
      width: Math.max(1, barWidth - 0.7),
      height: Math.max(1, magnitude),
      class: sample.outcome === "improved" ? "error-improved" : sample.outcome === "worsened" ? "error-worsened" : "error-unchanged",
    }));
  });
  for (const [y, label] of [[padding + 4, `+${formatNumber(largestChange)}`], [zeroY - 6, "0"], [height - padding, `−${formatNumber(largestChange)}`]]) {
    const text = svgElement("text", { x: 5, y, class: "chart-axis-label" });
    text.textContent = label;
    elements.regressionErrorChart.append(text);
  }
}

function renderRegressionImportance(report) {
  const importance = report.feature_importance;
  if (!importance || !Array.isArray(importance.features)) {
    elements.regressionImportanceResults.replaceChildren();
    elements.regressionImportanceNote.textContent = "Permutation importance was not returned for this comparison.";
    return;
  }
  const visible = importance.features.slice(0, 15);
  const maximum = Math.max(1e-12, ...visible.flatMap((item) => [Math.abs(item.v1_importance), Math.abs(item.v2_importance)]));
  elements.regressionImportanceResults.replaceChildren();
  for (const item of visible) {
    const row = document.createElement("article");
    row.className = "regression-importance-row";
    const feature = document.createElement("strong");
    feature.textContent = item.feature;
    const bars = document.createElement("div");
    bars.className = "importance-bars";
    for (const [version, value] of [["V1", item.v1_importance], ["V2", item.v2_importance]]) {
      const line = document.createElement("div");
      const label = document.createElement("span");
      label.textContent = version;
      const track = document.createElement("div");
      track.className = "importance-track";
      const fill = document.createElement("i");
      fill.className = version === "V1" ? "importance-v1" : "importance-v2";
      fill.style.width = `${Math.max(0, Math.abs(value) / maximum * 100)}%`;
      track.append(fill);
      const number = document.createElement("em");
      number.textContent = formatNumber(value);
      line.append(label, track, number);
      bars.append(line);
    }
    row.append(feature, bars);
    elements.regressionImportanceResults.append(row);
  }
  const scope = importance.truncated
    ? `The first ${importance.evaluated_feature_count} features were evaluated; showing the top ${visible.length}.`
    : `${importance.evaluated_feature_count} features were evaluated; showing the top ${visible.length}.`;
  elements.regressionImportanceNote.textContent = `${scope} Importance is the average MAE increase over ${importance.repeats} deterministic shuffles.`;
}

function renderRegressionComparison(report) {
  if (!report || report.task !== "regression" || !report.summary || !Array.isArray(report.samples)) {
    throw new Error("The server returned an invalid regression comparison.");
  }
  state.regressionComparison = report;
  const summary = report.summary;
  const v1Name = report.models?.v1?.filename || "Model V1";
  const v2Name = report.models?.v2?.filename || "Model V2";
  elements.regressionV1Name.textContent = v1Name;
  elements.regressionV2Name.textContent = v2Name;
  elements.regressionLegendV1.textContent = `V1 · ${v1Name}`;
  elements.regressionLegendV2.textContent = `V2 · ${v2Name}`;
  elements.regressionV1PredictionHeading.textContent = `V1 prediction · ${v1Name}`;
  elements.regressionV1ErrorHeading.textContent = "V1 absolute error";
  elements.regressionV2PredictionHeading.textContent = `V2 prediction · ${v2Name}`;
  elements.regressionV2ErrorHeading.textContent = "V2 absolute error";
  elements.regressionV1Mae.textContent = formatNumber(summary.v1.mae);
  elements.regressionV2Mae.textContent = formatNumber(summary.v2.mae);
  elements.regressionV1Rmse.textContent = formatNumber(summary.v1.rmse);
  elements.regressionV2Rmse.textContent = formatNumber(summary.v2.rmse);
  elements.regressionV1R2.textContent = formatNumber(summary.v1.r2);
  elements.regressionV2R2.textContent = formatNumber(summary.v2.r2);
  elements.regressionScopeNote.textContent = report.dataset.note
    || `${summary.total_samples} labelled samples; negative MAE change favors V2.`;
  const outcomes = [
    ["improved", "Improved", summary.improved_count],
    ["worsened", "Worsened", summary.worsened_count],
    ["unchanged", "Unchanged", summary.unchanged_count],
    ["mae", "MAE change", `${summary.mae_change > 0 ? "+" : ""}${formatNumber(summary.mae_change)}`],
    ["mae-ci", "MAE change 95% CI", `${formatNumber(summary.mae_change_ci_95.lower)} to ${formatNumber(summary.mae_change_ci_95.upper)}`],
  ];
  elements.regressionOutcomeGrid.replaceChildren();
  for (const [key, label, value] of outcomes) {
    const card = document.createElement("article");
    card.className = `transition-card ${key}`;
    const name = document.createElement("span");
    name.textContent = label;
    const result = document.createElement("strong");
    result.textContent = value;
    card.append(name, result);
    elements.regressionOutcomeGrid.append(card);
  }
  const intervalConclusion = summary.mae_change_ci_95.upper < 0
    ? "The paired MAE interval favors V2."
    : summary.mae_change_ci_95.lower > 0
      ? "The paired MAE interval favors V1."
      : "The paired MAE interval crosses zero.";
  const signConclusion = summary.paired_significant
    ? `Error directions differ at p=${formatNumber(summary.paired_sign_test_p)}.`
    : `Direction-only sign test p=${formatNumber(summary.paired_sign_test_p)}.`;
  elements.regressionEvidenceNote.textContent = `${intervalConclusion} ${signConclusion}`;
  renderCandidateVerdict("regression", summary, v1Name, v2Name);
  elements.regressionOutcomeFilter.value = "all";
  elements.uploadResults.hidden = true;
  elements.regressionResults.hidden = false;
  renderRegressionCharts(report.samples);
  renderRegressionImportance(report);
  renderRegressionSamples();
  elements.regressionResults.scrollIntoView({ behavior: "smooth", block: "start" });
}

function datasetName(value) {
  return value === "wine_binary" ? "Wine (binary)" : "Breast Cancer Wisconsin";
}

function formatPValue(value) {
  const number = Number(value);
  return number < 0.001 ? number.toExponential(2) : number.toFixed(3);
}

function appendRobustnessSummary(label, value) {
  const item = document.createElement("article");
  const name = document.createElement("span");
  const result = document.createElement("strong");
  name.textContent = label;
  result.textContent = value;
  item.append(name, result);
  elements.robustnessSummary.append(item);
}

function renderRobustness(report, message) {
  state.robustness = validateRobustness(report);
  const separated = report.split_results.filter((row) => row.status === "SEPARATED").length;
  const total = report.split_results.length;
  const statusLabel = report.status === "ROBUST_ACROSS_SPLITS" ? "ROBUST" : "SPLIT SENSITIVE";

  elements.robustnessStatus.textContent = statusLabel;
  elements.robustnessStatus.className = `status-badge ${report.status === "ROBUST_ACROSS_SPLITS" ? "within" : "review"}`;
  elements.robustnessExplanation.textContent =
    report.status === "ROBUST_ACROSS_SPLITS"
      ? "Every tested dataset split separated the candidate from its held-out seed-only control."
      : `${separated} of ${total} dataset-split evaluations separated the candidate from control; at least one conclusion changed with the fitted model and probe population.`;

  elements.robustnessSummary.replaceChildren();
  appendRobustnessSummary("Data splits", report.split_seeds.length);
  appendRobustnessSummary("Separated results", `${separated} / ${total}`);
  appendRobustnessSummary("Family-wise alpha", Number(report.family_alpha).toFixed(2));

  elements.robustnessDatasetGrid.replaceChildren();
  for (const dataset of report.dataset_summaries) {
    const consistent = dataset.all_splits_separated && dataset.candidate_exceeds_control_on_all_splits;
    const card = document.createElement("article");
    card.className = `robustness-dataset-card ${consistent ? "consistent" : "sensitive"}`;
    card.innerHTML = `
      <div class="robustness-card-head">
        <div><p class="portfolio-method">LIME</p><h3></h3></div>
        <span class="portfolio-status"></span>
      </div>
      <p class="robustness-card-copy"></p>
      <div class="robustness-ranges">
        <div><span>Control review range</span><strong class="control-range"></strong></div>
        <div><span>Candidate review range</span><strong class="candidate-range"></strong></div>
      </div>`;
    card.querySelector("h3").textContent = datasetName(dataset.dataset);
    const badge = card.querySelector(".portfolio-status");
    badge.textContent = consistent ? "CONSISTENT" : "SPLIT SENSITIVE";
    badge.classList.add(consistent ? "evidence" : "review");
    card.querySelector(".robustness-card-copy").textContent = consistent
      ? `Candidate separation held on all ${dataset.split_count} tested splits.`
      : `Candidate separation did not hold on every tested split.`;
    card.querySelector(".control-range").textContent =
      `${formatPercent(dataset.control_review_rate_min)}–${formatPercent(dataset.control_review_rate_max)}`;
    card.querySelector(".candidate-range").textContent =
      `${formatPercent(dataset.candidate_review_rate_min)}–${formatPercent(dataset.candidate_review_rate_max)}`;
    elements.robustnessDatasetGrid.append(card);
  }

  elements.robustnessResults.replaceChildren();
  for (const result of report.split_results) {
    const row = document.createElement("tr");
    const difference = Number(result.candidate_review_rate) - Number(result.control_review_rate);
    const values = [
      datasetName(result.dataset),
      result.split_seed,
      `${formatPercent(result.control_review_rate)} (${result.control_review_count}/${result.run_count})`,
      `${formatPercent(result.candidate_review_rate)} (${result.candidate_review_count}/${result.run_count})`,
      `${difference >= 0 ? "+" : ""}${formatPercent(difference)}`,
      formatPValue(result.exact_mcnemar_p),
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    const statusCell = document.createElement("td");
    const status = document.createElement("span");
    status.className = `evidence-pill ${result.status === "SEPARATED" ? "separated" : "exploratory"}`;
    status.textContent = result.status === "SEPARATED" ? "Separated" : "No separation";
    statusCell.append(status);
    row.append(statusCell);
    elements.robustnessResults.append(row);
  }

  elements.robustnessInterpretation.textContent = report.interpretation;
  if (message) elements.message.textContent = message;
}

function headlineLabel(entry) {
  const labels = {
    strongest_candidate_review_rate: "Strongest candidate review rate",
    any_metric_breach_rate: "Any-metric breach rate",
    candidate_review_rate: "Candidate review rate",
  };
  return labels[entry.headline_metric] || String(entry.headline_metric).replaceAll("_", " ");
}

function renderPortfolio(report, message) {
  state.portfolio = validatePortfolio(report);
  elements.portfolioCoverage.textContent =
    `${report.coverage.completed_cells} of ${report.coverage.expected_cells} dataset-method cells completed.`;
  elements.portfolioGrid.replaceChildren();
  elements.portfolioResults.replaceChildren();

  for (const entry of report.entries) {
    const card = document.createElement("article");
    card.className = "portfolio-card";
    card.innerHTML = `
      <div class="portfolio-card-head">
        <div><p class="portfolio-method"></p><h3 class="portfolio-dataset"></h3></div>
        <span class="portfolio-status"></span>
      </div>
      <p class="portfolio-evidence"></p>
      <div class="portfolio-stats">
        <div><span>Prediction agreement</span><strong class="portfolio-agreement"></strong></div>
        <div><span>Cosine similarity</span><strong class="portfolio-cosine"></strong></div>
        <div><span class="portfolio-headline-label"></span><strong class="portfolio-headline"></strong></div>
      </div>`;
    card.querySelector(".portfolio-method").textContent = entry.method;
    card.querySelector(".portfolio-dataset").textContent = entry.dataset;
    const status = card.querySelector(".portfolio-status");
    status.textContent = entry.status;
    const needsAttention = ["REVIEW", "SEPARATED"].includes(entry.status);
    status.className = `portfolio-status ${needsAttention ? "review" : "evidence"}`;
    card.querySelector(".portfolio-evidence").textContent = entry.evidence_type;
    card.querySelector(".portfolio-agreement").textContent = formatPercent(entry.prediction_agreement);
    card.querySelector(".portfolio-cosine").textContent = formatScore(entry.cosine_similarity);
    card.querySelector(".portfolio-headline-label").textContent = headlineLabel(entry);
    card.querySelector(".portfolio-headline").textContent = formatPercent(entry.headline_value);
    elements.portfolioGrid.append(card);

    const row = document.createElement("tr");
    const cells = [
      entry.dataset,
      entry.method,
      entry.evidence_type,
      formatPercent(entry.prediction_agreement),
      formatScore(entry.cosine_similarity),
      `${headlineLabel(entry)}: ${formatPercent(entry.headline_value)}`,
      entry.status,
    ];
    for (const value of cells) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    elements.portfolioResults.append(row);
  }
  elements.portfolioInterpretation.textContent = report.interpretation;
  elements.portfolioComparability.textContent = report.comparability_note;
  if (message) elements.message.textContent = message;
}

function renderSummary() {
  const { report } = state;
  const flagged = report.metrics.filter((metric) => metric.review_flag).length;
  const agreement = report.methods.reduce(
    (total, method) => total + Number(method.prediction_agreement),
    0,
  ) / report.methods.length;
  elements.overallStatus.textContent = report.overall_status;
  elements.overallStatus.className = `status-badge ${statusClass(report.overall_status)}`;
  elements.statusExplanation.textContent =
    flagged > 0
      ? `${flagged} method-level metric signal${flagged === 1 ? "" : "s"} exceeded its calibrated run limit and should be inspected.`
      : "No method-level metric exceeded its calibrated run limit.";
  elements.methodCount.textContent = report.methods.length;
  elements.flagCount.textContent = flagged;
  elements.agreementAverage.textContent = formatPercent(agreement);
  elements.interpretation.textContent = report.interpretation;
}

function renderMethods() {
  elements.methodCards.replaceChildren();
  for (const method of state.report.methods) {
    const card = document.createElement("article");
    card.className = "method-card";
    card.innerHTML = `
      <div class="method-card-header">
        <div>
          <h3 class="method-name"></h3>
          <div class="method-baseline"></div>
        </div>
        <span class="mini-status"></span>
      </div>
      <div class="method-stats">
        <div><span>Probe samples</span><strong class="probe"></strong></div>
        <div><span>Prediction agreement</span><strong class="agreement"></strong></div>
        <div><span>Candidate accuracy</span><strong class="accuracy"></strong></div>
      </div>`;
    card.querySelector(".method-name").textContent = method.method;
    card.querySelector(".method-baseline").textContent = `Baseline: ${method.baseline_type}`;
    const badge = card.querySelector(".mini-status");
    badge.textContent = method.status;
    badge.classList.add(statusClass(method.status));
    card.querySelector(".probe").textContent = method.probe_samples;
    card.querySelector(".agreement").textContent = formatPercent(method.prediction_agreement);
    card.querySelector(".accuracy").textContent = formatPercent(method.candidate_accuracy);
    elements.methodCards.append(card);
  }
}

function renderTabs() {
  elements.methodTabs.replaceChildren();
  for (const method of state.report.methods) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab";
    button.role = "tab";
    button.textContent = method.method;
    button.setAttribute("aria-selected", method.method === state.selectedMethod);
    button.addEventListener("click", () => {
      state.selectedMethod = method.method;
      renderTabs();
      renderMetrics();
    });
    elements.methodTabs.append(button);
  }
}

function renderMetrics() {
  const metrics = state.report.metrics.filter(
    (metric) => metric.method === state.selectedMethod,
  );
  elements.metricGrid.replaceChildren();
  for (const metric of metrics) {
    const maxScale = Math.max(
      Number(metric.candidate_breach_rate),
      Number(metric.run_level_limit),
      0.01,
    ) * 1.2;
    const fillWidth = Math.min(100, Number(metric.candidate_breach_rate) / maxScale * 100);
    const limitPosition = Math.min(100, Number(metric.run_level_limit) / maxScale * 100);
    const card = document.createElement("article");
    card.className = "metric-card";
    card.innerHTML = `
      <div class="metric-title-row">
        <h3 class="metric-title"></h3>
        <span class="flag-pill"></span>
      </div>
      <div class="metric-values">
        <div><span>Baseline mean</span><strong class="baseline"></strong></div>
        <div><span>Candidate mean</span><strong class="candidate"></strong></div>
      </div>
      <div class="meter-label"><span>Candidate breach rate</span><strong class="breach"></strong></div>
      <div class="meter-track" aria-label="Breach rate compared with run-level limit">
        <div class="meter-fill"></div><div class="meter-limit"></div>
      </div>
      <div class="meter-label"><span>0%</span><span class="limit-label"></span></div>`;
    card.querySelector(".metric-title").textContent = metric.metric.replaceAll("_", " ");
    const flag = card.querySelector(".flag-pill");
    flag.textContent = metric.review_flag ? "REVIEW" : "WITHIN LIMIT";
    flag.classList.add(metric.review_flag ? "flagged" : "clear");
    card.querySelector(".baseline").textContent = formatScore(metric.baseline_mean);
    card.querySelector(".candidate").textContent = formatScore(metric.candidate_mean);
    card.querySelector(".breach").textContent = formatPercent(metric.candidate_breach_rate);
    card.querySelector(".meter-fill").style.width = `${fillWidth}%`;
    card.querySelector(".meter-limit").style.left = `${limitPosition}%`;
    card.querySelector(".limit-label").textContent = `Limit ${formatPercent(metric.run_level_limit)}`;
    elements.metricGrid.append(card);
  }
}

function renderReport(report, message) {
  state.report = validateReport(report);
  if (!report.methods.some((method) => method.method === state.selectedMethod)) {
    state.selectedMethod = report.methods[0].method;
  }
  renderSummary();
  renderMethods();
  renderTabs();
  renderMetrics();
  elements.message.textContent = message;
}

function appendSummaryItem(label, value) {
  const item = document.createElement("article");
  const name = document.createElement("span");
  const result = document.createElement("strong");
  name.textContent = label;
  result.textContent = value;
  item.append(name, result);
  elements.benchmarkSummary.append(item);
}

function renderBenchmark() {
  const report = state.benchmarks[state.selectedBenchmark];
  if (!report) return;

  const control = report.scenario_results.find(
    (scenario) => scenario.change_type === "control",
  );
  const strongest = report.scenario_results
    .filter((scenario) => scenario.change_type !== "control")
    .reduce((best, scenario) => (
      !best || Number(scenario.review_rate) > Number(best.review_rate)
        ? scenario
        : best
    ), null);
  const separated = report.paired_control_comparisons.filter(
    (comparison) => Number(comparison.bonferroni_adjusted_p) < 0.05,
  ).length;

  const datasetBits = [datasetLabel(report)];
  if (report.samples) datasetBits.push(`${report.samples} samples`);
  if (report.features) datasetBits.push(`${report.features} features`);
  if (report.probe_samples) datasetBits.push(`${report.probe_samples} fixed probes`);
  elements.benchmarkContext.textContent =
    `${datasetBits.join(" · ")}. Calibration and evaluation use separate random seeds.`;

  elements.benchmarkSummary.replaceChildren();
  appendSummaryItem("Candidate runs", report.candidate_run_count);
  appendSummaryItem("Control review rate", formatPercent(control.review_rate));
  appendSummaryItem("Strongest signal", formatPercent(strongest.review_rate));
  appendSummaryItem("Separated scenarios", `${separated} / ${report.paired_control_comparisons.length}`);

  elements.scenarioGrid.replaceChildren();
  for (const scenario of report.scenario_results) {
    const card = document.createElement("article");
    card.className = `scenario-card ${scenario.change_type === "control" ? "control" : ""}`;
    card.innerHTML = `
      <div class="scenario-title-row">
        <div><h3></h3><p class="scenario-description"></p></div>
        <strong class="scenario-rate"></strong>
      </div>
      <div class="ci-track" aria-label="Review rate with Wilson 95% confidence interval">
        <div class="ci-range"></div><div class="ci-point"></div>
      </div>
      <div class="ci-labels"><span class="ci-low"></span><span class="ci-high"></span></div>
      <div class="scenario-foot"><span class="agreement"></span><span class="cosine"></span></div>`;
    card.querySelector("h3").textContent = scenarioLabel(scenario.scenario_id);
    card.querySelector(".scenario-description").textContent = scenario.description;
    card.querySelector(".scenario-rate").textContent = formatPercent(scenario.review_rate);
    card.querySelector(".ci-range").style.left = `${Number(scenario.review_rate_ci_lower) * 100}%`;
    card.querySelector(".ci-range").style.width = `${(Number(scenario.review_rate_ci_upper) - Number(scenario.review_rate_ci_lower)) * 100}%`;
    card.querySelector(".ci-point").style.left = `${Number(scenario.review_rate) * 100}%`;
    card.querySelector(".ci-low").textContent = `CI ${formatPercent(scenario.review_rate_ci_lower)}`;
    card.querySelector(".ci-high").textContent = formatPercent(scenario.review_rate_ci_upper);
    card.querySelector(".agreement").textContent = `Agreement ${formatPercent(scenario.mean_prediction_agreement)}`;
    card.querySelector(".cosine").textContent = `Cosine ${formatScore(scenario.mean_cosine_similarity)}`;
    elements.scenarioGrid.append(card);
  }

  elements.pairedResults.replaceChildren();
  for (const comparison of report.paired_control_comparisons) {
    const row = document.createElement("tr");
    const adjusted = Number(comparison.bonferroni_adjusted_p);
    const cells = [
      scenarioLabel(comparison.candidate_scenario_id),
      `${comparison.review_rate_difference >= 0 ? "+" : ""}${formatPercent(comparison.review_rate_difference)}`,
      adjusted < 0.001 ? adjusted.toExponential(2) : adjusted.toFixed(3),
    ];
    for (const value of cells) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    const evidenceCell = document.createElement("td");
    const evidence = document.createElement("span");
    const isSeparated = adjusted < 0.05;
    evidence.className = `evidence-pill ${isSeparated ? "separated" : "exploratory"}`;
    evidence.textContent = isSeparated ? "Separated from control" : "Exploratory";
    evidenceCell.append(evidence);
    row.append(evidenceCell);
    elements.pairedResults.append(row);
  }
  elements.benchmarkInterpretation.textContent = report.interpretation;
}

function setBenchmarks(reports, message) {
  state.benchmarks = reports.map(validateBenchmark);
  state.selectedBenchmark = 0;
  elements.benchmarkSelector.replaceChildren();
  state.benchmarks.forEach((report, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = datasetLabel(report);
    elements.benchmarkSelector.append(option);
  });
  renderBenchmark();
  switchView("benchmark");
  elements.message.textContent = message;
}

for (const tab of elements.viewTabs) {
  tab.addEventListener("click", () => switchView(tab.dataset.view));
}

elements.benchmarkSelector.addEventListener("change", (event) => {
  state.selectedBenchmark = Number(event.target.value);
  renderBenchmark();
});

elements.uploadTransitionFilter.addEventListener("change", () => {
  state.sampleDisplayLimit = 500;
  elements.sampleTransitionHeaderFilter.value = [...elements.sampleTransitionHeaderFilter.options].some(
    (option) => option.value === elements.uploadTransitionFilter.value,
  ) ? elements.uploadTransitionFilter.value : "all";
  state.selectedPredictionFlow = null;
  renderPredictionFlows();
  renderUploadSamples();
});
elements.sampleTransitionHeaderFilter.addEventListener("change", () => {
  state.sampleDisplayLimit = 500;
  elements.uploadTransitionFilter.value = elements.sampleTransitionHeaderFilter.value;
  state.selectedPredictionFlow = null;
  renderPredictionFlows();
  renderUploadSamples();
});
for (const selector of [
  elements.sampleActualFilter,
  elements.sampleV1PredictionFilter,
  elements.sampleV2PredictionFilter,
]) selector.addEventListener("change", () => {
  state.sampleDisplayLimit = 500;
  renderUploadSamples();
});
elements.uploadShowMoreSamples.addEventListener("click", () => {
  state.sampleDisplayLimit += 500;
  renderUploadSamples();
});
elements.transitionDetailFilter.addEventListener("change", renderTransitionDetails);
elements.predictionFlowShowAll.addEventListener("click", () => {
  state.showAllPredictionFlows = !state.showAllPredictionFlows;
  renderPredictionFlows();
});
elements.predictionFlowClear.addEventListener("click", () => {
  state.selectedPredictionFlow = null;
  renderPredictionFlows();
  renderUploadSamples();
});
for (const input of [elements.confidenceThresholdInput, elements.explanationThresholdInput]) {
  input.addEventListener("change", () => {
    renderTriageSummary();
    renderUploadSamples();
  });
}
elements.downloadComparisonJson.addEventListener("click", downloadComparisonJson);
elements.downloadComparisonSummary.addEventListener("click", downloadComparisonSummary);
elements.downloadSamplesCsv.addEventListener("click", downloadSamplesCsv);
elements.downloadRegressionJson.addEventListener("click", downloadRegressionJson);
elements.downloadRegressionSummary.addEventListener("click", downloadRegressionSummary);
elements.downloadRegressionSamplesCsv.addEventListener("click", downloadRegressionSamplesCsv);
elements.downloadRegressionRankingCsv.addEventListener("click", downloadRegressionRankingCsv);
for (const input of [
  elements.modelV1Upload,
  elements.modelV2Upload,
  elements.additionalModelsUpload,
]) {
  input.addEventListener("change", () => {
    invalidateUploadComparison();
    updateModelSelectors();
  });
}
for (const button of document.querySelectorAll("[data-clear-upload]")) {
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const input = document.getElementById(button.dataset.clearUpload);
    if (!input) return;
    invalidateUploadComparison();
    input.value = "";
    if (input === elements.datasetUpload) resetManifestBuilder();
    if (input === elements.manifestUpload) state.uploadedManifestCheck = null;
    if ([elements.modelV1Upload, elements.modelV2Upload, elements.additionalModelsUpload].includes(input)) {
      updateModelSelectors();
    } else {
      updateUploadReadiness();
    }
  });
}
elements.datasetUpload.addEventListener("change", async () => {
  invalidateUploadComparison();
  resetManifestBuilder();
  updateUploadReadiness();
  await updateManifestBuilder();
  updateUploadReadiness();
});
elements.manifestUpload.addEventListener("change", async () => {
  invalidateUploadComparison();
  const file = elements.manifestUpload.files[0];
  state.uploadedManifestCheck = file ? { file, status: "reading" } : null;
  updateUploadReadiness();
  if (!file) return;
  let manifest = null;
  let error = null;
  try {
    manifest = JSON.parse(await file.text());
  } catch (readError) {
    error = "Manifest must be valid JSON.";
  }
  if (elements.manifestUpload.files[0] !== file) return;
  state.uploadedManifestCheck = { file, status: "checked", value: manifest, error };
  if (!error && manifest && typeof manifest === "object" && !Array.isArray(manifest)) {
    const method = String(manifest.explanation_method || "auto").toLowerCase();
    if ([...elements.manifestExplanationMethod.options].some((option) => option.value === method)) {
      elements.manifestExplanationMethod.value = method;
    }
  }
  updateUploadReadiness();
});
for (const input of [
  elements.manifestLabelColumn,
  elements.manifestIdColumn,
  elements.manifestExplanationMethod,
  elements.manifestImageColumn,
  elements.manifestImageHeight,
  elements.manifestImageWidth,
  elements.manifestImageChannels,
  elements.manifestTrustModels,
  elements.baselineModelSelector,
  elements.candidateModelSelector,
  elements.imagesUpload,
]) {
  input.addEventListener("change", () => {
    invalidateUploadComparison();
    updateUploadReadiness();
  });
}
elements.agreementFirstModel.addEventListener("change", renderAgreementSelection);
elements.agreementSecondModel.addEventListener("change", renderAgreementSelection);
elements.uploadTaskSelector.addEventListener("change", () => {
  invalidateUploadComparison();
  updateUploadTask();
});
elements.regressionOutcomeFilter.addEventListener("change", renderRegressionSamples);
elements.closeExplanationDialog.addEventListener("click", () => {
  elements.explanationDialog.close();
});
elements.explanationDialog.addEventListener("click", (event) => {
  if (event.target === elements.explanationDialog) elements.explanationDialog.close();
});

async function fetchUploadReport(route, form, stage) {
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const response = await fetch(route, { method: "POST", body: form() });
    const body = await response.text();
    if (!body.trim()) {
      if (response.ok && attempt === 0) continue;
      throw new Error(`${stage} returned an empty response (HTTP ${response.status}). Restart the local dashboard and try again.`);
    }
    let payload;
    try {
      payload = JSON.parse(body);
    } catch (error) {
      if (response.ok && attempt === 0) continue;
      throw new Error(`${stage} returned incomplete JSON (HTTP ${response.status}). Restart the local dashboard and try again.`);
    }
    if (!response.ok) throw new Error(payload.error || `${stage} failed (HTTP ${response.status}).`);
    return payload;
  }
}

elements.uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const isRegression = elements.uploadTaskSelector.value === "regression";
  const models = uploadedModels();
  const baselineIndex = Number(elements.baselineModelSelector.value);
  const candidateIndex = Number(elements.candidateModelSelector.value);
  if (models.length < 2 || baselineIndex === candidateIndex) {
    elements.uploadMessage.className = "upload-comparison-message error";
    elements.uploadMessage.textContent = "Select two different uploaded models.";
    return;
  }
  let manifestFile;
  try {
    const manifestError = currentUploadedManifestError();
    if (manifestError) throw new Error(manifestError);
    manifestFile = selectedManifestFile();
    const selectionError = uploadSelectionError(models, manifestFile);
    if (selectionError) throw new Error(selectionError);
  } catch (error) {
    elements.uploadMessage.className = "upload-comparison-message error";
    elements.uploadMessage.textContent = error.message;
    return;
  }
  const collectionForm = () => {
    const form = new FormData();
    models.forEach((model, index) => form.append(`model_${index}`, model));
    form.append("dataset", elements.datasetUpload.files[0]);
    form.append("manifest", manifestFile);
    return form;
  };
  const comparisonForm = new FormData();
  comparisonForm.append("model_v1", models[baselineIndex]);
  comparisonForm.append("model_v2", models[candidateIndex]);
  comparisonForm.append("dataset", elements.datasetUpload.files[0]);
  comparisonForm.append("manifest", manifestFile);
  if (elements.imagesUpload.files[0]) {
    comparisonForm.append("images", elements.imagesUpload.files[0]);
  }
  const revision = state.uploadSelectionRevision;
  elements.uploadSubmit.disabled = true;
  elements.uploadSubmit.textContent = "Comparing…";
  elements.candidateVerdict.hidden = true;
  elements.uploadMessage.className = "upload-comparison-message working";
  elements.uploadMessage.textContent = isRegression
    ? "Checking regression model compatibility before running the comparison."
    : "Checking model compatibility before running the comparison.";
  try {
    if (isRegression) {
      const validation = await fetchUploadReport("/api/regression/validate", collectionForm, "Regression model validation");
      if (revision !== state.uploadSelectionRevision) return;
      renderUploadValidation(validation);
      if (!validation.ready) throw new Error("One or more uploaded regression models are incompatible.");
      const overview = await fetchUploadReport("/api/regression/overview", collectionForm, "Regression model overview");
      if (revision !== state.uploadSelectionRevision) return;
      renderRegressionModelOverview(overview);
      const payload = await fetchUploadReport("/api/regression/compare", () => comparisonForm, "Regression model comparison");
      if (revision !== state.uploadSelectionRevision) return;
      renderRegressionComparison(payload);
      elements.uploadMessage.className = "upload-comparison-message success";
      elements.uploadMessage.textContent = "Regression comparison complete. No uploaded file was saved.";
      return;
    }
    const validation = await fetchUploadReport("/api/classification/validate", collectionForm, "Model validation");
    if (revision !== state.uploadSelectionRevision) return;
    renderUploadValidation(validation);
    if (!validation.ready) throw new Error("One or more uploaded models are incompatible.");
    const overview = await fetchUploadReport("/api/classification/overview", collectionForm, "Model overview");
    if (revision !== state.uploadSelectionRevision) return;
    renderModelOverview(overview);
    const payload = await fetchUploadReport("/api/classification/compare", () => comparisonForm, "Model comparison");
    if (revision !== state.uploadSelectionRevision) return;
    state.uploadComparisonFiles = {
      modelV1: models[baselineIndex],
      modelV2: models[candidateIndex],
      dataset: elements.datasetUpload.files[0],
      manifest: manifestFile,
    };
    renderUploadComparison(payload);
    elements.uploadMessage.className = "upload-comparison-message success";
    elements.uploadMessage.textContent = "Comparison complete. No uploaded file was saved.";
  } catch (error) {
    if (revision !== state.uploadSelectionRevision) return;
    elements.uploadMessage.className = "upload-comparison-message error";
    elements.uploadMessage.textContent = `Could not run comparison: ${error.message}`;
  } finally {
    if (revision === state.uploadSelectionRevision) {
      elements.uploadSubmit.disabled = false;
      elements.uploadSubmit.textContent = "Run local comparison";
    }
  }
});

updateUploadTask();

elements.upload.addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    const payload = JSON.parse(await file.text());
    if (Array.isArray(payload.split_results) && Array.isArray(payload.dataset_summaries)) {
      renderRobustness(payload, `Loaded split-robustness summary locally from ${file.name}.`);
      switchView("robustness");
    } else if (Array.isArray(payload.entries) && payload.coverage) {
      renderPortfolio(payload, `Loaded cross-dataset summary locally from ${file.name}.`);
      switchView("portfolio");
    } else if (Array.isArray(payload.benchmarks)) {
      setBenchmarks(payload.benchmarks, `Loaded benchmarks locally from ${file.name}.`);
    } else if (Array.isArray(payload.scenario_results)) {
      setBenchmarks([payload], `Loaded benchmark locally from ${file.name}.`);
    } else {
      renderReport(payload, `Loaded locally from ${file.name}.`);
      switchView("comparison");
    }
  } catch (error) {
    elements.message.textContent = `Could not load report: ${error.message}`;
  }
});

async function loadInitialReport() {
  let loadedComparison = false;
  try {
    const generated = await fetch("data/report.json", { cache: "no-store" });
    if (generated.ok) {
      renderReport(
        await generated.json(),
        "Loaded the latest generated workflow report.",
      );
      loadedComparison = true;
    } else {
      throw new Error(`HTTP ${generated.status}`);
    }
  } catch (_error) {
    // A normal static server does not provide the runtime report route.
  }

  if (!loadedComparison) {
    try {
      const example = await fetch("data/example-report.json");
      if (!example.ok) throw new Error(`HTTP ${example.status}`);
      renderReport(await example.json(), "Showing the bundled example report.");
    } catch (error) {
      elements.message.textContent = `Example report could not be loaded: ${error.message}`;
    }
  }

  try {
    const response = await fetch("data/benchmarks.json", { cache: "no-store" });
    if (!response.ok) return;
    const payload = await response.json();
    if (Array.isArray(payload.benchmarks) && payload.benchmarks.length) {
      state.benchmarks = payload.benchmarks.map(validateBenchmark);
      elements.benchmarkSelector.replaceChildren();
      state.benchmarks.forEach((report, index) => {
        const option = document.createElement("option");
        option.value = String(index);
        option.textContent = datasetLabel(report);
        elements.benchmarkSelector.append(option);
      });
      renderBenchmark();
    }
  } catch (_error) {
    // Benchmark data is optional when the dashboard is served statically.
  }

  try {
    const response = await fetch("data/portfolio.json", { cache: "no-store" });
    if (!response.ok) return;
    renderPortfolio(await response.json());
  } catch (_error) {
    // Cross-dataset evidence is optional when the dashboard is served statically.
  }

  try {
    const response = await fetch("data/robustness.json", { cache: "no-store" });
    if (!response.ok) return;
    renderRobustness(await response.json());
  } catch (_error) {
    // Split-robustness evidence is optional when served statically.
  }

  try {
    const response = await fetch("data/cifar10-full-test-summary.json", { cache: "no-store" });
    if (!response.ok) return;
    renderFullTestStudy(await response.json());
  } catch (_error) {
    // The completed full-test study is optional for other dashboard deployments.
  }
}

switchView("upload");

// A reproducible presentation view of the same upload result renderer.
if (new URLSearchParams(window.location.search).get("demo") === "cifar10-10000") {
  fetch("data/cifar10-10000-demo.json")
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then(({ overview, comparison }) => {
      renderModelOverview(overview);
      renderUploadComparison(comparison);
      document.body.classList.add("preloaded-demo");
      const banner = document.createElement("div");
      banner.className = "demo-banner";
      banner.textContent = "CIFAR-10 demonstration · 10,000 labelled test images · Precomputed from two uploaded CNN models";
      elements.uploadResults.prepend(banner);
      elements.uploadMessage.textContent = "Precomputed comparison loaded. All 10,000 test images are included in the metrics; image previews are available for the first 1,000.";
      elements.uploadMessage.className = "upload-comparison-message success";
    })
    .catch((error) => {
      elements.uploadMessage.textContent = `Could not load demonstration: ${error.message}`;
      elements.uploadMessage.className = "upload-comparison-message error";
    });
}
