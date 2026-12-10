// Project history is served by the local Python process, never by browser storage.
(() => {
  const picker = document.querySelector("#project-selector");
  const detail = document.querySelector("#project-detail");
  const timeline = document.querySelector("#project-timeline");
  const context = document.querySelector("#project-context");
  const message = document.querySelector("#project-message");
  const comparison = document.querySelector("#project-comparison");
  const compareButton = document.querySelector("#compare-project-versions");
  const createForm = document.querySelector("#create-project-form");
  const importForm = document.querySelector("#import-project-form");
  const exportButton = document.querySelector("#export-project-backup");
  const historyInput = document.querySelector("#project-history-files");
  const historyOrder = document.querySelector("#project-history-order");
  const versionForm = document.querySelector("#add-version-form");
  const newModelInput = document.querySelector("#project-new-models");
  const newModelOrder = document.querySelector("#project-new-model-order");
  const portfolioList = document.querySelector("#project-portfolio-list");
  const portfolioStats = document.querySelector("#project-portfolio-stats");
  const portfolioSearch = document.querySelector("#project-portfolio-search");
  const portfolioTask = document.querySelector("#project-portfolio-task");
  const portfolioStatus = document.querySelector("#project-portfolio-status");
  const portfolioDecision = document.querySelector("#project-portfolio-decision");
  const portfolioSort = document.querySelector("#project-portfolio-sort");
  const portfolioExport = document.querySelector("#project-portfolio-export");
  const portfolioRefresh = document.querySelector("#project-portfolio-refresh");
  const boardDetails = document.querySelector("#project-review-board");
  const boardList = document.querySelector("#project-board-list");
  const boardMessage = document.querySelector("#project-board-status-message");
  const boardSearch = document.querySelector("#project-board-search");
  const boardStatus = document.querySelector("#project-board-status");
  const boardTask = document.querySelector("#project-board-task");
  const boardRefresh = document.querySelector("#project-board-refresh");
  const boardExport = document.querySelector("#project-board-export");
  const auditBoardDetails = document.querySelector("#project-audit-board");
  const auditBoardList = document.querySelector("#project-audit-board-list");
  const auditBoardMessage = document.querySelector("#project-audit-board-message");
  const auditBoardSearch = document.querySelector("#project-audit-board-search");
  const auditBoardStatus = document.querySelector("#project-audit-board-status");
  const auditBoardTask = document.querySelector("#project-audit-board-task");
  const auditBoardRefresh = document.querySelector("#project-audit-board-refresh");
  const auditBoardJson = document.querySelector("#project-audit-board-json");
  const auditBoardCsv = document.querySelector("#project-audit-board-csv");
  const archivedNote = document.querySelector("#project-archived-note");
  const auditPanel = document.querySelector("#project-audit-panel");
  const auditContent = document.querySelector("#project-audit-content");
  let selected = null;
  let portfolioProjects = [];
  let portfolioRequest = 0;
  let boardProjects = null;
  let boardRequest = 0;
  let auditBoardReport = null;
  let auditBoardRequest = 0;
  let historicalFiles = [];
  let newModelFiles = [];
  let decisionEvents = new AbortController();

  const workspace = document.querySelector("#project-workspace");
  const uploadView = document.querySelector("#upload-view");
  const oneOffSections = [...uploadView.children].filter((item) => item !== workspace);
  const oneOffVisibility = new Map(oneOffSections.map((item) => [item, item.hidden]));
  const pages = {};
  let activePage = "";
  const pageHost = node("div", "project-page-host");
  workspace.querySelector(":scope > .section-heading").remove();
  workspace.prepend(pageHost);
  workspace.insertBefore(message, pageHost);

  function page(name, eyebrow, heading, description, backTo) {
    const section = node("section", `project-page project-page-${name}`);
    section.id = `projects-${name}`;
    section.hidden = true;
    if (backTo) {
      const backLabels = { home: "Home", search: "All projects", open: "Project overview", results: "Results", categories: "Result categories" };
      const back = node("button", "project-page-back", `← ${backLabels[backTo] || "Back"}`);
      back.type = "button";
      back.addEventListener("click", () => showPage(section.dataset.backTo || backTo));
      section.append(back);
    }
    const header = node("div", "project-page-heading");
    header.append(node("p", "eyebrow", eyebrow), node("h2", "", heading), node("p", "project-page-lead", description));
    section.append(header);
    pageHost.append(section);
    pages[name] = section;
    return section;
  }

  function showPage(name) {
    if (activePage === "oneoff") oneOffSections.forEach((item) => oneOffVisibility.set(item, item.hidden));
    activePage = name;
    workspace.hidden = name === "oneoff";
    oneOffBack.hidden = name !== "oneoff";
    oneOffSections.forEach((item) => { item.hidden = name === "oneoff" ? oneOffVisibility.get(item) : true; });
    Object.entries(pages).forEach(([key, section]) => { section.hidden = key !== name; });
    if (name === "create") document.querySelector("#create-project-panel").open = true;
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  const oneOffBack = node("button", "project-page-back project-oneoff-back", "← Projects home");
  oneOffBack.type = "button";
  oneOffBack.hidden = true;
  oneOffBack.addEventListener("click", () => showPage("home"));
  uploadView.insertBefore(oneOffBack, workspace);
  const homePage = page("home", "Projects", "Choose how to begin",
    "Create a new model timeline, or return to a project you already saved.");
  const choices = node("div", "project-entry-choices");
  for (const [name, title, description, action] of [
    ["create", "Create a project", "Save your dataset and first model versions together. Future versions join this timeline.", "Create project →"],
    ["search", "Open an existing project", "Search saved projects, inspect their history, and upload the next model version.", "Find project →"],
  ]) {
    const choice = node("button", `project-entry-choice project-entry-${name}`);
    choice.type = "button";
    choice.append(node("span", "project-entry-icon", name === "create" ? "+" : "⌕"),
      node("strong", "", title), node("span", "project-entry-description", description),
      node("span", "project-entry-action", action));
    choice.addEventListener("click", () => showPage(name));
    choices.append(choice);
  }
  homePage.append(choices);
  const homeUtilities = node("div", "project-home-utilities");
  homeUtilities.append(node("span", "", "Projects and model results are saved on this computer."));
  const oneOffLink = node("button", "project-text-action", "One-off comparison without saving");
  oneOffLink.type = "button";
  oneOffLink.addEventListener("click", () => showPage("oneoff"));
  homeUtilities.append(oneOffLink);
  homePage.append(homeUtilities);
  const importPanel = importForm.closest("details");
  importPanel.classList.add("project-import-panel");
  homePage.append(importPanel);

  const searchPage = page("search", "Project library", "Open an existing project",
    "Find a timeline, then inspect its versions or add the next model.", "home");
  searchPage.append(picker.closest(".project-picker"));
  const portfolio = portfolioList.closest(".project-portfolio");
  searchPage.append(portfolio);
  const advanced = node("details", "project-search-advanced");
  advanced.append(node("summary", "", "More filters and project tools"));
  advanced.append(portfolioDecision.closest("label"), portfolioSort.closest("label"),
    portfolio.querySelector(".project-portfolio-actions"), boardDetails);
  const deletedPanel = node("details", "project-deleted-panel");
  deletedPanel.append(node("summary", "", "Recently deleted projects"));
  const deletedList = node("div", "project-deleted-list");
  deletedPanel.append(deletedList);
  advanced.append(deletedPanel);
  searchPage.append(advanced);

  async function refreshDeletedProjects() {
    if (!deletedPanel.open) return;
    const { projects } = await request("/api/projects/deleted");
    deletedList.replaceChildren();
    if (!projects.length) { deletedList.append(node("p", "table-note", "No deleted projects.")); return; }
    for (const project of projects) {
      const row = node("div", "project-deleted-row");
      row.append(node("span", "", `${project.name} · ${project.versions.length} saved versions`));
      const restore = node("button", "secondary-action", "Restore project");
      restore.type = "button";
      restore.addEventListener("click", async () => {
        restore.disabled = true;
        try {
          const form = new FormData(); form.append("restore", "true");
          await request(`/api/projects/${encodeURIComponent(project.id)}/restore`, { method: "POST", body: form });
          await refresh(project.id);
          await refreshDeletedProjects();
          message.textContent = `Restored ${project.name} with all saved versions.`;
        } catch (error) { message.textContent = error.message; restore.disabled = false; }
      });
      row.append(restore);
      deletedList.append(row);
    }
  }
  deletedPanel.addEventListener("toggle", () => { refreshDeletedProjects().catch((error) => { message.textContent = error.message; }); });

  const createPage = page("create", "New project", "Create a project",
    "Set up the shared evaluation data once. Later, add new versions inside this project.", "home");
  const createPanel = document.querySelector("#create-project-panel");
  createPage.append(createPanel);
  const group = (title, ...items) => {
    const section = node("div", "project-create-group");
    section.append(node("h3", "", title));
    const fields = node("div", "project-create-fields");
    fields.append(...items);
    section.append(fields);
    createForm.append(section);
  };
  group("Project details", createForm.querySelector('[name="name"]').closest("label"),
    createForm.querySelector('[name="task"]').closest("label"));
  group("Fixed evaluation data", createForm.querySelector('[name="dataset"]').closest("label"),
    createForm.querySelector('[name="manifest"]').closest("label"),
    createForm.querySelector('[name="images"]').closest("label"));
  group("Model timeline", createForm.querySelector('[name="model"]').closest("label"),
    historyInput.closest("label"), historyOrder,
    createForm.querySelector('[name="explanation_method"]').closest("label"));
  const createMethod = createForm.querySelector('[name="explanation_method"]').closest("label");
  const versionMethod = versionForm.querySelector('[name="explanation_method"]').closest("label");
  let createManifestIsImage = false;
  const syncMethodChoice = () => {
    createMethod.hidden = createForm.elements.task.value !== "classification" || createManifestIsImage;
    versionMethod.hidden = selected?.task !== "classification" || selected?.data_kind === "image";
  };
  createForm.elements.task.addEventListener("change", syncMethodChoice);
  createForm.elements.manifest.addEventListener("change", async () => {
    const file = createForm.elements.manifest.files?.[0];
    try {
      const manifest = file ? JSON.parse(await file.text()) : {};
      createManifestIsImage = !!(manifest.image_shape || manifest.image_column);
    } catch { createManifestIsImage = false; }
    syncMethodChoice();
  });
  syncMethodChoice();
  createForm.append(createForm.querySelector(".project-trust"), createForm.querySelector('button[type="submit"]'));

  const openPage = page("open", "Saved project", "Model timeline",
    "Follow model performance across saved versions on the same labelled samples.", "search");
  openPage.append(detail);
  const title = node("h3", "project-open-title");
  detail.prepend(title);
  const actions = node("div", "project-open-actions");
  const uploadTrigger = node("button", "primary-action", "+ Upload version");
  uploadTrigger.type = "button";
  compareButton.textContent = "View results →";
  compareButton.classList.add("primary-action");
  actions.append(uploadTrigger, compareButton);
  detail.insertBefore(actions, archivedNote);
  const timelinePanel = node("section", "project-open-panel project-timeline-panel");
  timelinePanel.append(node("h3", "", "Saved versions"),
    node("p", "table-note", "Select Details on a version to see its exact filename, upload time and notes."), timeline);
  detail.insertBefore(timelinePanel, auditPanel);
  const overviewChart = node("section", "project-open-panel project-overview-chart");
  detail.insertBefore(overviewChart, timelinePanel);
  const previousSummary = node("section", "project-open-panel project-previous-summary");
  detail.insertBefore(previousSummary, timelinePanel);
  const uploadPanel = node("details", "project-upload-panel");
  uploadPanel.append(node("summary", "", "Upload new model versions"), versionForm);
  uploadTrigger.addEventListener("click", () => {
    showPage("upload");
    uploadPanel.open = true;
    newModelInput.focus();
  });
  detail.insertBefore(uploadPanel, auditPanel);
  detail.insertBefore(auditPanel, comparison);

  const versionsPage = page("versions", "Saved history", "Version details",
    "Each card shows one uploaded model. The upload time is when it was saved in this project.", "open");
  versionsPage.append(timelinePanel, exportButton, auditPanel);
  const uploadPage = page("upload", "New version", "Upload model versions",
    "The project's saved dataset and manifest are reused automatically.", "open");
  uploadPage.append(uploadPanel);
  const resultsPage = page("results", "Project results", "Explore the results",
    "Choose a result category, then open the analysis you need.", "open");
  const categoryPage = page("categories", "Result category", "",
    "Choose the analysis you want to inspect.", "results");
  const categoryChoices = node("div", "project-result-options");
  categoryPage.append(categoryChoices);
  const modulePage = page("module", "Result detail", "",
    "Results are calculated from the saved versions and fixed test set.", "results");
  modulePage.append(comparison);
  const categories = [
    { name: "Model comparisons", brief: "Pairwise changes, adjacent versions and all-model patterns.", items: [
      ["comparisons", "Compare models", ".project-comparison-workspace"],
      ["baseline", "Compare with baseline", ".project-baseline-versions-panel"],
    ] },
    { name: "Samples and errors", brief: "Trace a sample or review outcomes across the saved timeline.", items: [
      ["sample", "One sample's history", ".project-sample-history"],
      ["sample_overview", "Explore sample outcomes", ".project-sample-overview"],
    ] },
    { name: "Explanations and classes", brief: "Inspect feature explanations and class-level trends.", items: [
      ["explanations", "Explanation history", ".project-explanations-panel"],
      ["class", "Class or target trends", ".project-class-results"],
    ] },
    { name: "Human review (optional)", brief: "Add review notes and record a release decision. These notes do not change model metrics.", items: [
      ["release", "Check latest model", ".project-candidate-check"],
      ["reviews", "Add sample notes", ".project-sample-reviews-panel"],
      ["decision", "Record a decision", ".project-decision-timeline-panel"],
      ["cases", "Cases to review", ".project-review-panel"],
    ] },
  ];
  const categoryGrid = node("div", "project-result-categories");
  categories.forEach((category) => {
    const button = node("button", "project-result-category"); button.type = "button";
    button.append(node("strong", "", category.name), node("span", "", category.brief), node("b", "", "Explore →"));
    button.addEventListener("click", () => {
      categoryPage.querySelector("h2").textContent = category.name;
      categoryPage.querySelector(".project-page-lead").textContent = category.brief;
      categoryChoices.replaceChildren();
      category.items.filter(([key]) => key !== "persistent" && key !== "cases" || selected?.task === "classification").forEach(([key, label]) => {
        const option = node("button", "project-result-option", `${label} →`);
        option.type = "button";
        option.addEventListener("click", () => loadComparison(null, null, key));
        categoryChoices.append(option);
      });
      showPage("categories");
    });
    categoryGrid.append(button);
  });
  resultsPage.append(categoryGrid);
  function showModule(key) {
    const item = categories.flatMap((category) => category.items).find(([id]) => id === key);
    if (!item) return;
    modulePage.querySelector("h2").textContent = item[1];
    [...comparison.children].forEach((child) => {
      child.hidden = !child.matches(item[2]);
      if (!child.hidden && child.tagName === "DETAILS") child.open = true;
    });
    showPage("module");
  }
  compareButton.addEventListener("click", () => showPage("results"));

  showPage("home");

  function renderAudit(report) {
    auditContent.replaceChildren();
    const state = node("p", `project-audit-state project-audit-${report.status}`,
      report.status === "verified" ? "Verified: saved evidence passed every check." :
      report.status === "limited" ? `Limited verification: ${report.legacy_count} older item(s) have no creation-time digest.` :
      `Evidence check failed: ${report.failed_count} item(s) need attention.`);
    auditContent.append(state);
    if (report.dataset_profile) {
      const profile = report.dataset_profile;
      const facts = node("p", "table-note", `${profile.samples} labelled samples · ${profile.features} features · ${profile.task}`);
      auditContent.append(facts);
      if (profile.classes) auditContent.append(node("p", "table-note", `Class counts: ${profile.classes.map((item) => `${item.label}: ${item.count}`).join(" · ")}`));
      if (profile.targets) auditContent.append(node("p", "table-note", `Target range: ${profile.targets.minimum} to ${profile.targets.maximum}; median ${profile.targets.median}.`));
    }
    const list = node("ul", "project-audit-checks");
    report.checks.forEach((check) => {
      const item = node("li", `project-audit-${check.status}`);
      item.append(node("strong", "", `${check.status.toUpperCase()} · ${check.item}`), node("span", "", check.detail));
      list.append(item);
    });
    auditContent.append(list, node("p", "table-note", report.note));
    const download = node("button", "secondary-action", "Download audit JSON");
    download.type = "button";
    download.addEventListener("click", () => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
      const link = node("a"); link.href = url; link.download = `project-${report.project_id.slice(0, 8)}-audit.json`;
      document.body.append(link); link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    auditContent.append(download);
  }

  async function loadAudit() {
    if (!selected) return;
    const projectId = selected.id;
    auditContent.replaceChildren(node("p", "table-note", "Checking saved files, predictions and dataset alignment…"));
    try {
      const report = await request(`/api/projects/${encodeURIComponent(projectId)}/audit`);
      if (selected?.id !== projectId || !auditPanel.open) return;
      renderAudit(report);
    } catch (error) {
      if (selected?.id === projectId) auditContent.replaceChildren(node("p", "project-loss", error.message));
    }
  }

  async function request(url, options) {
    const response = await fetch(url, options);
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `Request failed (HTTP ${response.status}).`);
    return body;
  }

  function node(tag, className, value) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (value !== undefined) item.textContent = value;
    return item;
  }

  function downloadAuditFile(contents, mime, filename) {
    const url = URL.createObjectURL(new Blob([contents], { type: mime }));
    const link = node("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function visibleAuditProjects() {
    if (!auditBoardReport) return [];
    const query = auditBoardSearch.value.trim().toLocaleLowerCase();
    return auditBoardReport.projects.filter((project) =>
      (!query || [project.name, project.id].some((value) => value.toLocaleLowerCase().includes(query))) &&
      (!auditBoardTask.value || project.task === auditBoardTask.value) &&
      (auditBoardStatus.value === "all" || auditBoardStatus.value === "attention" && project.status !== "verified" ||
        project.status === auditBoardStatus.value));
  }

  function renderAuditBoard() {
    if (!auditBoardReport) return;
    const projects = visibleAuditProjects();
    const counts = auditBoardReport.summary;
    auditBoardMessage.textContent = `${counts.total} checked · ${counts.failed} failed · ${counts.limited} limited · ${counts.verified} verified. Checked ${new Date(auditBoardReport.checked_at).toLocaleString()}. ${auditBoardReport.note}`;
    auditBoardList.replaceChildren();
    auditBoardCsv.disabled = !projects.length;
    if (!projects.length) {
      auditBoardList.append(node("p", "table-note", counts.total ? "No projects match these filters." : "No saved projects yet."));
      return;
    }
    for (const project of projects) {
      const card = node("article", `project-audit-board-card project-audit-board-${project.status}`);
      const heading = node("div", "project-board-head");
      heading.append(node("strong", "", project.name), node("span", `project-audit-board-badge project-audit-board-badge-${project.status}`, project.status));
      card.append(heading);
      const facts = [project.task || "unreadable metadata", project.version_count == null ? "unknown versions" : `${project.version_count} saved versions`];
      if (project.archived) facts.push("archived");
      card.append(node("p", "project-portfolio-meta", facts.join(" · ")));
      card.append(node("p", "table-note", `${project.failed_count} failed checks · ${project.legacy_count} older items without creation-time digests`));
      if (project.problems.length) {
        const issues = node("ul", "project-audit-board-problems");
        project.problems.forEach((problem) => issues.append(node("li", "", `${problem.item}: ${problem.detail}`)));
        if (project.additional_problem_count) issues.append(node("li", "", `Plus ${project.additional_problem_count} more failed checks. Open the project for details.`));
        card.append(issues);
      } else if (project.status === "limited") {
        card.append(node("p", "table-note", "Saved files are readable, but older items have no upload-time digest."));
      } else card.append(node("p", "table-note", "All saved evidence checks passed."));
      if (project.task) {
        const open = node("button", "secondary-action", "Open detailed checks →");
        open.type = "button";
        open.addEventListener("click", async () => {
          open.disabled = true;
          try {
            picker.value = project.id;
            renderProject(await request(`/api/projects/${encodeURIComponent(project.id)}`));
            auditPanel.open = true;
            auditPanel.scrollIntoView({ behavior: "smooth", block: "start" });
          } catch (error) { auditBoardMessage.textContent = error.message; }
          finally { open.disabled = false; }
        });
        card.append(open);
      }
      auditBoardList.append(card);
    }
  }

  async function refreshAuditBoard() {
    const requestId = ++auditBoardRequest;
    auditBoardMessage.textContent = "Checking saved project evidence…";
    auditBoardRefresh.disabled = true;
    try {
      const report = await request("/api/projects/audit");
      if (requestId !== auditBoardRequest) return;
      auditBoardReport = report;
      auditBoardJson.disabled = false;
      renderAuditBoard();
    } catch (error) {
      if (requestId === auditBoardRequest) auditBoardMessage.textContent = error.message;
    } finally {
      if (requestId === auditBoardRequest) auditBoardRefresh.disabled = false;
    }
  }

  function metric(version, task) {
    const result = task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100;
    return task === "regression" ? `MAE ${result.toFixed(3)}` : `Accuracy ${result.toFixed(1)}%`;
  }

  function portfolioDecisionKey(project) {
    if (project.decision_error) return "unavailable";
    if (!project.decision) return "none";
    return project.decision.current ? project.decision.status : "stale";
  }

  function portfolioMetric(project, value) {
    return project.task === "classification" ? `${(value * 100).toFixed(1)}%` : `MAE ${value.toFixed(3)}`;
  }

  function portfolioTrend(project) {
    const points = project.metric_history;
    if (points.length < 2) return node("span", "table-note", "Add another version to see a trend.");
    const values = points.map((point) => point.value);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const width = 240;
    const height = 54;
    const coordinates = values.map((value, index) => {
      const x = 7 + index * (width - 14) / (values.length - 1);
      const y = 7 + (project.task === "regression" ? (value - min) : (max - value)) * (height - 14) / span;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `${project.metric_name === "accuracy" ? "Accuracy" : "MAE"} across ${points.length} saved versions`);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    line.setAttribute("points", coordinates.join(" "));
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", "#248567");
    line.setAttribute("stroke-width", "3");
    line.setAttribute("stroke-linecap", "round");
    line.setAttribute("stroke-linejoin", "round");
    svg.append(line);
    return svg;
  }

  function visiblePortfolioProjects() {
    const query = portfolioSearch.value.trim().toLocaleLowerCase();
    const result = portfolioProjects.filter((project) =>
      (!query || [project.name, project.dataset, project.latest_filename].some((value) => value.toLocaleLowerCase().includes(query))) &&
      (portfolioStatus.value === "all" || portfolioStatus.value === "archived" && project.archived ||
        portfolioStatus.value === "active" && !project.archived ||
        portfolioStatus.value === "attention" && project.needs_attention) &&
      (!portfolioTask.value || project.task === portfolioTask.value) &&
      (!portfolioDecision.value || portfolioDecisionKey(project) === portfolioDecision.value));
    if (portfolioSort.value === "name") result.sort((a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
    else if (portfolioSort.value === "versions") result.sort((a, b) => b.version_count - a.version_count || b.latest_at.localeCompare(a.latest_at));
    else if (portfolioSort.value === "attention") result.sort((a, b) => Number(b.needs_attention) - Number(a.needs_attention) || b.open_reviews - a.open_reviews || b.latest_at.localeCompare(a.latest_at));
    else result.sort((a, b) => (portfolioSort.value === "oldest" ? a.latest_at.localeCompare(b.latest_at) : b.latest_at.localeCompare(a.latest_at)) || a.id.localeCompare(b.id));
    return result;
  }

  function renderPortfolio() {
    const projects = visiblePortfolioProjects();
    portfolioStats.replaceChildren();
    portfolioList.replaceChildren();
    if (!projects.length) {
      portfolioList.append(node("p", "table-note", portfolioProjects.length ? "No projects match these filters." : "No saved projects yet. Return home to create one."));
      return;
    }
    for (const project of projects) {
      const card = node("article", "project-portfolio-card");
      if (project.archived) card.classList.add("project-portfolio-archived");
      const header = node("div", "project-portfolio-card-header");
      header.append(node("strong", "", project.name), node("span", "project-portfolio-task", project.archived ? "Archived" : project.task));
      card.append(header);
      card.append(node("p", "project-portfolio-meta", `${project.version_count} saved versions · ${project.sample_count} fixed samples · latest V${project.latest_version}`));
      const open = node("button", "secondary-action", "Open timeline →");
      open.type = "button";
      open.addEventListener("click", async () => {
        picker.value = project.id;
        try {
          renderProject(await request(`/api/projects/${encodeURIComponent(project.id)}`));
          detail.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (error) { message.textContent = error.message; }
      });
      const actions = node("div", "project-portfolio-card-actions");
      const rename = node("button", "secondary-action", "Rename");
      rename.type = "button";
      const renameForm = node("form", "project-portfolio-rename");
      const renameInput = node("input"); renameInput.type = "text"; renameInput.maxLength = 100; renameInput.required = true;
      renameInput.value = project.name; renameInput.setAttribute("aria-label", `New name for ${project.name}`);
      const renameSave = node("button", "secondary-action", "Save name"); renameSave.type = "submit";
      const renameCancel = node("button", "secondary-action", "Cancel"); renameCancel.type = "button";
      renameCancel.addEventListener("click", () => { renameForm.hidden = true; renameInput.value = project.name; });
      renameForm.append(renameInput, renameSave, renameCancel);
      renameForm.hidden = true;
      rename.addEventListener("click", () => { renameForm.hidden = !renameForm.hidden; if (!renameForm.hidden) renameInput.focus(); });
      renameForm.addEventListener("submit", async (event) => {
        event.preventDefault(); renameSave.disabled = true;
        const form = new FormData(); form.append("name", renameInput.value);
        try { await request(`/api/projects/${encodeURIComponent(project.id)}/rename`, { method: "POST", body: form });
          await refresh(project.id); message.textContent = "Project name updated.";
        } catch (error) { message.textContent = error.message; }
        finally { renameSave.disabled = false; }
      });
      const archive = node("button", "secondary-action", project.archived ? "Restore" : "Archive");
      archive.type = "button";
      archive.addEventListener("click", async () => {
        archive.disabled = true;
        const form = new FormData(); form.append("archived", String(!project.archived));
        try { await request(`/api/projects/${encodeURIComponent(project.id)}/archive`, { method: "POST", body: form });
          await refresh(project.id);
          message.textContent = project.archived ? "Project restored. You can add new versions again." : "Project archived. Its saved evidence remains available.";
        } catch (error) { message.textContent = error.message; }
        finally { archive.disabled = false; }
      });
      const remove = node("button", "secondary-action project-delete-action", "Delete project");
      remove.type = "button";
      const deleteConfirm = node("div", "project-delete-confirm");
      deleteConfirm.hidden = true;
      deleteConfirm.append(node("p", "", `Move “${project.name}” and all its saved files to Recently deleted? You can restore it later.`));
      const cancelDelete = node("button", "secondary-action", "Cancel");
      cancelDelete.type = "button";
      cancelDelete.addEventListener("click", () => { deleteConfirm.hidden = true; });
      const confirmDelete = node("button", "primary-action", "Move to Recently deleted");
      confirmDelete.type = "button";
      confirmDelete.addEventListener("click", async () => {
        confirmDelete.disabled = true;
        const form = new FormData(); form.append("confirm", "delete");
        try {
          await request(`/api/projects/${encodeURIComponent(project.id)}/delete`, { method: "POST", body: form });
          await refresh();
          await refreshDeletedProjects();
          showPage("search");
          message.textContent = `Moved ${project.name} to Recently deleted. You can restore it under More filters and project tools.`;
        } catch (error) { message.textContent = error.message; confirmDelete.disabled = false; }
      });
      deleteConfirm.append(cancelDelete, confirmDelete);
      remove.addEventListener("click", () => { deleteConfirm.hidden = !deleteConfirm.hidden; });
      const more = node("details", "project-portfolio-more");
      more.append(node("summary", "", "More"), rename, archive, remove, renameForm, deleteConfirm);
      actions.append(open, more);
      card.append(actions);
      portfolioList.append(card);
    }
  }

  async function refreshPortfolio() {
    const requestId = ++portfolioRequest;
    const { projects } = await request("/api/projects/overview");
    if (requestId !== portfolioRequest) return;
    portfolioProjects = projects;
    portfolioExport.disabled = !projects.length;
    renderPortfolio();
    if (boardProjects !== null && boardDetails.open) refreshReviewBoard();
  }

  function visibleBoardProjects() {
    if (!boardProjects) return [];
    const query = boardSearch.value.trim().toLocaleLowerCase();
    return boardProjects.filter((project) =>
      (!query || [project.name, project.latest_filename].some((value) => value.toLocaleLowerCase().includes(query))) &&
      (!boardTask.value || project.task === boardTask.value) &&
      (boardStatus.value === "all" || boardStatus.value === "attention" && project.needs_attention ||
       boardStatus.value === "active" && !project.archived || boardStatus.value === "archived" && project.archived));
  }

  function boardChange(project, value) {
    const display = project.task === "classification" ? value * 100 : value;
    return `${display > 0 ? "+" : ""}${display.toFixed(project.task === "classification" ? 1 : 3)}${project.task === "classification" ? " pp accuracy" : " MAE"}`;
  }

  function renderReviewBoard() {
    const projects = visibleBoardProjects();
    boardList.replaceChildren();
    boardExport.disabled = !projects.length;
    if (!projects.length) {
      boardMessage.textContent = boardProjects.length ? "No projects match these filters." : "No saved projects yet.";
      return;
    }
    const attention = projects.filter((project) => project.needs_attention).length;
    boardMessage.textContent = `${projects.length} projects shown · ${attention} need attention. Paired counts use each project's saved baseline and latest version; metrics from different datasets are not directly comparable.`;
    for (const project of projects) {
      const card = node("article", "project-board-card");
      const head = node("div", "project-board-head");
      head.append(node("strong", "", project.name), node("span", "project-portfolio-task", `${project.task}${project.archived ? " · archived" : ""}`));
      card.append(head);
      card.append(node("p", "project-portfolio-meta", `V${project.baseline_version} baseline → V${project.latest_version} latest · ${project.sample_count} fixed samples`));
      const metrics = node("div", "project-board-metrics");
      metrics.append(node("span", "", `Baseline ${portfolioMetric(project, project.baseline_metric)}`),
        node("strong", "", `Latest ${portfolioMetric(project, project.latest_metric)}`));
      card.append(metrics);
      if (project.candidate) {
        card.append(node("p", project.task === "classification" ? project.metric_change > 0 ? "project-gain" : project.metric_change < 0 ? "project-loss" : "table-note" : project.metric_change < 0 ? "project-gain" : project.metric_change > 0 ? "project-loss" : "table-note",
          `${boardChange(project, project.metric_change)} from saved baseline · ${boardChange(project, project.candidate.change_from_previous)} from V${project.candidate.previous_version}`));
        const counts = node("div", "project-board-counts");
        [["improved", "Improved"], ["regressed", "Regressed"], ["unchanged", "Unchanged"]].forEach(([key, label]) => {
          const count = project.candidate[key];
          const segment = node("div", `project-board-count project-board-${key}`);
          const track = node("span", "project-board-count-track");
          const fill = node("span", "project-board-count-fill");
          fill.style.width = `${100 * count / project.sample_count}%`;
          track.append(fill);
          segment.append(node("span", "", label), track, node("strong", "", String(count)));
          counts.append(segment);
        });
        card.append(counts);
        if (project.candidate.weakest_class) {
          const weak = project.candidate.weakest_class;
          card.append(node("p", "project-portfolio-meta", `Lowest latest class accuracy: ${weak.label} · ${(weak.accuracy * 100).toFixed(1)}% of ${weak.count} samples`));
        }
      } else if (project.error) card.append(node("p", "project-loss", `Saved comparison needs repair: ${project.error}`));
      else card.append(node("p", "table-note", "Add another version to compare with this baseline."));
      const decisionKey = portfolioDecisionKey(project);
      const decisionText = { none: "Decision pending", stale: "Decision needs recheck", approved: "Approved by reviewer", needs_work: "Needs work", deferred: "Deferred", unavailable: "Decision unavailable" }[decisionKey];
      const indicators = node("div", "project-board-indicators");
      indicators.append(node("span", `project-portfolio-decision project-portfolio-${decisionKey.replaceAll("_", "-")}`, decisionText));
      if (project.open_reviews) indicators.append(node("span", "project-portfolio-alert", `${project.open_reviews} open sample reviews`));
      if (project.candidate?.changed_reviews) indicators.append(node("span", "project-portfolio-alert", `${project.candidate.changed_reviews} reviews need recheck`));
      if (project.review_error) indicators.append(node("span", "project-portfolio-alert", "Review notes unavailable"));
      card.append(indicators);
      const open = node("button", "secondary-action", project.version_count > 1 ? "Open candidate review →" : "Open timeline →");
      open.type = "button";
      open.addEventListener("click", async () => {
        open.disabled = true;
        try {
          picker.value = project.id;
          renderProject(await request(`/api/projects/${encodeURIComponent(project.id)}`));
          if (project.version_count > 1) {
            renderComparison(await request(`/api/projects/${encodeURIComponent(project.id)}/compare`));
            const panel = comparison.querySelector(".project-candidate-check");
            if (panel) panel.open = true;
            comparison.hidden = false;
            (panel || comparison).scrollIntoView({ behavior: "smooth", block: "start" });
          } else detail.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (error) { boardMessage.textContent = `Could not open ${project.name}: ${error.message}`; }
        finally { open.disabled = false; }
      });
      card.append(open);
      boardList.append(card);
    }
  }

  async function refreshReviewBoard() {
    const requestId = ++boardRequest;
    boardRefresh.disabled = true;
    boardMessage.textContent = "Reading saved candidate evidence…";
    try {
      const { projects } = await request("/api/projects/review-board");
      if (requestId !== boardRequest) return;
      boardProjects = projects;
      renderReviewBoard();
    } catch (error) { if (requestId === boardRequest) boardMessage.textContent = `Could not load review board: ${error.message}`; }
    finally { if (requestId === boardRequest) boardRefresh.disabled = false; }
  }

  function decisionBadgeClass(item) {
    if (!item.status) return "project-decision-badge-none";
    if (!item.evidence_current) return "project-decision-badge-stale";
    return `project-decision-badge-${item.status.replaceAll("_", "-")}`;
  }

  function timelineSummary(report) {
    const project = report.project;
    const versions = project.versions;
    const latest = versions.at(-1);
    const baseline = versions.find((version) => version.number === Number(project.baseline_version)) || versions[0];
    const lines = [
      `${project.name} — model version timeline`,
      `Task: ${project.task}`,
      `Fixed labelled samples: ${project.sample_count}`,
      `Dataset: ${project.dataset.filename}`,
      `Saved baseline: V${baseline.number} · ${baseline.filename}`,
      `Latest version: V${latest.number} · ${latest.filename}`,
      "",
      "Saved versions (upload order)",
      ...versions.map((version) => `V${version.number} · ${version.filename} · ${metric(version, project.task)} · ${version.created_at}${version.note ? ` · Note: ${version.note}` : ""}`),
      "",
      `Latest V${latest.number} compared with each earlier version on the same samples`,
    ];
    report.comparisons.forEach((item) => {
      if (project.task === "classification") {
        const delta = item.accuracy_change * 100;
        lines.push(`V${item.against_version} → V${latest.number}: accuracy ${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp; ${item.improved} wrong → correct; ${item.regressed} correct → wrong`);
      } else {
        lines.push(`V${item.against_version} → V${latest.number}: MAE change ${item.mae_change > 0 ? "+" : ""}${item.mae_change.toFixed(3)} (negative is better)`);
      }
    });
    lines.push("", "Changes between consecutive saved versions");
    report.adjacent_changes.forEach((item) => {
      if (project.task === "classification") {
        const delta = item.accuracy_change * 100;
        lines.push(`V${item.against_version} → V${item.target_version}: accuracy ${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp; ${item.improved} wrong → correct; ${item.regressed} correct → wrong`);
      } else {
        lines.push(`V${item.against_version} → V${item.target_version}: MAE change ${item.mae_change > 0 ? "+" : ""}${item.mae_change.toFixed(3)}; ${item.improved} lower-error samples; ${item.regressed} higher-error samples`);
      }
    });
    if (project.task === "classification") {
      lines.push("", `Class accuracy: saved baseline V${baseline.number} → latest V${latest.number}`);
      Object.entries(report.class_trends).forEach(([label, points]) => {
        const before = points.find((point) => point.version === baseline.number);
        const after = points.find((point) => point.version === latest.number);
        if (!before || !after) return;
        const delta = (after.accuracy - before.accuracy) * 100;
        lines.push(`${label} (${before.count} samples): ${(before.accuracy * 100).toFixed(1)}% → ${(after.accuracy * 100).toFixed(1)}% (${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp)`);
      });
    }
    lines.push("", "These are descriptive results on the saved labelled samples, not a significance test.");
    return lines.join("\n") + "\n";
  }

  function downloadTimelineSummary(report) {
    const blob = new Blob([timelineSummary(report)], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = node("a");
    link.href = url;
    link.download = `project-${report.project.id.slice(0, 8)}-timeline.txt`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  function renderExplanationTimeline(container, result) {
    container.replaceChildren();
    if (!result.available) {
      container.append(node("p", "table-note", result.reason));
      return;
    }
    if (result.kind === "image") {
      renderImageExplanationTimeline(container, result);
      return;
    }
    container.append(node("p", "table-note", result.note));
    const versions = result.project.versions;
    const requestedLabel = (method) => method === "tree_shap" ? "Tree SHAP" : method === "lime" ? "LIME" : "Auto";
    const methodStatus = node("details", "project-method-status");
    methodStatus.append(node("summary", "", `Explanation methods used by each version · ${versions.length} models`),
      node("p", "table-note", "Requested is the upload setting. Used means the method actually produced a result for this model. Auto tries both Tree SHAP and LIME when supported."));
    const statusTable = node("table", "comparison-table");
    const statusHead = node("tr");
    const statusMethods = result.project.task === "regression" ? ["permutation"] : ["tree_shap", "lime"];
    const statusLabels = { tree_shap: "Tree SHAP", lime: "LIME", permutation: "Permutation importance" };
    ["Model", "Requested", ...statusMethods.map((method) => statusLabels[method])].forEach((label) => statusHead.append(node("th", "", label)));
    statusTable.append(statusHead);
    versions.forEach((version) => {
      const row = node("tr");
      row.append(node("td", "", `V${version.number} · ${version.filename}`),
        node("td", "", result.project.task === "regression" ? "Permutation importance" : requestedLabel(version.explanation_method)));
      statusMethods.forEach((method) => {
        const explanation = version.explanations?.[method];
        const requested = result.project.task === "regression" || !version.explanation_method || version.explanation_method === "auto" || version.explanation_method === method;
        const status = explanation?.available ? "Used" : requested ? "Unavailable" : "Not selected";
        const cell = node("td", explanation?.available ? "project-method-used" : "", status);
        if (explanation?.note) cell.title = explanation.note;
        row.append(cell);
      });
      statusTable.append(row);
    });
    const statusScroll = node("div", "table-scroll");
    statusScroll.append(statusTable);
    methodStatus.append(statusScroll);
    container.append(methodStatus);
    const picker = node("label", "project-class-picker", "Explanation method");
    const select = node("select");
    const methodLabels = { tree_shap: "Tree SHAP", lime: "LIME", permutation: "Permutation importance" };
    result.methods.forEach((value) => {
      const option = node("option", "", methodLabels[value] || value);
      option.value = value;
      select.append(option);
    });
    picker.append(select);
    container.append(picker);
    const selectedMethodNote = node("p", "table-note");
    container.append(selectedMethodNote);
    const body = node("div", "");
    const review = node("section", "project-explanation-review");
    const referencePicker = node("label", "project-class-picker", "Reference version");
    const referenceSelect = node("select");
    const targetPicker = node("label", "project-class-picker", "Compare with");
    const targetSelect = node("select");
    versions.forEach((version) => {
      [referenceSelect, targetSelect].forEach((control) => {
        const option = node("option", "", `V${version.number} · ${version.filename}`);
        option.value = String(version.number);
        control.append(option);
      });
    });
    referenceSelect.value = String(result.baseline_version);
    targetSelect.value = String(versions.at(-1).number);
    referencePicker.append(referenceSelect);
    targetPicker.append(targetSelect);
    const reviewControls = node("div", "project-explanation-review-controls");
    reviewControls.append(referencePicker, targetPicker);
    const reviewBody = node("div");
    review.append(node("h4", "", "Inspect any two saved versions"), reviewControls, reviewBody);
    container.append(review);
    container.append(body);
    let reviewRequest = 0;
    const drawReview = async () => {
      const current = ++reviewRequest;
      reviewBody.replaceChildren(node("p", "table-note", "Checking saved explanation rankings…"));
      if (versions.length < 2 || referenceSelect.value === targetSelect.value) {
        reviewBody.replaceChildren(node("p", "table-note", "Choose two different versions."));
        return;
      }
      try {
        const params = new URLSearchParams({ reference: referenceSelect.value, target: targetSelect.value, method: select.value });
        const evidence = await request(`/api/projects/${result.project.id}/explanation-review?${params}`);
        if (current !== reviewRequest) return;
        reviewBody.replaceChildren();
        const comparison = evidence.comparison;
        const metricChange = evidence.metric === "accuracy" ? evidence.metric_change * 100 : evidence.metric_change;
        const metricText = `${metricChange > 0 ? "+" : ""}${metricChange.toFixed(evidence.metric === "accuracy" ? 1 : 3)} ${evidence.metric === "accuracy" ? "pp accuracy" : "MAE"}`;
        const stat = node("div", "project-explanation-review-stats");
        const tile = (label, value) => {
          const block = node("div", "project-explanation-review-stat");
          block.append(node("span", "", label), node("strong", "", value));
          return block;
        };
        stat.append(tile("Model metric change", metricText));
        stat.append(tile("Feature rank correlation", comparison.available && comparison.rank_correlation !== null ? comparison.rank_correlation.toFixed(2) : "—"));
        stat.append(tile("Top-five features shared", comparison.available && comparison.top_feature_total !== null ? `${comparison.top_feature_overlap}/${comparison.top_feature_total}` : "—"));
        reviewBody.append(stat);
        if (!comparison.available) {
          reviewBody.append(node("p", "table-note", comparison.reason));
          return;
        }
        const topChange = node("p", "table-note", `Entered top five: ${evidence.entered_top_five.join(", ") || "none"}. Left top five: ${evidence.left_top_five.join(", ") || "none"}.`);
        reviewBody.append(topChange);
        const trend = node("div", "project-explanation-trend");
        trend.append(node("h5", "", `Every version compared with V${evidence.reference_version}`));
        evidence.trend.forEach((entry) => {
          const line = node("div", "project-explanation-trend-row");
          line.append(node("span", "", `V${entry.version}`));
          const track = node("span", "project-explanation-trend-track");
          const fill = node("span", "project-explanation-trend-fill");
          fill.style.width = `${entry.available && entry.rank_correlation !== null ? Math.max(0, (entry.rank_correlation + 1) / 2 * 100) : 0}%`;
          track.append(fill);
          line.append(track, node("span", "", entry.available && entry.rank_correlation !== null ? entry.rank_correlation.toFixed(2) : "—"));
          trend.append(line);
        });
        trend.append(node("p", "table-note", "Bar positions map rank correlation from −1 (empty) to +1 (full). A blank value means the comparison is unavailable or all importance values are tied."));
        reviewBody.append(trend);
        const featured = evidence.feature_movements.filter((item) => item.reference_rank <= 5 || item.target_rank <= 5)
          .sort((a, b) => Math.min(a.reference_rank, a.target_rank) - Math.min(b.reference_rank, b.target_rank));
        const maximum = Math.max(0, ...featured.flatMap((item) => [Math.abs(item.reference_importance), Math.abs(item.target_importance)]));
        const chart = node("div", "project-importance-comparison");
        chart.append(node("h5", "", "Top-feature importance for the selected pair"));
        chart.append(node("p", "table-note", "Values are compared within the selected explanation method. Bars show magnitude; signed values remain visible for permutation importance."));
        featured.forEach((item) => {
          const feature = node("div", "project-importance-feature");
          feature.append(node("strong", "", item.feature));
          [[evidence.reference_version, item.reference_importance, "baseline"], [evidence.target_version, item.target_importance, "latest"]].forEach(([version, value, kind]) => {
            const line = node("div", "project-importance-line");
            const track = node("span", "project-importance-track");
            const fill = node("span", `project-importance-fill ${kind}`);
            fill.style.width = `${maximum > 0 ? Math.abs(value) / maximum * 100 : 0}%`;
            track.append(fill);
            line.append(node("span", "", `V${version}`), track, node("span", "", value.toFixed(3)));
            feature.append(line);
          });
          chart.append(feature);
        });
        reviewBody.append(chart);
        const movers = evidence.feature_movements.filter((item) => item.rank_gain !== 0).slice(0, 10);
        const table = node("table", "comparison-table");
        const header = node("tr");
        ["Feature", `V${evidence.reference_version} rank`, `V${evidence.target_version} rank`, "Rank gain"].forEach((label) => header.append(node("th", "", label)));
        table.append(header);
        movers.forEach((item) => {
          const row = node("tr");
          row.append(node("td", "", item.feature), node("td", "", String(item.reference_rank)), node("td", "", String(item.target_rank)),
            node("td", item.rank_gain > 0 ? "project-gain" : "project-loss", `${item.rank_gain > 0 ? "+" : ""}${item.rank_gain}`));
          table.append(row);
        });
        const scroll = node("div", "table-scroll");
        scroll.append(table);
        reviewBody.append(node("h5", "", "Largest feature rank changes"), movers.length ? scroll : node("p", "table-note", "No feature ranks changed."), node("p", "table-note", evidence.note));
        const exportButton = node("button", "secondary-action", "Download this version review (CSV)");
        exportButton.type = "button";
        exportButton.addEventListener("click", () => {
          const cell = (value) => {
            const raw = String(value ?? "");
            const safe = /^[=+@-]/.test(raw.trimStart()) && !/^-?\d+(\.\d+)?$/.test(raw) ? `'${raw}` : raw;
            return `"${safe.replaceAll('"', '""')}"`;
          };
          const rows = [["Method", "Reference version", "Target version", "Feature", "Reference rank", "Target rank", "Rank gain", "Reference importance", "Target importance"]];
          evidence.feature_movements.forEach((item) => rows.push([evidence.method, evidence.reference_version, evidence.target_version,
            item.feature, item.reference_rank, item.target_rank, item.rank_gain, item.reference_importance, item.target_importance]));
          downloadAuditFile("\ufeff" + rows.map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n", "text/csv;charset=utf-8",
            `project-${result.project.id.slice(0, 8)}-${evidence.method}-v${evidence.reference_version}-v${evidence.target_version}.csv`);
        });
        reviewBody.append(exportButton);
      } catch (error) {
        if (current === reviewRequest) reviewBody.replaceChildren(node("p", "project-loss", `Could not review explanations: ${error.message}`));
      }
    };
    const draw = () => {
      body.replaceChildren();
      const method = select.value;
      selectedMethodNote.textContent = method === "tree_shap"
        ? "Showing Tree SHAP: contributions from compatible tree models, summarized as mean absolute feature importance."
        : method === "lime"
          ? "Showing LIME: local surrogate explanations on fixed sampled rows. Compare feature rankings within LIME."
          : "Showing permutation importance: the change in MAE after shuffling each feature.";
      const available = versions.filter((version) => version.explanations?.[method]?.available);
      if (!available.length) {
        body.append(node("p", "table-note", versions.map((version) => version.explanations?.[method]?.note).find(Boolean) || "This method was not selected for these uploaded versions."));
        return;
      }
      const missing = versions.filter((version) => !version.explanations?.[method]?.available);
      if (missing.length) body.append(node("p", "table-note", `Not shown for ${missing.map((version) => `V${version.number}`).join(", ")}. ${missing.map((version) => version.explanations?.[method]?.note).find(Boolean) || "That method was not selected when these versions were uploaded."}`));
      const baseline = versions.find((version) => version.number === Number(result.project.baseline_version)) || versions[0];
      const baselineFeatures = baseline.explanations[method]?.available ? baseline.explanations[method].features : [];
      const latestFeatures = versions.at(-1).explanations[method]?.available ? versions.at(-1).explanations[method].features : [];
      const summary = node("section", "project-explanation-summary");
      summary.append(node("h4", "", `Compared with saved baseline V${result.baseline_version}`));
      summary.append(node("p", "table-note", "Spearman correlation compares all feature ranks within the selected method: 1 means identical ordering, 0 means no rank association, and −1 means reversed ordering. Tied importances share ranks. Top-feature overlap counts shared positive features among each model's top five. These are descriptive comparisons, not a calibrated regression verdict."));
      const summaryTable = node("table", "comparison-table");
      const summaryHead = node("tr");
      const regression = result.project.task === "regression";
      ["Version", regression ? "MAE change" : "Accuracy change", "Rank correlation", "Top features shared"].forEach((label) => summaryHead.append(node("th", "", label)));
      summaryTable.append(summaryHead);
      (result.comparisons?.[method] || []).forEach((entry) => {
        const row = node("tr");
        const version = versions.find((item) => item.number === entry.version);
        const delta = regression ? entry.mae_change : entry.accuracy_change * 100;
        row.append(node("td", "", `V${entry.version} · ${version.filename}`));
        row.append(node("td", delta === 0 ? "" : (regression ? delta < 0 : delta > 0) ? "project-gain" : "project-loss", `${delta > 0 ? "+" : ""}${delta.toFixed(regression ? 3 : 1)}${regression ? "" : " pp"}`));
        const correlation = entry.rank_correlation === null || entry.rank_correlation === undefined ? "—" : entry.rank_correlation.toFixed(2);
        const overlap = entry.top_feature_overlap === null || entry.top_feature_overlap === undefined ? "—" : `${entry.top_feature_overlap}/${entry.top_feature_total}`;
        const correlationCell = node("td", "", correlation);
        const overlapCell = node("td", "", overlap);
        if (!entry.available) {
          correlationCell.title = entry.reason;
          overlapCell.title = entry.reason;
        }
        row.append(correlationCell, overlapCell);
        summaryTable.append(row);
      });
      const summaryScroll = node("div", "table-scroll");
      summaryScroll.append(summaryTable);
      summary.append(summaryScroll);
      body.append(summary);
      const featured = [...new Set([...baselineFeatures.slice(0, 5), ...latestFeatures.slice(0, 5)].map((item) => item.feature))];
      if (!featured.length) featured.push(...available[0].explanations[method].features.slice(0, 5).map((item) => item.feature));
      if (regression && featured.length) {
        const chart = node("section", "project-importance-comparison");
        chart.append(node("h4", "", `Feature importance · V${baseline.number} vs V${versions.at(-1).number}`));
        chart.append(node("p", "table-note", "Mean MAE increase after shuffling each feature. A longer bar means the model relied on that feature more; negative values are shown numerically."));
        const first = new Map(baselineFeatures.map((item) => [item.feature, item.importance]));
        const last = new Map(latestFeatures.map((item) => [item.feature, item.importance]));
        const maximum = Math.max(0, ...featured.flatMap((feature) => [first.get(feature) || 0, last.get(feature) || 0]));
        featured.forEach((feature) => {
          const item = node("div", "project-importance-feature");
          item.append(node("strong", "", feature));
          [[baseline.number, first.get(feature), "baseline"], [versions.at(-1).number, last.get(feature), "latest"]].forEach(([number, value, kind]) => {
            const line = node("div", "project-importance-line");
            line.append(node("span", "", `V${number}`));
            const track = node("span", "project-importance-track");
            const fill = node("span", `project-importance-fill ${kind}`);
            fill.style.width = `${maximum > 0 ? Math.max(0, value || 0) / maximum * 100 : 0}%`;
            track.append(fill);
            line.append(track, node("span", "", value === undefined ? "—" : value.toFixed(3)));
            item.append(line);
          });
          chart.append(item);
        });
        body.append(chart);
      }
      const table = node("table", "comparison-table");
      const head = node("tr");
      ["Feature", ...versions.map((version) => `V${version.number} rank`)].forEach((label) => head.append(node("th", "", label)));
      table.append(head);
      featured.forEach((feature) => {
        const row = node("tr");
        row.append(node("th", "", feature));
        versions.forEach((version) => {
          const features = version.explanations?.[method]?.available ? version.explanations[method].features : [];
          const index = features.findIndex((item) => item.feature === feature);
          row.append(node("td", "", index < 0 ? "—" : String(index + 1)));
        });
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      body.append(node("p", "table-note", `Feature ranks from saved baseline V${baseline.number} and latest V${versions.at(-1).number}; 1 means most influential within this method. A changed rank shows a changed explanation, not necessarily a changed prediction.`), scroll);
      const exportButton = node("button", "secondary-action", "Download all feature ranks (CSV)");
      exportButton.type = "button";
      exportButton.addEventListener("click", () => {
        const names = [...new Set(versions.flatMap((version) =>
          (version.explanations?.[method]?.available ? version.explanations[method].features : []).map((item) => item.feature)))].sort();
        const cell = (value) => {
          const raw = String(value ?? "");
          const safe = /^[=+@-]/.test(raw.trimStart()) && !/^-?\d+(\.\d+)?$/.test(raw) ? `'${raw}` : raw;
          return `"${safe.replaceAll('"', '""')}"`;
        };
        const rows = [["Feature", ...versions.flatMap((version) => [`V${version.number} importance`, `V${version.number} rank`])]];
        names.forEach((feature) => {
          rows.push([feature, ...versions.flatMap((version) => {
            const features = version.explanations?.[method]?.available ? version.explanations[method].features : [];
            const index = features.findIndex((item) => item.feature === feature);
            return index < 0 ? ["", ""] : [features[index].importance, index + 1];
          })]);
        });
        const csv = rows.map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n";
        const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
        const link = node("a");
        link.href = url;
        link.download = `project-${result.project.id.slice(0, 8)}-${method}-ranks.csv`;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      body.append(exportButton);
    };
    select.addEventListener("change", () => { draw(); drawReview(); });
    referenceSelect.addEventListener("change", drawReview);
    targetSelect.addEventListener("change", drawReview);
    draw();
    if (versions.length > 1) drawReview();
  }

  function renderImageExplanationTimeline(container, result) {
    const versions = result.project.versions;
    const baselineIndex = result.baseline_version - 1;
    const baseline = versions[baselineIndex];
    container.append(node("p", "table-note", result.note));
    const controls = node("div", "project-image-audit-controls");
    const targetLabel = node("label", "project-class-picker", "Compare baseline with version");
    const targetSelect = node("select");
    versions.forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      targetSelect.append(option);
    });
    targetSelect.value = String(versions.at(-1).number);
    targetLabel.append(targetSelect);
    const filterLabel = node("label", "project-class-picker", "Samples");
    const filterSelect = node("select");
    [["all", "All audited images"], ["same", "Same prediction"], ["changed", "Changed prediction"], ["comparable", "Comparable maps"]].forEach(([value, label]) => {
      const option = node("option", "", label);
      option.value = value;
      filterSelect.append(option);
    });
    filterLabel.append(filterSelect);
    controls.append(targetLabel, filterLabel);
    container.append(controls);
    const body = node("div", "project-image-audit-body");
    container.append(body);
    let visibleCount = 18;
    const drawMap = (heading, map, method) => {
      const panel = node("div", "project-image-map-panel");
      panel.append(node("strong", "", heading));
      if (!Array.isArray(map) || !map.length || !Array.isArray(map[0])) {
        panel.append(node("p", "table-note", "No explanation map for this model and sample."));
        return panel;
      }
      const maximum = Math.max(...map.flat().map((value) => Math.abs(Number(value) || 0)), 0);
      if (maximum === 0) {
        panel.append(node("p", "table-note", method === "grad_cam"
          ? "No positive Grad-CAM activation for this image; map similarity is undefined."
          : "No nonzero attribution for this image; map similarity is undefined."));
        return panel;
      }
      const canvas = node("canvas", "project-image-map");
      canvas.width = map[0].length;
      canvas.height = map.length;
      const context = canvas.getContext("2d");
      const pixels = context.createImageData(canvas.width, canvas.height);
      const blend = (from, to, amount) => from.map((channel, index) => Math.round(channel + (to[index] - channel) * amount));
      map.forEach((row, y) => row.forEach((raw, x) => {
        const value = Number(raw) || 0;
        const strength = maximum ? Math.min(1, Math.abs(value) / maximum) : 0;
        let color;
        if (method === "grad_cam") {
          color = strength < 0.5
            ? blend([40, 125, 174], [247, 249, 250], strength * 2)
            : blend([247, 249, 250], [239, 100, 54], (strength - 0.5) * 2);
        } else {
          color = blend([247, 249, 250], value < 0 ? [40, 125, 174] : [239, 100, 54], strength);
        }
        const offset = (y * canvas.width + x) * 4;
        pixels.data.set([...color, 255], offset);
      }));
      context.putImageData(pixels, 0, 0);
      canvas.title = method === "grad_cam" ? "Grad-CAM: blue = lower activation, red = higher activation" : "Blue = contribution opposing the predicted class; red = supporting it";
      panel.append(canvas);
      return panel;
    };
    const draw = () => {
      body.replaceChildren();
      const targetIndex = Number(targetSelect.value) - 1;
      const target = versions[targetIndex];
      const comparison = result.comparisons[targetIndex];
      const baselineMaps = baseline.image_explanations;
      const targetMaps = target.image_explanations;
      const summary = node("div", "project-image-audit-summary");
      [["Reference", `V${baseline.number} · ${baseline.filename}`], ["Selected", `V${target.number} · ${target.filename}`],
        [`Same prediction · all ${comparison.full_prediction_count.toLocaleString()} samples`, `${comparison.full_prediction_agreement.toLocaleString()}/${comparison.full_prediction_count.toLocaleString()}`],
        ["Comparable maps · audit subset", `${comparison.comparable}/${result.samples.length}`],
        ["Mean map cosine", comparison.mean_similarity == null ? "—" : comparison.mean_similarity.toFixed(3)]].forEach(([label, value]) => {
        const card = node("div", "project-image-audit-stat");
        card.append(node("span", "", label), node("strong", "", value));
        summary.append(card);
      });
      body.append(summary);
      body.append(node("p", "table-note", `Methods: V${baseline.number} ${baselineMaps.label}; V${target.number} ${targetMaps.label}. ${comparison.reason || "Similarity is calculated only where both models predict the same class and both maps exist."}`));
      const history = node("div", "project-image-audit-history");
      history.append(node("h4", "", "Map similarity with saved baseline by version"));
      result.comparisons.forEach((entry) => {
        const line = node("div", "project-image-audit-history-line");
        line.append(node("span", "", `V${entry.version}`));
        const track = node("span", "project-image-audit-track");
        const fill = node("span", "project-image-audit-fill");
        fill.style.width = `${Math.max(0, entry.mean_similarity || 0) * 100}%`;
        track.append(fill);
        line.append(track, node("span", "", entry.mean_similarity == null ? "—" : entry.mean_similarity.toFixed(2)));
        if (entry.reason) line.title = entry.reason;
        history.append(line);
      });
      body.append(history);
      body.append(node("p", "table-note", baselineMaps.method === "grad_cam" && targetMaps.method === "grad_cam"
        ? "Heatmap colors: blue shows lower Grad-CAM activation; red shows higher activation. Each map uses its own color range."
        : "Heatmap colors: blue opposes the predicted class; red supports it. Each map uses its own color range."));
      const exportButton = node("button", "secondary-action", "Download fixed-sample image audit (CSV)");
      exportButton.type = "button";
      exportButton.addEventListener("click", () => {
        const rows = [["sample_id", "actual", `baseline_V${baseline.number}_prediction`,
          ...versions.flatMap((version) => [`V${version.number}_prediction`, `V${version.number}_method`, `V${version.number}_cosine_with_baseline`])]];
        result.samples.forEach((sample, index) => rows.push([sample.sample_id, sample.actual, sample.predictions[baselineIndex],
          ...versions.flatMap((version, position) => [sample.predictions[position], version.image_explanations.method,
            result.comparisons[position].similarities[index] ?? ""])]));
        const csvCell = (value) => {
          const raw = String(value ?? "");
          const safe = /^[=+@-]/.test(raw.trimStart()) && !/^-?\d+(\.\d+)?$/.test(raw) ? `'${raw}` : raw;
          return `"${safe.replaceAll('"', '""')}"`;
        };
        const csv = rows.map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
        const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
        const link = node("a");
        link.href = url;
        link.download = `project-${result.project.id.slice(0, 8)}-image-explanation-audit.csv`;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      body.append(exportButton);
      const list = node("div", "project-image-audit-samples");
      const entries = result.samples.map((sample, index) => ({ sample, index, similarity: comparison.similarities[index] }));
      const filtered = entries.filter(({ sample, similarity }) => {
        const same = sample.predictions[baselineIndex] === sample.predictions[targetIndex];
        return filterSelect.value === "all" || (filterSelect.value === "same" && same) ||
          (filterSelect.value === "changed" && !same) || (filterSelect.value === "comparable" && similarity != null);
      }).sort((a, b) => (a.similarity ?? Infinity) - (b.similarity ?? Infinity));
      body.append(node("p", "table-note", `Showing ${Math.min(visibleCount, filtered.length)} of ${filtered.length} audited images in a grid. Select an image to inspect both heatmaps.`));
      if (!filtered.length) list.append(node("p", "table-note", "No fixed samples match this filter."));
      filtered.slice(0, visibleCount).forEach(({ sample, index, similarity }) => {
        const detail = node("details", "project-image-audit-sample");
        const heading = node("summary", "project-image-audit-summary-row");
        if (result.has_images) {
          const thumbnail = node("img", "project-image-audit-thumbnail");
          thumbnail.src = `/api/projects/${encodeURIComponent(result.project.id)}/image?${new URLSearchParams({ sample_id: sample.sample_id })}`;
          thumbnail.alt = "";
          thumbnail.loading = "lazy";
          heading.append(thumbnail);
        }
        const label = node("span", "project-image-audit-label");
        label.append(node("strong", "", sample.sample_id),
          node("small", "", `Actual ${sample.actual} · V${baseline.number} ${sample.predictions[baselineIndex]} → V${target.number} ${sample.predictions[targetIndex]}`),
          node("small", "", `Map cosine ${similarity == null ? "—" : similarity.toFixed(3)}`));
        heading.append(label);
        detail.append(heading);
        const content = node("div", "project-image-audit-images");
        if (result.has_images) {
          const image = node("img", "project-sample-image");
          image.src = `/api/projects/${encodeURIComponent(result.project.id)}/image?${new URLSearchParams({ sample_id: sample.sample_id })}`;
          image.alt = `Original image for ${sample.sample_id}`;
          image.loading = "lazy";
          const original = node("figure", "project-image-original");
          original.append(image, node("figcaption", "", "Original image"));
          content.append(original);
        }
        content.append(
          drawMap(`V${baseline.number} · ${baselineMaps.label}`, (baselineMaps.display_maps || baselineMaps.maps)[index], baselineMaps.method),
          drawMap(`V${target.number} · ${targetMaps.label}`, (targetMaps.display_maps || targetMaps.maps)[index], targetMaps.method),
        );
        detail.append(content);
        list.append(detail);
      });
      body.append(list);
      if (filtered.length > visibleCount) {
        const more = node("button", "secondary-action", `Show ${Math.min(18, filtered.length - visibleCount)} more images`);
        more.type = "button";
        more.addEventListener("click", () => { visibleCount += 18; draw(); });
        body.append(more);
      }
    };
    targetSelect.addEventListener("change", () => { visibleCount = 18; draw(); });
    filterSelect.addEventListener("change", () => { visibleCount = 18; draw(); });
    draw();
  }

  function svgNode(tag, attributes = {}, value) {
    const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, entry]) => item.setAttribute(name, String(entry)));
    if (value !== undefined) item.textContent = value;
    return item;
  }

  function renderTrendLine(versions, values, { label, unit, higherIsBetter }) {
    const width = Math.max(720, versions.length * 58);
    const height = 230;
    const left = 64, right = width - 24, top = 24, bottom = height - 43;
    const minimum = Math.min(...values), maximum = Math.max(...values);
    const padding = Math.max((maximum - minimum) * .25, unit === "%" ? 2 : Math.max(maximum * .05, .01));
    const low = Math.max(0, minimum - padding);
    const high = unit === "%" ? Math.min(100, maximum + padding) : maximum + padding;
    const span = high > low ? high - low : 1;
    const x = (index) => versions.length === 1 ? (left + right) / 2 : left + (index * (right - left)) / (versions.length - 1);
    const y = (value) => bottom - ((value - low) / span) * (bottom - top);
    const format = (value) => `${value.toFixed(unit === "%" ? 1 : 3)}${unit}`;
    const wrapper = node("div", "project-line-chart");
    wrapper.append(node("h4", "", `${label} by saved version · ${higherIsBetter ? "higher" : "lower"} is better`));
    const scroll = node("div", "project-line-scroll");
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img", "aria-label": `${label} from ${versions.map((version, index) => `V${version.number} ${format(values[index])}`).join(", ")}` });
    for (let tick = 0; tick <= 4; tick++) {
      const value = low + (span * tick) / 4;
      const position = y(value);
      svg.append(svgNode("line", { x1: left, y1: position, x2: right, y2: position, class: "project-line-grid" }));
      svg.append(svgNode("text", { x: left - 9, y: position + 4, "text-anchor": "end", class: "project-line-label" }, format(value)));
    }
    const points = values.map((value, index) => `${x(index)},${y(value)}`).join(" ");
    svg.append(svgNode("polyline", { points, class: "project-line-path" }));
    versions.forEach((version, index) => {
      const circle = svgNode("circle", { cx: x(index), cy: y(values[index]), r: 6, class: index === versions.length - 1 ? "project-line-point project-line-latest" : "project-line-point" });
      circle.append(svgNode("title", {}, `V${version.number} · ${version.filename} · ${format(values[index])} · uploaded ${new Date(version.created_at).toLocaleString()}`));
      svg.append(circle);
      svg.append(svgNode("text", { x: x(index), y: height - 14, "text-anchor": "middle", class: "project-line-label" }, `V${version.number}`));
    });
    scroll.append(svg);
    wrapper.append(scroll);
    return wrapper;
  }

  function renderFileOrder(files, container, startNumber) {
    container.replaceChildren();
    files.forEach((file, index) => {
      const row = node("div", "project-history-row");
      row.append(node("strong", "", `V${index + startNumber}`), node("span", "", file.name));
      for (const [label, direction] of [["↑", -1], ["↓", 1]]) {
        const button = node("button", "secondary-action", label);
        button.type = "button";
        button.setAttribute("aria-label", `Move ${file.name} ${direction < 0 ? "earlier" : "later"}`);
        button.disabled = index + direction < 0 || index + direction >= files.length;
        button.addEventListener("click", () => {
          [files[index], files[index + direction]] = [files[index + direction], files[index]];
          renderFileOrder(files, container, startNumber);
        });
        row.append(button);
      }
      container.append(row);
    });
  }

  historyInput.addEventListener("change", () => {
    historicalFiles = Array.from(historyInput.files).sort((left, right) => left.name.localeCompare(right.name, undefined, { numeric: true }));
    renderFileOrder(historicalFiles, historyOrder, 2);
  });
  newModelInput.addEventListener("change", () => {
    newModelFiles = Array.from(newModelInput.files).sort((left, right) => left.name.localeCompare(right.name, undefined, { numeric: true }));
    renderFileOrder(newModelFiles, newModelOrder, (selected?.versions.length || 0) + 1);
  });

  function loadDecisionBadges(projectId) {
    const renderId = timeline.dataset.renderId;
    request(`/api/projects/${projectId}/decision-timeline`).then((result) => {
      if (selected?.id !== projectId || timeline.dataset.renderId !== renderId) return;
      result.versions.forEach((item) => {
        const badge = timeline.querySelector(`[data-version="${item.version}"] .project-decision-badge`);
        if (!badge) return;
        badge.hidden = !item.status;
        if (!item.status) return;
        badge.textContent = `${item.status.replaceAll("_", " ")}${item.evidence_current ? "" : " · recheck"}`;
        badge.className = `project-decision-badge ${decisionBadgeClass(item)}`;
        badge.title = `Human decision for V${item.version} against V${item.baseline_version}; ${item.evidence_current ? "recorded evidence is unchanged" : "recorded evidence changed"}`;
      });
    }).catch(() => {});
  }

  function renderProject(project) {
    decisionEvents.abort();
    decisionEvents = new AbortController();
    if (selected?.id !== project.id) {
      versionForm.reset();
      newModelFiles = [];
    }
    selected = project;
    syncMethodChoice();
    showPage("open");
    auditPanel.open = false;
    auditContent.replaceChildren();
    archivedNote.hidden = !project.archived;
    versionForm.hidden = !!project.archived;
    uploadPanel.hidden = !!project.archived;
    uploadPanel.open = false;
    renderFileOrder(newModelFiles, newModelOrder, project.versions.length + 1);
    detail.hidden = false;
    comparison.hidden = true;
    comparison.replaceChildren();
    title.textContent = project.name;
    context.textContent = `${project.task} · ${project.sample_count} fixed test samples · ${project.versions.length} saved version${project.versions.length === 1 ? "" : "s"}`;
    overviewChart.replaceChildren();
    overviewChart.append(renderTrendLine(project.versions,
      project.versions.map((version) => project.task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100),
      { label: project.task === "regression" ? "MAE" : "Accuracy", unit: project.task === "regression" ? "" : "%", higherIsBetter: project.task === "classification" }));
    overviewChart.append(node("p", "table-note", "Hover over a point to see the model name, score and upload time."));
    const versionsButton = node("button", "secondary-action", "Version details →");
    versionsButton.type = "button";
    versionsButton.addEventListener("click", () => showPage("versions"));
    overviewChart.append(versionsButton);
    previousSummary.replaceChildren();
    if (project.versions.length > 1) {
      const previous = project.versions.at(-2), latest = project.versions.at(-1);
      const regression = project.task === "regression";
      const before = regression ? previous.metrics.mae : previous.metrics.accuracy * 100;
      const after = regression ? latest.metrics.mae : latest.metrics.accuracy * 100;
      const change = after - before;
      previousSummary.append(node("h3", "", `Latest vs previous saved version · V${previous.number} → V${latest.number}`));
      for (const [version, value] of [[previous, before], [latest, after]]) {
        const row = node("div", "project-quick-result-row");
        row.append(node("span", "", `V${version.number} · ${version.filename}`));
        const track = node("span", "project-quick-track");
        const fill = node("span", "project-quick-fill");
        fill.style.width = `${regression ? Math.min(100, value / Math.max(before, after, .001) * 100) : value}%`;
        track.append(fill);
        row.append(track, node("strong", "", regression ? `MAE ${value.toFixed(3)}` : `${value.toFixed(1)}%`));
        previousSummary.append(row);
      }
      previousSummary.append(node("p", regression ? change < 0 ? "project-gain" : change > 0 ? "project-loss" : "table-note" : change > 0 ? "project-gain" : change < 0 ? "project-loss" : "table-note",
        `${change > 0 ? "+" : ""}${change.toFixed(regression ? 3 : 1)} ${regression ? "MAE (lower is better)" : "percentage points accuracy"}`));
      previousSummary.hidden = false;
    } else previousSummary.hidden = true;
    timeline.replaceChildren();
    timeline.dataset.renderId = String((Number(timeline.dataset.renderId) || 0) + 1);
    for (const version of project.versions) {
      const card = node("article", "project-version");
      card.dataset.version = String(version.number);
      if (version.number === project.versions.at(-1).number) card.classList.add("project-version-latest");
      card.append(node("strong", "project-version-number", `V${version.number}`));
      const cleaned = version.filename.replace(/^model_v\d+_?/i, "").replace(/_from_v\d+(?=\.joblib$)/i, "").replace(/\.joblib$/i, "").replaceAll("_", " ");
      const name = node("span", "project-version-name", cleaned || version.filename);
      name.title = version.filename;
      card.append(name);
      card.append(node("span", "project-version-uploaded", `Uploaded ${new Date(version.created_at).toLocaleString()}`));
      if (project.task === "classification" && project.data_kind !== "image") {
        const method = version.explanation_method;
        card.append(node("span", "project-version-method", `XAI requested: ${method === "tree_shap" ? "Tree SHAP" : method === "lime" ? "LIME" : "Auto (SHAP + LIME if supported)"}`));
      }
      const parent = version.filename.match(/_from_v(\d+)(?=\.joblib$)/i);
      if (parent) card.append(node("span", "project-version-parent", `From V${Number(parent[1])}`));
      else if (version.number === 1) card.append(node("span", "project-version-parent", "Starting point"));
      if (version.number === (project.baseline_version || 1)) card.append(node("span", "project-baseline-badge", "Saved baseline"));
      const decisionBadge = node("span", "project-decision-badge"); decisionBadge.hidden = true; card.append(decisionBadge);
      card.append(node("b", "", metric(version, project.task)));
      const info = node("details", "project-version-info");
      info.append(node("summary", "", "Details"),
        node("span", "project-version-filename", version.filename),
        node("span", "", new Date(version.created_at).toLocaleString()));
      const noteText = node("p", "project-version-note", version.note || "");
      noteText.hidden = !version.note;
      const noteEditor = node("details", "project-note-editor");
      noteEditor.append(node("summary", "", version.note ? "Edit version note" : "Add version note"));
      const noteForm = node("form", "project-note-form");
      const noteInput = node("input", "");
      noteInput.type = "text";
      noteInput.maxLength = 240;
      noteInput.value = version.note || "";
      noteInput.setAttribute("aria-label", `Note for V${version.number}`);
      noteInput.placeholder = "What changed in this version?";
      const saveNote = node("button", "secondary-action", "Save note");
      saveNote.type = "submit";
      const noteStatus = node("span", "project-note-status");
      noteStatus.setAttribute("role", "status");
      noteForm.append(noteInput, saveNote, noteStatus);
      noteForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        saveNote.disabled = true;
        noteStatus.textContent = "Saving…";
        try {
          const form = new FormData();
          form.append("version", String(version.number));
          form.append("note", noteInput.value);
          const updated = await request(`/api/projects/${project.id}/note`, { method: "POST", body: form });
          version.note = updated.versions[version.number - 1].note;
          if (selected?.id === project.id) {
            noteText.textContent = version.note;
            noteText.hidden = !version.note;
            noteEditor.firstChild.textContent = version.note ? "Edit version note" : "Add version note";
            noteStatus.textContent = "Saved";
            noteEditor.open = false;
          }
        } catch (error) { noteStatus.textContent = error.message; }
        finally { saveNote.disabled = false; }
      });
      noteEditor.append(noteForm);
      info.append(noteText, noteEditor);
      card.append(info);
      timeline.append(card);
    }
    loadDecisionBadges(project.id);
    compareButton.disabled = project.versions.length < 2;
  }

  async function refresh(preferred) {
    const { projects } = await request("/api/projects");
    refreshPortfolio().catch((error) => { portfolioList.replaceChildren(node("p", "project-loss", error.message)); });
    const wanted = preferred || picker.value;
    picker.replaceChildren(node("option", "", "Choose a project"));
    picker.firstChild.value = "";
    for (const project of projects) {
      const option = node("option", "", `${project.name} (${project.versions.length} versions${project.archived ? ", archived" : ""})`);
      option.value = project.id;
      picker.append(option);
    }
    picker.value = projects.some((project) => project.id === wanted) ? wanted : "";
    if (picker.value) renderProject(projects.find((project) => project.id === picker.value));
    else { selected = null; detail.hidden = true; }
  }

  async function loadSampleHistory(container, projectId, sampleId) {
    const requestId = String((Number(container.dataset.requestId) || 0) + 1);
    container.dataset.requestId = requestId;
    container.replaceChildren(node("p", "table-note", "Loading sample history…"));
    try {
      const result = await request(`/api/projects/${projectId}/sample?${new URLSearchParams({ sample_id: sampleId })}`);
      if (selected?.id !== projectId || container.dataset.requestId !== requestId) return;
      container.replaceChildren(node("h4", "", `Sample ${result.sample_id} · actual ${result.actual}`));
      if (result.has_image) {
        const image = node("img", "project-history-image");
        image.src = `/api/projects/${projectId}/image?${new URLSearchParams({ sample_id: sampleId })}`;
        image.alt = `Sample ${sampleId}`;
        container.append(image);
      }
      if (result.task === "regression" && result.history.length > 1) {
        container.append(renderTrendLine(result.history.map((point) => ({ number: point.version, filename: point.filename })),
          result.history.map((point) => point.absolute_error), { label: "Absolute error", unit: "", higherIsBetter: false }));
      }
      const table = node("table", "comparison-table");
      const head = node("tr");
      ["Version", "Model", "Prediction", result.task === "classification" ? "Correct?" : "Absolute error", "Change from previous"].forEach((label) => head.append(node("th", "", label)));
      table.append(head);
      result.history.forEach((point) => {
        const row = node("tr");
        const outcome = result.task === "classification" ? (point.correct ? "Correct" : "Wrong") : point.absolute_error.toFixed(4);
        const change = result.task === "classification" ? (point.change || "—") : point.error_change === undefined ? "—" : `${point.error_change > 0 ? "+" : ""}${point.error_change.toFixed(4)}`;
        row.append(node("td", "", `V${point.version}${point.version === Number(result.baseline_version) ? " · baseline" : ""}`),
          node("td", "", point.filename), node("td", "", String(point.prediction)),
          node("td", result.task === "classification" ? point.correct ? "project-gain" : "project-loss" : "", outcome),
          node("td", point.change === "improved" || point.error_change < 0 ? "project-gain" : point.change === "regressed" || point.error_change > 0 ? "project-loss" : "", change));
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      container.append(scroll);
      const reviewForm = node("form", "project-sample-review-form");
      reviewForm.append(node("h5", "", "Review this sample"));
      const statusLabel = node("label", "", "Status");
      const statusSelect = node("select");
      [["unreviewed", "Unreviewed"], ["needs_review", "Needs review"],
        ["investigating", "Investigating"], ["resolved", "Resolved"],
        ["accepted_risk", "Accepted risk"]].forEach(([value, label]) => {
          const option = node("option", "", label); option.value = value; statusSelect.append(option);
        });
      statusSelect.value = result.review?.status || "unreviewed";
      statusLabel.append(statusSelect);
      const noteLabel = node("label", "", "Note (up to 500 characters)");
      const noteInput = node("textarea"); noteInput.maxLength = 500; noteInput.rows = 3;
      noteInput.value = result.review?.note || "";
      noteLabel.append(noteInput);
      const save = node("button", "secondary-action", "Save review"); save.type = "submit";
      const message = node("span", "table-note", result.review?.updated_at ? `Last saved ${result.review.updated_at}` : "Not reviewed yet");
      message.setAttribute("role", "status");
      const freshness = node("p", result.review?.freshness === "changed" ? "project-review-stale" : "table-note",
        result.review?.freshness === "changed"
          ? `Prediction changed since review at V${result.review.reviewed_version}: ${result.review.reviewed_prediction} → ${result.review.latest_prediction}. Recheck this sample before relying on the saved decision.`
          : result.review?.freshness === "unknown" ? "Review version unknown; save again to start tracking changes."
          : result.review ? `Reviewed at V${result.review.reviewed_version}; latest prediction is unchanged.` : "");
      reviewForm.append(freshness, statusLabel, noteLabel, save, message);
      reviewForm.addEventListener("submit", async (event) => {
        event.preventDefault(); save.disabled = true; message.textContent = "Saving…";
        const form = new FormData(); form.append("sample_id", result.sample_id);
        form.append("status", statusSelect.value); form.append("note", noteInput.value);
        try {
          const saved = await request(`/api/projects/${encodeURIComponent(projectId)}/sample-review`, { method: "POST", body: form });
          message.textContent = saved.review ? `Saved · ${saved.review.updated_at}` : "Review cleared";
          freshness.textContent = saved.review ? `Reviewed at V${saved.review.reviewed_version}; latest prediction is unchanged.` : "";
          freshness.className = "table-note";
        } catch (error) { message.textContent = error.message; }
        finally { save.disabled = false; }
      });
      container.append(reviewForm);
    } catch (error) { if (container.dataset.requestId === requestId) container.replaceChildren(node("p", "project-loss", error.message)); }
  }

  function renderCohortInsights(container, project, inspectSample) {
    container.replaceChildren();
    const classification = project.task === "classification";
    container.append(node("p", "table-note", classification
      ? "Each case uses the same saved labelled sample across every version. Class gaps compare the latest model with the best saved version for that class."
      : "Each sample is compared with its own lowest absolute error across saved versions. Different samples may have different best versions; this is a diagnostic, not a deployable model score."));
    const filters = node("div", "project-sample-filters");
    const statusLabel = node("label", "", classification ? "Outcome across versions" : "Latest versus sample best");
    const statusSelect = node("select");
    (classification
      ? [["", "All samples"], ["never_correct", "Never correct"], ["lost_prior_success", "Previously correct, now wrong"], ["latest_correct", "Latest correct"]]
      : [["", "All samples"], ["behind_sample_best", "Latest behind its best"], ["latest_sample_best", "Latest is best"]]
    ).forEach(([value, label]) => { const option = node("option", "", label); option.value = value; statusSelect.append(option); });
    statusLabel.append(statusSelect);
    filters.append(statusLabel);
    const patternLabel = node("label", "", "Across-version stability");
    const patternSelect = node("select");
    [["", "All patterns"], ["unstable", "Changed direction repeatedly"], ["stable", "No reversal"]]
      .forEach(([value, label]) => { const option = node("option", "", label); option.value = value; patternSelect.append(option); });
    patternLabel.append(patternSelect);
    filters.append(patternLabel);
    let classSelect;
    if (classification) {
      const classLabel = node("label", "", "Actual class");
      classSelect = node("select");
      const all = node("option", "", "All classes"); all.value = ""; classSelect.append(all);
      for (const versionClass of project.versions[0].class_metrics) {
        const option = node("option", "", versionClass.label);
        option.value = versionClass.label;
        classSelect.append(option);
      }
      classLabel.append(classSelect);
      filters.append(classLabel);
    }
    container.append(filters);
    const download = node("a", "secondary-action project-review-download", "Download matching cases (CSV)");
    download.setAttribute("download", `project-${project.id.slice(0, 8)}-cohorts.csv`);
    const updateDownload = () => {
      const parameters = new URLSearchParams();
      if (statusSelect.value) parameters.set("status", statusSelect.value);
      if (patternSelect.value) parameters.set("pattern", patternSelect.value);
      if (classSelect?.value) parameters.set("class", classSelect.value);
      download.href = `/api/projects/${encodeURIComponent(project.id)}/cohorts.csv${parameters.size ? `?${parameters}` : ""}`;
    };
    updateDownload();
    container.append(download);
    const summary = node("div", "project-cohort-summary");
    const cases = node("div");
    container.append(summary, cases);
    const load = async (offset = 0) => {
      const requestId = String((Number(cases.dataset.requestId) || 0) + 1);
      cases.dataset.requestId = requestId;
      cases.replaceChildren(node("p", "table-note", "Loading cross-version outcomes…"));
      const parameters = new URLSearchParams({ offset: String(offset), limit: "50" });
      if (statusSelect.value) parameters.set("status", statusSelect.value);
      if (patternSelect.value) parameters.set("pattern", patternSelect.value);
      if (classSelect?.value) parameters.set("class", classSelect.value);
      try {
        const result = await request(`/api/projects/${project.id}/cohorts?${parameters}`);
        if (selected?.id !== project.id || cases.dataset.requestId !== requestId) return;
        summary.replaceChildren();
        const selectedTotal = classSelect?.value ? result.trajectory_sample_count : result.sample_count;
        const stability = node("div", "project-review-tiles");
        [["Changed direction repeatedly", result.stability.selected_unstable], ["No reversal", result.stability.selected_stable]]
          .forEach(([label, value]) => {
            const card = node("div", "project-review-tile");
            card.append(node("strong", "", String(value)), node("span", "", label)); stability.append(card);
          });
        summary.append(stability, node("p", "table-note", classification
          ? `Across ${selectedTotal} ${classSelect?.value ? "samples in this class" : "saved samples"}, a repeated change means correctness switched at least twice between consecutive versions.`
          : `Across ${selectedTotal} saved samples, a reversal means absolute error first moved one way and later the other way. Equal-error steps are ignored.`));
        const evolution = node("details", "project-cohort-evolution project-subsection");
        evolution.append(node("summary", "", `Version-by-version results${classSelect?.value ? ` for class ${classSelect.value}` : ""}`));
        evolution.append(node("p", "table-note", classification
          ? `The bars show never-correct and previously-correct-but-now-wrong samples at each saved version. ${classSelect?.value ? "Only the selected actual class is shown." : "All actual classes are shown."}`
          : "The bars show samples whose error was higher than their own best error up to that version. The reference can differ by sample."));
        const evolutionTable = node("table", "comparison-table");
        const evolutionHead = node("tr");
        (classification
          ? ["Version", "Never correct", "Lost earlier success", "Correct now", "Still wrong (share of all samples)"]
          : ["Version", "Behind best so far", "At best so far", "Mean gap", "Behind (share of all samples)"])
          .forEach((label) => evolutionHead.append(node("th", "", label)));
        evolutionTable.append(evolutionHead);
        result.trajectory.forEach((point) => {
          const row = node("tr");
          row.append(node("td", "", `V${point.version} · ${point.filename}`));
          const first = classification ? point.never_correct : point.behind_best_so_far;
          const second = classification ? point.lost_prior_success : point.at_best_so_far;
          row.append(node("td", "", String(first)), node("td", "", String(second)),
            node("td", "", classification ? String(point.correct) : point.mean_gap_to_best_so_far.toFixed(3)));
          const track = node("div", "project-cohort-bar");
          const never = node("span", "project-cohort-never");
          never.style.width = `${first / result.trajectory_sample_count * 100}%`;
          track.append(never);
          if (classification) {
            const lost = node("span", "project-cohort-lost");
            lost.style.width = `${second / result.trajectory_sample_count * 100}%`;
            track.append(lost);
          }
          track.setAttribute("role", "img");
          track.setAttribute("aria-label", `${classification ? "Still wrong" : "Behind best so far"}: ${classification ? first + second : first} of ${result.trajectory_sample_count}`);
          const barCell = node("td"); barCell.append(track); row.append(barCell);
          evolutionTable.append(row);
        });
        const evolutionScroll = node("div", "table-scroll"); evolutionScroll.append(evolutionTable); evolution.append(evolutionScroll);
        summary.append(evolution);
        if (classification) {
          const cards = node("div", "project-review-tiles");
          [["Never correct", result.counts.never_correct], ["Lost prior success", result.counts.lost_prior_success], ["Latest correct", result.counts.latest_correct]].forEach(([label, value]) => {
            const card = node("div", "project-review-tile"); card.append(node("strong", "", String(value)), node("span", "", label)); cards.append(card);
          });
          summary.append(cards, node("p", "table-note", "Outcome counts cover the full fixed dataset. Stability counts follow the actual-class filter. Outcome and stability filters change only the case list."));
          const classTable = node("table", "comparison-table");
          const head = node("tr");
          ["Actual class", "Samples", "Best version", "Best accuracy", "Latest accuracy", "Gap", "Never correct", "Lost prior success"].forEach((label) => head.append(node("th", "", label)));
          classTable.append(head);
          result.classes.forEach((item) => {
            const row = node("tr");
            const button = node("button", "project-sample-link", item.label); button.type = "button";
            button.addEventListener("click", () => { classSelect.value = item.label; updateDownload(); load(); });
            const cell = node("td"); cell.append(button); row.append(cell);
            [item.count, `V${item.best_version}`, `${(item.best_accuracy * 100).toFixed(1)}%`, `${(item.latest_accuracy * 100).toFixed(1)}%`, `${(item.gap_to_best * 100).toFixed(1)} pp`, item.never_correct, item.lost_prior_success].forEach((value) => row.append(node("td", "", String(value))));
            classTable.append(row);
          });
          const scroll = node("div", "table-scroll"); scroll.append(classTable);
          const breakdown = node("details", "project-subsection");
          breakdown.append(node("summary", "", `Class breakdown (${result.classes.length} classes)`), scroll);
          summary.append(breakdown);
        } else {
          summary.append(node("p", "table-note", `${result.counts.behind_sample_best} of ${result.sample_count} samples have higher absolute error in the latest version than in their own best saved version. Mean per-sample gap: ${result.mean_gap_to_sample_best.toFixed(3)}. This is descriptive and does not compare against one single deployable model.`));
        }
        cases.replaceChildren(node("p", "table-note", `Showing ${result.cases.length ? result.offset + 1 : 0}–${result.offset + result.cases.length} of ${result.total} matching samples.`));
        if (!result.cases.length) {
          cases.append(node("p", "table-note", result.total ? "No cases on this page." : "No saved samples match these filters. Choose another outcome or class."));
          return;
        }
        const table = node("table", "comparison-table");
        const head = node("tr");
        [...(result.has_images ? ["Image"] : []), "Sample", "Actual", "Latest prediction",
          ...(classification ? ["Outcome", "Correct versions"] : ["Best version", "Best absolute error", "Latest absolute error", "Gap"]),
          classification ? "Correctness switches" : "Error reversals", "Version path", "History"].forEach((label) => head.append(node("th", "", label)));
        table.append(head);
        result.cases.forEach((item) => {
          const row = node("tr");
          if (result.has_images) {
            const cell = node("td");
            if (item.has_image) { const image = node("img", "project-sample-image"); image.src = `/api/projects/${project.id}/image?${new URLSearchParams({ sample_id: item.sample_id })}`; image.alt = `Sample ${item.sample_id}`; image.loading = "lazy"; cell.append(image); }
            else cell.textContent = "—";
            row.append(cell);
          }
          [item.sample_id, item.actual, item.latest_prediction].forEach((value) => row.append(node("td", "", String(value))));
          if (classification) {
            const label = { never_correct: "Never correct", lost_prior_success: "Previously correct, now wrong", latest_correct: "Latest correct" }[item.status];
            row.append(node("td", item.status === "latest_correct" ? "project-gain" : "project-loss", label),
              node("td", "", item.correct_versions.map((number) => `V${number}`).join(", ") || "—"));
          } else {
            [item.best_version === result.latest_version ? `V${item.best_version} (latest)` : `V${item.best_version}`,
              item.best_error.toFixed(3), item.latest_error.toFixed(3), item.gap_to_sample_best.toFixed(3)]
              .forEach((value) => row.append(node("td", "", value)));
          }
          row.append(node("td", item.direction_changes ? "project-loss" : "", String(item.direction_changes)));
          const path = node("div", "project-cohort-path");
          if (classification) {
            item.version_outcomes.forEach((correct, index) => {
              const marker = node("span", correct ? "project-cohort-right" : "project-cohort-wrong", `V${index + 1}`);
              marker.title = `V${index + 1}: ${correct ? "correct" : "wrong"}`;
              path.append(marker);
            });
          } else {
            item.version_errors.forEach((error, index) => {
              const marker = node("span", "project-cohort-error", `V${index + 1}: ${error.toFixed(2)}`);
              marker.title = `V${index + 1} absolute error: ${error.toFixed(4)}`;
              path.append(marker);
            });
          }
          const pathCell = node("td"); pathCell.append(path); row.append(pathCell);
          const action = node("button", "secondary-action", "View history"); action.type = "button";
          action.addEventListener("click", () => inspectSample(item.sample_id));
          const cell = node("td"); cell.append(action); row.append(cell); table.append(row);
        });
        const scroll = node("div", "table-scroll"); scroll.append(table);
        const casesPanel = node("details", "project-subsection");
        casesPanel.append(node("summary", "", `Matching samples (${result.total})`), scroll);
        casesPanel.open = false;
        cases.append(casesPanel);
        if (result.offset > 0 || result.has_more) {
          const pages = node("div", "project-sample-pages");
          const previous = node("button", "secondary-action", "Previous 50"); previous.type = "button"; previous.disabled = result.offset === 0;
          previous.addEventListener("click", () => load(Math.max(0, result.offset - result.limit)));
          const next = node("button", "secondary-action", "Next 50"); next.type = "button"; next.disabled = !result.has_more;
          next.addEventListener("click", () => load(result.offset + result.limit));
          pages.append(previous, next); cases.append(pages);
        }
      } catch (error) { if (cases.dataset.requestId === requestId) cases.replaceChildren(node("p", "project-loss", error.message)); }
    };
    statusSelect.addEventListener("change", () => { updateDownload(); load(); });
    patternSelect.addEventListener("change", () => { updateDownload(); load(); });
    classSelect?.addEventListener("change", () => { updateDownload(); load(); });
    load();
  }

  function renderReviewQueue(container, queue, project, inspectSample) {
    container.replaceChildren();
    if (!queue) {
      container.append(node("p", "table-note", "Add a later classification version to inspect review cases."));
      return;
    }
    container.append(node("p", "table-note", `Saved baseline V${queue.baseline_version} → latest V${queue.target_version}; all counts use the same ${project.sample_count} labelled samples. This is a descriptive review queue.`));
    const tiles = node("div", "project-review-tiles");
    [
      ["New errors", queue.counts.regressed, "Baseline correct, latest wrong", "project-loss"],
      ["Returned errors", queue.counts.relapsed, "Wrong at baseline and latest, correct in between", "project-loss"],
      ["Always wrong", queue.counts.persistent_wrong, "Every saved version wrong", "project-loss"],
      ["Fixed errors", queue.counts.improved, "Baseline wrong, latest correct", "project-gain"],
    ].forEach(([label, value, explanation, tone]) => {
      const tile = node("div", "project-review-tile");
      tile.append(node("strong", tone, String(value)), node("span", "", label), node("small", "", explanation));
      tiles.append(tile);
    });
    container.append(tiles);
    const classRows = queue.classes.filter((item) => item.regressed || item.latest_wrong).slice(0, 10);
    if (classRows.length) {
      container.append(node("h5", "", "Classes to check first"));
      const classTable = node("table", "comparison-table");
      const head = node("tr");
      ["Actual class", "New errors", "Latest errors", "Fixed errors", "Samples"].forEach((label) => head.append(node("th", "", label)));
      classTable.append(head);
      classRows.forEach((item) => {
        const row = node("tr");
        [item.label, item.regressed, item.latest_wrong, item.improved, item.total].forEach((value) => row.append(node("td", "", String(value))));
        classTable.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(classTable);
      container.append(scroll);
    }
    const controls = node("div", "project-sample-filters");
    const categoryLabel = node("label", "", "Review reason");
    const categorySelect = node("select");
    [["", "All reasons"], ["regressed", "New error"], ["relapsed", "Returned error"], ["persistent_wrong", "Always wrong"], ["improved", "Fixed error"]].forEach(([value, label]) => {
      const option = node("option", "", label); option.value = value; categorySelect.append(option);
    });
    categoryLabel.append(categorySelect);
    const classLabel = node("label", "", "Actual class");
    const classSelect = node("select");
    const allClasses = node("option", "", "All classes"); allClasses.value = ""; classSelect.append(allClasses);
    queue.classes.forEach((item) => { const option = node("option", "", item.label); option.value = item.label; classSelect.append(option); });
    classLabel.append(classSelect);
    controls.append(categoryLabel, classLabel);
    container.append(controls);
    const casesBody = node("div");
    container.append(casesBody);
    const download = node("a", "secondary-action project-review-download", "Download matching review cases (CSV)");
    const updateDownload = () => {
      const parameters = new URLSearchParams();
      if (categorySelect.value) parameters.set("category", categorySelect.value);
      if (classSelect.value) parameters.set("class", classSelect.value);
      download.href = `/api/projects/${encodeURIComponent(project.id)}/review.csv${parameters.size ? `?${parameters}` : ""}`;
    };
    updateDownload();
    download.setAttribute("download", `project-${project.id.slice(0, 8)}-review.csv`);
    container.append(download);
    const loadCases = async (offset = 0) => {
      const requestId = String((Number(casesBody.dataset.requestId) || 0) + 1);
      casesBody.dataset.requestId = requestId;
      casesBody.replaceChildren(node("p", "table-note", "Loading review cases…"));
      const parameters = new URLSearchParams({ offset: String(offset), limit: "50" });
      if (categorySelect.value) parameters.set("category", categorySelect.value);
      if (classSelect.value) parameters.set("class", classSelect.value);
      try {
        const result = await request(`/api/projects/${project.id}/review?${parameters}`);
        if (selected?.id !== project.id || casesBody.dataset.requestId !== requestId) return;
        casesBody.replaceChildren(node("p", "table-note", `Showing ${result.cases.length ? result.offset + 1 : 0}–${result.offset + result.cases.length} of ${result.total} matching cases.`));
        if (!result.cases.length) return;
        const table = node("table", "comparison-table");
        const head = node("tr");
        [...(result.has_images ? ["Image"] : []), "Review reason", "Sample", "Actual", `V${queue.baseline_version} prediction`, `V${queue.target_version} prediction`, "Earlier correct versions", "History"].forEach((label) => head.append(node("th", "", label)));
        table.append(head);
        result.cases.forEach((item) => {
          const row = node("tr");
          if (result.has_images) {
            const cell = node("td");
            if (item.has_image) {
              const image = node("img", "project-sample-image");
              image.src = `/api/projects/${project.id}/image?${new URLSearchParams({ sample_id: item.sample_id })}`;
              image.alt = `Sample ${item.sample_id}`; image.loading = "lazy"; cell.append(image);
            } else cell.textContent = "—";
            row.append(cell);
          }
          const reason = { regressed: "New error", relapsed: "Returned error", persistent_wrong: "Always wrong", improved: "Fixed error" }[item.category];
          [reason, item.sample_id, item.actual, item.baseline_prediction, item.latest_prediction, item.earlier_correct_versions.map((number) => `V${number}`).join(", ") || "—"].forEach((value) => row.append(node("td", "", String(value))));
          const inspect = node("button", "secondary-action", "View history");
          inspect.type = "button";
          inspect.addEventListener("click", () => inspectSample(item.sample_id));
          const actionCell = node("td"); actionCell.append(inspect); row.append(actionCell);
          table.append(row);
        });
        const scroll = node("div", "table-scroll");
        scroll.append(table);
        casesBody.append(scroll);
        if (result.offset > 0 || result.has_more) {
          const pages = node("div", "project-sample-pages");
          const previous = node("button", "secondary-action", "Previous 50"); previous.type = "button"; previous.disabled = result.offset === 0;
          previous.addEventListener("click", () => loadCases(Math.max(0, result.offset - result.limit)));
          const next = node("button", "secondary-action", "Next 50"); next.type = "button"; next.disabled = !result.has_more;
          next.addEventListener("click", () => loadCases(result.offset + result.limit));
          pages.append(previous, next); casesBody.append(pages);
        }
      } catch (error) { if (casesBody.dataset.requestId === requestId) casesBody.replaceChildren(node("p", "project-loss", error.message)); }
    };
    categorySelect.addEventListener("change", () => { updateDownload(); loadCases(); });
    classSelect.addEventListener("change", () => { updateDownload(); loadCases(); });
    loadCases();
  }

  function renderHistoryFrontier(container, project, inspectSample) {
    const classification = project.task === "classification";
    const labels = classification
      ? { latest_correct: "Latest correct", latest_wrong: "Latest wrong" }
      : { new_best: "New personal best", new_worst: "New personal worst", within_history: "Within earlier error range" };
    container.replaceChildren(node("p", "table-note", classification
      ? `Latest V${project.versions.length} is checked against the same saved test samples. Filter by whether its prediction is correct; the full earlier history remains available from View history.`
      : "The latest absolute error is compared with the best and worst earlier error for each sample. A tie stays within the earlier range."));
    const filters = node("div", "project-sample-filters");
    const categoryLabel = node("label", "", "Latest outcome");
    const categorySelect = node("select");
    [["", "All outcomes"], ...Object.entries(labels)].forEach(([value, label]) => {
      const option = node("option", "", label); option.value = value; categorySelect.append(option);
    });
    categoryLabel.append(categorySelect); filters.append(categoryLabel);
    let classSelect;
    if (classification) {
      const classLabel = node("label", "", "Actual class");
      classSelect = node("select");
      const all = node("option", "", "All classes"); all.value = ""; classSelect.append(all);
      for (const item of project.versions[0].class_metrics) {
        const option = node("option", "", item.label); option.value = item.label; classSelect.append(option);
      }
      classLabel.append(classSelect); filters.append(classLabel);
    }
    const download = node("a", "secondary-action project-review-download", "Download matching samples (CSV)");
    download.setAttribute("download", `project-${project.id.slice(0, 8)}-frontier.csv`);
    const updateDownload = () => {
      const query = new URLSearchParams();
      if (categorySelect.value) query.set("category", categorySelect.value);
      if (classSelect?.value) query.set("class", classSelect.value);
      download.href = `/api/projects/${encodeURIComponent(project.id)}/frontier.csv${query.size ? `?${query}` : ""}`;
    };
    updateDownload();
    container.append(filters, download);
    const summary = node("div", "project-frontier-summary");
    const cases = node("div", "project-frontier-cases");
    container.append(summary, cases);
    const load = async (offset = 0) => {
      const requestId = String((Number(cases.dataset.requestId) || 0) + 1);
      cases.dataset.requestId = requestId;
      cases.replaceChildren(node("p", "table-note", "Loading saved sample outcomes…"));
      const query = new URLSearchParams({ offset: String(offset), limit: "50" });
      if (categorySelect.value) query.set("category", categorySelect.value);
      if (classSelect?.value) query.set("class", classSelect.value);
      try {
        const result = await request(`/api/projects/${encodeURIComponent(project.id)}/frontier?${query}`);
        if (selected?.id !== project.id || cases.dataset.requestId !== requestId) return;
        summary.replaceChildren();
        const tiles = node("div", "project-frontier-tiles");
        const displayCounts = classification
          ? { latest_correct: result.counts.newly_solved + result.counts.latest_correct_mixed + result.counts.always_correct,
              latest_wrong: result.counts.newly_broken + result.counts.latest_wrong_mixed + result.counts.never_correct }
          : result.counts;
        for (const [key, label] of Object.entries(labels)) {
          const tile = node("div", `project-frontier-tile ${key === "latest_correct" || key === "new_best" ? "project-frontier-gain" : key === "latest_wrong" || key === "new_worst" ? "project-frontier-loss" : ""}`);
          tile.append(node("strong", "", String(displayCounts[key])), node("span", "", label));
          tiles.append(tile);
        }
        summary.append(tiles);
        if (classification) {
          const table = node("table", "comparison-table project-frontier-class-table");
          const header = node("tr");
          ["Actual class", "Samples", "Latest correct", "Latest wrong"].forEach((name) => header.append(node("th", "", name)));
          table.append(header);
          for (const item of result.classes) {
            const row = node("tr");
            const latestCorrect = item.newly_solved + item.latest_correct_mixed + item.always_correct;
            const latestWrong = item.samples - latestCorrect;
            [item.label, item.samples, latestCorrect, latestWrong]
              .forEach((value) => row.append(node("td", "", String(value))));
            table.append(row);
          }
          const scroll = node("div", "table-scroll"); scroll.append(table);
          const classDetails = node("details", "project-subsection");
          classDetails.append(node("summary", "", `Outcomes by actual class (${result.classes.length})`), scroll);
          summary.append(classDetails);
        }
        cases.replaceChildren(node("p", "table-note", `${result.total} matching samples · showing ${result.offset + 1}–${result.offset + result.cases.length} of ${result.sample_count} saved samples.`));
        if (result.total === 0) { cases.replaceChildren(node("p", "table-note", "No samples match these filters.")); return; }
        const table = node("table", "comparison-table project-frontier-case-table");
        const header = node("tr");
        ["Image", "Sample", "Actual", `V${result.latest_version} prediction`, "Outcome",
          ...(classification ? [] : ["Earlier best / worst error"]), "View"].forEach((label) => header.append(node("th", "", label)));
        table.append(header);
        for (const item of result.cases) {
          const row = node("tr");
          const imageCell = node("td");
          if (item.has_image) {
            const image = node("img", "project-history-image");
            image.src = `/api/projects/${encodeURIComponent(project.id)}/image?${new URLSearchParams({ sample_id: item.sample_id })}`;
            image.alt = `Sample ${item.sample_id}`; image.loading = "lazy"; imageCell.append(image);
          } else imageCell.textContent = "—";
          row.append(imageCell, node("td", "", String(item.sample_id)), node("td", "", String(item.actual)),
            node("td", "", String(item.latest_prediction)), node("td", "", classification
              ? item.latest_correct ? "Correct" : "Wrong" : labels[item.category]));
          if (!classification) row.append(node("td", "", `${item.prior_best_error.toFixed(3)} / ${item.prior_worst_error.toFixed(3)}; latest ${item.latest_error.toFixed(3)}`));
          const action = node("td");
          const button = node("button", "secondary-action", "View history"); button.type = "button";
          button.addEventListener("click", () => inspectSample(item.sample_id));
          action.append(button); row.append(action); table.append(row);
        }
        const scroll = node("div", "table-scroll"); scroll.append(table);
        const caseDetails = node("details", "project-subsection");
        caseDetails.append(node("summary", "", `View matching samples (${result.total})`), scroll);
        cases.append(caseDetails);
        if (result.offset > 0 || result.has_more) {
          const pages = node("div", "project-sample-pages");
          const previous = node("button", "secondary-action", "Previous 50"); previous.type = "button"; previous.disabled = result.offset === 0;
          previous.addEventListener("click", () => load(Math.max(0, result.offset - result.limit)));
          const next = node("button", "secondary-action", "Next 50"); next.type = "button"; next.disabled = !result.has_more;
          next.addEventListener("click", () => load(result.offset + result.limit));
          pages.append(previous, next); caseDetails.append(pages);
        }
      } catch (error) {
        if (cases.dataset.requestId === requestId) cases.replaceChildren(node("p", "project-loss", error.message));
      }
    };
    categorySelect.addEventListener("change", () => { updateDownload(); load(); });
    classSelect?.addEventListener("change", () => { updateDownload(); load(); });
    load();
  }

  function renderVersionMatrix(container, project, inspectSavedPair) {
    const classification = project.task === "classification";
    const total = project.versions.length;
    const windowStarts = [...new Set([
      ...Array.from({ length: Math.ceil(total / 20) }, (_, index) => index * 20 + 1).filter((start) => start < total),
      Math.max(1, total - 19),
    ])].sort((a, b) => a - b);
    container.replaceChildren(node("p", "table-note", classification
      ? "Every cell compares an earlier saved version (row) with a later one (column) on the same labelled samples. Click a cell for the exact changed cases."
      : "Every cell compares an earlier saved version (row) with a later one (column) on the same labelled samples. Click a cell for the exact error changes."));
    const controls = node("div", "project-matrix-controls");
    const windowLabel = node("label", "", "Version window");
    const windowSelect = node("select");
    windowStarts.forEach((start) => {
      const last = Math.min(total, start + 19);
      const option = node("option", "", `V${start}–V${last}`);
      option.value = String(start);
      windowSelect.append(option);
    });
    windowSelect.value = String(Math.max(1, total - 19));
    windowLabel.append(windowSelect);
    const metricLabel = node("label", "", "Cell measure");
    const metricSelect = node("select");
    (classification
      ? [["disagreement", "Prediction disagreement"], ["metric_change", "Accuracy change"]]
      : [["disagreement", "Mean prediction gap"], ["metric_change", "MAE change"]]
    ).forEach(([value, label]) => { const option = node("option", "", label); option.value = value; metricSelect.append(option); });
    metricLabel.append(metricSelect);
    const downloadPairs = node("a", "secondary-action", "Download pair matrix CSV");
    downloadPairs.setAttribute("download", `project-${project.id.slice(0, 8)}-matrix.csv`);
    const downloadClasses = classification ? node("a", "secondary-action", "Download class accuracy CSV") : null;
    downloadClasses?.setAttribute("download", `project-${project.id.slice(0, 8)}-class-matrix.csv`);
    const updateLinks = () => {
      const query = new URLSearchParams({ start: windowSelect.value });
      downloadPairs.href = `/api/projects/${encodeURIComponent(project.id)}/matrix.csv?${query}`;
      if (downloadClasses) downloadClasses.href = `/api/projects/${encodeURIComponent(project.id)}/class-matrix.csv?${query}`;
    };
    updateLinks();
    controls.append(windowLabel, metricLabel, downloadPairs);
    if (downloadClasses) controls.append(downloadClasses);
    container.append(controls);
    const body = node("div", "project-matrix-body"); container.append(body);
    let current = null;
    const paint = () => {
      if (!current) return;
      body.replaceChildren();
      const versions = current.versions;
      const pairs = new Map(current.pairs.map((pair) => [`${pair.earlier}-${pair.later}`, pair]));
      const changeMode = metricSelect.value === "metric_change";
      const heading = node("h4", "", changeMode
        ? classification ? "Accuracy change, percentage points" : "MAE change; lower is better"
        : classification ? "Prediction disagreement, percent" : "Mean absolute prediction gap");
      body.append(heading);
      body.append(node("p", "table-note", changeMode
        ? "Green means the later version improved; orange means it worsened. These are descriptive differences, not significance tests."
        : "A larger value means the models made more different predictions. It does not by itself indicate which model is better."));
      const table = node("table", "comparison-table project-version-matrix");
      const header = node("tr");
      const corner = node("th", "", "Earlier ↓ / Later →"); corner.scope = "col"; header.append(corner);
      versions.forEach((version) => {
        const cell = node("th", "", `V${version.number}`); cell.scope = "col";
        cell.title = version.filename; header.append(cell);
      });
      table.append(header);
      versions.forEach((rowVersion) => {
        const row = node("tr");
        const rowTitle = node("th", "", `V${rowVersion.number}`); rowTitle.scope = "row"; rowTitle.title = rowVersion.filename;
        row.append(rowTitle);
        versions.forEach((columnVersion) => {
          const cell = node("td");
          const pair = pairs.get(`${rowVersion.number}-${columnVersion.number}`);
          if (!pair) { cell.textContent = rowVersion.number === columnVersion.number ? "—" : ""; row.append(cell); return; }
          const value = changeMode
            ? classification ? pair.accuracy_change * 100 : pair.mae_change
            : classification ? pair.disagreement_count / pair.sample_count * 100 : pair.mean_prediction_gap;
          const display = changeMode
            ? `${value > 0 ? "+" : ""}${value.toFixed(classification ? 1 : 3)}${classification ? " pp" : ""}`
            : `${value.toFixed(classification ? 1 : 3)}${classification ? "%" : ""}`;
          const favorable = changeMode && (classification ? value > 1e-12 : value < -1e-12);
          const unfavorable = changeMode && (classification ? value < -1e-12 : value > 1e-12);
          cell.className = favorable ? "project-heat-gain" : unfavorable ? "project-heat-loss" : "";
          if (!changeMode) {
            const intensity = classification ? value / 100 : value / Math.max(
              ...current.pairs.map((item) => item.mean_prediction_gap), 1e-12);
            cell.style.backgroundColor = `rgba(27, 111, 141, ${Math.min(0.38, 0.04 + intensity * 0.34)})`;
          }
          const action = node("button", "project-matrix-cell", display); action.type = "button";
          action.title = `V${pair.earlier} ${pair.earlier_filename} → V${pair.later} ${pair.later_filename}; ${classification
            ? `${pair.disagreement_count} different predictions, ${pair.improved} fixed, ${pair.regressed} newly wrong`
            : `${pair.improved} lower-error and ${pair.regressed} higher-error samples`}. Open exact cases.`;
          action.addEventListener("click", () => inspectSavedPair(pair.earlier, pair.later, action));
          cell.append(action); row.append(cell);
        });
        table.append(row);
      });
      const scroll = node("div", "table-scroll"); scroll.append(table); body.append(scroll);
      const largest = [...current.pairs].sort((a, b) => (classification
        ? b.disagreement_count - a.disagreement_count
        : b.mean_prediction_gap - a.mean_prediction_gap) || a.earlier - b.earlier).slice(0, 8);
      body.append(node("h4", "", "Pairs with the largest prediction changes"));
      const pairTable = node("table", "comparison-table project-matrix-summary");
      const pairHead = node("tr");
      ["Version pair", classification ? "Disagreement" : "Mean prediction gap",
        classification ? "Accuracy change" : "MAE change", "Improved samples", "Worsened samples", "Detail"]
        .forEach((label) => pairHead.append(node("th", "", label)));
      pairTable.append(pairHead);
      largest.forEach((pair) => {
        const row = node("tr");
        const change = classification ? pair.accuracy_change * 100 : pair.mae_change;
        [ `V${pair.earlier} → V${pair.later}`,
          classification ? `${((1 - pair.agreement_rate) * 100).toFixed(1)}%` : pair.mean_prediction_gap.toFixed(3),
          `${change > 0 ? "+" : ""}${change.toFixed(classification ? 1 : 3)}${classification ? " pp" : ""}`,
          pair.improved, pair.regressed ].forEach((value) => row.append(node("td", "", String(value))));
        const action = node("button", "secondary-action", "Inspect pair"); action.type = "button";
        action.addEventListener("click", () => inspectSavedPair(pair.earlier, pair.later, action));
        const actionCell = node("td"); actionCell.append(action); row.append(actionCell); pairTable.append(row);
      });
      const pairScroll = node("div", "table-scroll"); pairScroll.append(pairTable); body.append(pairScroll);
      if (classification) {
        body.append(node("h4", "", "Accuracy by actual class and version"));
        body.append(node("p", "table-note", "Each column uses the same saved samples. Darker green means higher accuracy within that class."));
        const classTable = node("table", "comparison-table project-matrix-classes");
        const classHead = node("tr");
        ["Actual class", "Samples", ...versions.map((version) => `V${version.number}`)].forEach((label) => classHead.append(node("th", "", label)));
        classTable.append(classHead);
        versions[0].class_metrics.forEach((classInfo) => {
          const row = node("tr");
          row.append(node("th", "", classInfo.label), node("td", "", String(classInfo.count)));
          versions.forEach((version) => {
            const item = version.class_metrics.find((entry) => entry.label === classInfo.label);
            const value = item?.accuracy ?? 0;
            const cell = node("td", "", `${(value * 100).toFixed(1)}%`);
            cell.style.backgroundColor = `rgba(36, 133, 103, ${Math.max(0.04, value * 0.32)})`;
            cell.title = `V${version.number} · ${version.filename}: ${classInfo.label} accuracy ${(value * 100).toFixed(1)}%`;
            row.append(cell);
          });
          classTable.append(row);
        });
        const classScroll = node("div", "table-scroll"); classScroll.append(classTable); body.append(classScroll);
      }
    };
    const load = async () => {
      const requestId = String((Number(body.dataset.requestId) || 0) + 1);
      body.dataset.requestId = requestId;
      body.replaceChildren(node("p", "table-note", "Loading saved version comparisons…"));
      try {
        const result = await request(`/api/projects/${encodeURIComponent(project.id)}/matrix?${new URLSearchParams({ start: windowSelect.value })}`);
        if (selected?.id !== project.id || body.dataset.requestId !== requestId) return;
        current = result;
        paint();
      } catch (error) {
        if (body.dataset.requestId === requestId) body.replaceChildren(node("p", "project-loss", error.message));
      }
    };
    windowSelect.addEventListener("change", () => { updateLinks(); load(); });
    metricSelect.addEventListener("change", paint);
    load();
  }

  function renderPredictionConsensus(container, project, inspectSample) {
    const classification = project.task === "classification";
    const labels = classification
      ? { unanimous_correct: "All versions correct", unanimous_wrong: "All versions same wrong answer",
        plurality_correct: "Most common answer correct", plurality_wrong: "Most common answer wrong",
        tied_vote: "Top answers tied" }
      : { latest_new_high: "Latest prediction above all earlier versions",
        latest_new_low: "Latest prediction below all earlier versions",
        within_prior_range: "Latest prediction within earlier range" };
    container.replaceChildren(node("p", "table-note", classification
      ? "Count each saved version's prediction for the same sample. A unique most common answer is shown; a tied vote has no single answer. This describes agreement, not whether a model is reliable."
      : "Compare each sample's numeric predictions across saved versions. A wide spread shows model disagreement in the target's units, not necessarily a large prediction error."));
    const filters = node("div", "project-sample-filters");
    const statusLabel = node("label", "", classification ? "Version votes" : "Latest prediction");
    const statusSelect = node("select");
    [["", "All outcomes"], ...Object.entries(labels)].forEach(([value, label]) => {
      const option = node("option", "", label); option.value = value; statusSelect.append(option);
    });
    statusLabel.append(statusSelect); filters.append(statusLabel);
    let classSelect;
    let differsSelect;
    if (classification) {
      const classLabel = node("label", "", "Actual class");
      classSelect = node("select");
      const all = node("option", "", "All classes"); all.value = ""; classSelect.append(all);
      project.versions[0].class_metrics.forEach((item) => {
        const option = node("option", "", item.label); option.value = item.label; classSelect.append(option);
      });
      classLabel.append(classSelect); filters.append(classLabel);
      const differsLabel = node("label", "", "Newest version");
      differsSelect = node("select");
      [["0", "All samples"], ["1", "Differs from most common answer"]].forEach(([value, label]) => {
        const option = node("option", "", label); option.value = value; differsSelect.append(option);
      });
      differsLabel.append(differsSelect); filters.append(differsLabel);
    }
    container.append(filters);
    const download = node("a", "secondary-action project-review-download", "Download matching samples (CSV)");
    download.setAttribute("download", `project-${project.id.slice(0, 8)}-consensus.csv`);
    const query = (offset) => {
      const params = new URLSearchParams();
      if (statusSelect.value) params.set("status", statusSelect.value);
      if (classSelect?.value) params.set("class", classSelect.value);
      if (differsSelect?.value === "1") params.set("latest_differs", "1");
      if (offset !== undefined) { params.set("offset", String(offset)); params.set("limit", "50"); }
      return params.toString();
    };
    const updateDownload = () => { const params = query(); download.href = `/api/projects/${encodeURIComponent(project.id)}/consensus.csv${params ? `?${params}` : ""}`; };
    updateDownload(); container.append(download);
    const summary = node("div", "project-consensus-summary");
    const cases = node("div", "project-consensus-cases");
    container.append(summary, cases);
    const load = async (offset = 0) => {
      const requestId = String((Number(cases.dataset.requestId) || 0) + 1);
      cases.dataset.requestId = requestId;
      cases.replaceChildren(node("p", "table-note", "Loading saved version votes…"));
      try {
        const result = await request(`/api/projects/${encodeURIComponent(project.id)}/consensus?${query(offset)}`);
        if (selected?.id !== project.id || cases.dataset.requestId !== requestId) return;
        summary.replaceChildren();
        summary.append(node("h4", "", `All ${result.sample_count} saved samples`));
        const tiles = node("div", "project-consensus-tiles");
        Object.entries(labels).forEach(([key, label]) => {
          const tile = node("div", `project-frontier-tile ${key === "unanimous_correct" ? "project-frontier-gain" : key === "unanimous_wrong" || key === "plurality_wrong" ? "project-frontier-loss" : ""}`);
          tile.append(node("strong", "", String(result.counts[key])), node("span", "", label)); tiles.append(tile);
        });
        summary.append(tiles);
        if (classification) {
          summary.append(node("h4", "", "Version votes by actual class"));
          const classTable = node("table", "comparison-table project-consensus-class-table");
          const header = node("tr");
          ["Actual class", "Samples", "All correct", "All same wrong answer", "Most common correct", "Most common wrong", "Tied"]
            .forEach((value) => header.append(node("th", "", value)));
          classTable.append(header);
          result.classes.forEach((item) => {
            const row = node("tr");
            [item.label, item.samples, item.unanimous_correct, item.unanimous_wrong,
              item.plurality_correct, item.plurality_wrong, item.tied_vote]
              .forEach((value) => row.append(node("td", "", String(value))));
            classTable.append(row);
          });
          const scroll = node("div", "table-scroll"); scroll.append(classTable); summary.append(scroll);
        }
        cases.replaceChildren(node("p", "table-note", `${result.total} matching samples · showing ${result.total ? result.offset + 1 : 0}–${result.offset + result.cases.length} of ${result.sample_count} saved samples. Most disputed samples appear first.`));
        if (!result.total) { cases.append(node("p", "table-note", "No samples match these filters.")); return; }
        const table = node("table", "comparison-table project-consensus-case-table");
        const header = node("tr");
        (classification
          ? ["Image", "Sample", "Actual", "Latest", "Most common answer", "Support", "Distinct answers", "Correct versions", "Outcome", "History"]
          : ["Image", "Sample", "Actual", "Latest", "Prediction range", "Prediction SD", "Prior median", "Latest − median", "Outcome", "History"])
          .forEach((value) => header.append(node("th", "", value)));
        table.append(header);
        result.cases.forEach((item) => {
          const row = node("tr");
          const imageCell = node("td");
          if (item.has_image) {
            const image = node("img", "project-history-image");
            image.src = `/api/projects/${encodeURIComponent(project.id)}/image?${new URLSearchParams({ sample_id: item.sample_id })}`;
            image.alt = `Sample ${item.sample_id}`; image.loading = "lazy"; imageCell.append(image);
          } else imageCell.textContent = "—";
          row.append(imageCell);
          const values = classification
            ? [item.sample_id, item.actual, item.latest_prediction,
              item.consensus_prediction === null ? "Tie" : item.consensus_prediction,
              `${item.consensus_support}/${result.version_count} (${(item.support_rate * 100).toFixed(1)}%)`,
              item.distinct_predictions, `${item.correct_versions}/${result.version_count}`, labels[item.status]]
            : [item.sample_id, item.actual, item.latest_prediction, item.prediction_range.toFixed(3),
              item.prediction_std.toFixed(3), item.prior_median.toFixed(3),
              `${item.latest_minus_prior_median > 0 ? "+" : ""}${item.latest_minus_prior_median.toFixed(3)}`,
              labels[item.status]];
          values.forEach((value, index) => {
            const cell = node("td", "", String(value));
            if (classification && index === 4) {
              const track = node("span", "project-consensus-support-track");
              const fill = node("span", "project-consensus-support-fill");
              fill.style.width = `${Math.max(0, Math.min(100, item.support_rate * 100))}%`;
              track.append(fill); cell.append(track);
            }
            row.append(cell);
          });
          const action = node("td");
          const button = node("button", "secondary-action", "View history"); button.type = "button";
          button.addEventListener("click", () => inspectSample(item.sample_id));
          action.append(button); row.append(action); table.append(row);
        });
        const scroll = node("div", "table-scroll"); scroll.append(table); cases.append(scroll);
        if (result.offset > 0 || result.has_more) {
          const pages = node("div", "project-sample-pages");
          const previous = node("button", "secondary-action", "Previous 50"); previous.type = "button"; previous.disabled = result.offset === 0;
          previous.addEventListener("click", () => load(Math.max(0, result.offset - result.limit)));
          const next = node("button", "secondary-action", "Next 50"); next.type = "button"; next.disabled = !result.has_more;
          next.addEventListener("click", () => load(result.offset + result.limit));
          pages.append(previous, next); cases.append(pages);
        }
      } catch (error) { if (cases.dataset.requestId === requestId) cases.replaceChildren(node("p", "project-loss", error.message)); }
    };
    [statusSelect, classSelect, differsSelect].filter(Boolean).forEach((control) => control.addEventListener("change", () => { updateDownload(); load(); }));
    load();
  }

  function renderSampleReviewWorkspace(container, project, inspectSample) {
    container.replaceChildren(node("p", "table-note", "Save a status and note in a sample's history, then find it here. Changed predictions flag decisions that may need another look; saved reviews stay intact."));
    const filters = node("div", "project-sample-filters");
    const statusLabel = node("label", "", "Review status");
    const statusSelect = node("select");
    [["", "All saved reviews"], ["needs_review", "Needs review"], ["investigating", "Investigating"],
      ["resolved", "Resolved"], ["accepted_risk", "Accepted risk"], ["unreviewed", "Unreviewed with a note"]]
      .forEach(([value, label]) => { const option = node("option", "", label); option.value = value; statusSelect.append(option); });
    statusLabel.append(statusSelect);
    const searchLabel = node("label", "", "Sample ID or note");
    const search = node("input"); search.type = "search"; search.maxLength = 100;
    search.placeholder = "Search saved reviews"; searchLabel.append(search);
    const searchButton = node("button", "secondary-action", "Search"); searchButton.type = "button";
    const refresh = node("button", "secondary-action", "Refresh"); refresh.type = "button";
    const changedLabel = node("label", "project-review-changed-filter");
    const changedOnly = node("input"); changedOnly.type = "checkbox";
    changedLabel.append(changedOnly, node("span", "", "Prediction changed since review"));
    filters.append(statusLabel, changedLabel, searchLabel, searchButton, refresh);
    const download = node("a", "secondary-action project-review-download", "Download matching reviews (CSV)");
    download.setAttribute("download", `project-${project.id.slice(0, 8)}-sample-reviews.csv`);
    const counts = node("div", "project-review-tiles");
    const rows = node("div");
    container.append(filters, download, counts, rows);
    const parameters = (offset = 0) => {
      const query = new URLSearchParams({ offset: String(offset), limit: "50" });
      if (statusSelect.value) query.set("status", statusSelect.value);
      if (changedOnly.checked) query.set("changed", "1");
      if (search.value.trim()) query.set("search", search.value.trim());
      return query;
    };
    const load = async (offset = 0) => {
      const requestId = String((Number(rows.dataset.requestId) || 0) + 1);
      rows.dataset.requestId = requestId;
      rows.replaceChildren(node("p", "table-note", "Loading saved reviews…"));
      const query = parameters(offset);
      query.delete("offset"); query.delete("limit");
      download.href = `/api/projects/${encodeURIComponent(project.id)}/sample-reviews.csv${query.size ? `?${query}` : ""}`;
      try {
        const result = await request(`/api/projects/${encodeURIComponent(project.id)}/sample-reviews?${parameters(offset)}`);
        if (selected?.id !== project.id || rows.dataset.requestId !== requestId) return;
        counts.replaceChildren();
        [["Changed since review", result.changed_count], ["Needs review", result.counts.needs_review], ["Investigating", result.counts.investigating],
          ["Resolved", result.counts.resolved], ["Accepted risk", result.counts.accepted_risk]]
          .forEach(([label, value]) => { const tile = node("div", "project-review-tile"); tile.append(node("strong", "", String(value)), node("span", "", label)); counts.append(tile); });
        rows.replaceChildren(node("p", "table-note", `Showing ${result.reviews.length ? offset + 1 : 0}–${offset + result.reviews.length} of ${result.total} saved reviews. ${result.counts.unreviewed} samples remain unreviewed.`));
        if (!result.reviews.length) { rows.append(node("p", "table-note", "No saved reviews match these filters.")); return; }
        const table = node("table", "comparison-table project-sample-review-table");
        const head = node("tr");
        [...(result.has_images ? ["Image"] : []), "Sample", "Status", "Actual", "Reviewed at", "Latest prediction", "Freshness", "Note", "Updated", "History"]
          .forEach((label) => head.append(node("th", "", label)));
        table.append(head);
        result.reviews.forEach((item) => {
          const row = node("tr");
          if (result.has_images) {
            const cell = node("td");
            if (item.has_image) { const image = node("img", "project-sample-image"); image.src = `/api/projects/${encodeURIComponent(project.id)}/image?${new URLSearchParams({ sample_id: item.sample_id })}`; image.alt = `Sample ${item.sample_id}`; image.loading = "lazy"; cell.append(image); }
            row.append(cell);
          }
          const statusText = { unreviewed: "Unreviewed", needs_review: "Needs review", investigating: "Investigating", resolved: "Resolved", accepted_risk: "Accepted risk" }[item.status];
          [item.sample_id, statusText, item.actual,
            item.reviewed_version ? `V${item.reviewed_version}: ${item.reviewed_prediction}` : "Unknown",
            `V${item.latest_version}: ${item.latest_prediction}`,
            item.freshness === "changed" ? "Changed · recheck" : item.freshness === "unknown" ? "Unknown · save again" : "Unchanged",
            item.note || "—", new Date(item.updated_at).toLocaleString()]
            .forEach((value) => row.append(node("td", "", String(value))));
          const button = node("button", "project-sample-link", "View history"); button.type = "button";
          button.addEventListener("click", () => inspectSample(item.sample_id));
          const cell = node("td"); cell.append(button); row.append(cell); table.append(row);
        });
        const scroll = node("div", "table-scroll"); scroll.append(table); rows.append(scroll);
        const pages = node("div", "project-sample-pages");
        if (offset > 0) { const previous = node("button", "secondary-action", "Previous"); previous.type = "button"; previous.addEventListener("click", () => load(Math.max(0, offset - 50))); pages.append(previous); }
        if (result.has_more) { const next = node("button", "secondary-action", "Next"); next.type = "button"; next.addEventListener("click", () => load(offset + 50)); pages.append(next); }
        rows.append(pages);
      } catch (error) { if (rows.dataset.requestId === requestId) rows.replaceChildren(node("p", "project-loss", error.message)); }
    };
    statusSelect.addEventListener("change", () => load());
    changedOnly.addEventListener("change", () => load());
    searchButton.addEventListener("click", () => load());
    search.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); load(); } });
    refresh.addEventListener("click", () => load());
    load();
  }

  function renderCandidateDecisions(container, project) {
    container.replaceChildren(node("p", "table-note", "Loading saved human decisions…"));
    const show = (result) => {
      container.replaceChildren();
      const heading = node("h5", "", "Human release decision");
      container.append(heading);
      if (result.latest) {
        const latest = result.latest;
        const status = latest.status.replaceAll("_", " ");
        const summary = node("div", `project-decision-summary ${latest.current ? "project-decision-current" : "project-decision-stale"}`);
        summary.append(node("strong", "", `${status} · V${latest.candidate_version} against V${latest.baseline_version}`),
          node("span", "", latest.current ? "Current for this model pair and review notes" : "Needs recheck: the candidate, baseline, or sample reviews changed"),
          node("p", "", latest.note));
        container.append(summary);
      } else {
        container.append(node("p", "table-note", "No human decision has been recorded for this project."));
      }
      const form = node("form", "project-decision-form");
      const statusLabel = node("label", "", "Decision");
      const statusSelect = node("select"); statusSelect.name = "status";
      [["deferred", "Defer"], ["needs_work", "Needs work"], ["approved", "Approve for this local review"]].forEach(([value, label]) => {
        const option = node("option", "", label); option.value = value; statusSelect.append(option);
      });
      statusLabel.append(statusSelect);
      const noteLabel = node("label", "", "Reason or next action");
      const note = node("textarea"); note.name = "note"; note.required = true; note.maxLength = 500; note.rows = 3;
      note.placeholder = "Record what was checked and any remaining work";
      noteLabel.append(note);
      const save = node("button", "secondary-action", "Save human decision"); save.type = "submit";
      const feedback = node("p", "table-note"); feedback.setAttribute("role", "status");
      form.append(statusLabel, noteLabel, save, feedback);
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        save.disabled = true;
        feedback.textContent = "Saving…";
        try {
          const updated = await request(`/api/projects/${project.id}/candidate-decisions`, { method: "POST", body: new FormData(form) });
          show(updated);
          loadDecisionBadges(project.id);
          refreshPortfolio().catch(() => {});
          comparison.dispatchEvent(new CustomEvent("project-decision-updated", { detail: project.id }));
        } catch (error) {
          feedback.textContent = error.message;
          save.disabled = false;
        }
      });
      container.append(form);
      if (result.history.length) {
        const history = node("details", "project-decision-history");
        history.append(node("summary", "", `Decision history (${result.total} saved; showing latest ${result.history.length})`));
        const list = node("ol");
        result.history.forEach((event) => {
          const item = node("li");
          item.append(node("strong", "", `${event.status.replaceAll("_", " ")} · V${event.candidate_version} vs V${event.baseline_version}`),
            node("span", "", ` ${new Date(event.created_at).toLocaleString()} · ${event.current ? "current" : "superseded"}`),
            node("p", "", event.note));
          list.append(item);
        });
        history.append(list); container.append(history);
      }
      container.append(node("p", "table-note", "This is a saved human judgement for the local project, not an automatic release gate."));
    };
    request(`/api/projects/${project.id}/candidate-decisions`).then(show)
      .catch((error) => container.replaceChildren(node("p", "project-loss", `Could not load decisions: ${error.message}`)));
  }

  function renderDecisionTimeline(container, project, inspectPair, pairDetail) {
    container.replaceChildren(node("p", "table-note", "Loading version decisions…"));
    request(`/api/projects/${project.id}/decision-timeline`).then((result) => {
      if (selected?.id !== project.id) return;
      container.replaceChildren(node("p", "table-note", result.note));
      const controls = node("div", "project-decision-controls");
      const filterLabel = node("label", "", "Show decisions");
      const filter = node("select");
      [["all", "All versions"], ["approved", "Approved"], ["needs_work", "Needs work"], ["deferred", "Deferred"], ["none", "No decision"]].forEach(([value, label]) => {
        const option = node("option", "", label); option.value = value; filter.append(option);
      });
      filterLabel.append(filter);
      const download = node("a", "secondary-action", `Download all ${result.total_decisions} decisions as JSON`);
      download.href = `/api/projects/${project.id}/decision-history.json`;
      download.download = `project-${project.id.slice(0, 8)}-decisions.json`;
      controls.append(filterLabel, download);
      container.append(controls);
      const reference = result.last_approved_reference;
      const referenceBox = node("div", "project-approved-reference");
      if (reference) {
        const latest = result.versions.at(-1);
        referenceBox.append(node("strong", "", `Last valid approved version: V${reference.version} · ${reference.filename}`),
          node("p", "", `Approved against V${reference.baseline_version}. Compare it with latest V${latest.version} on the same saved dataset.`));
        const action = node("button", "secondary-action", `Inspect V${reference.version} vs V${latest.version}`);
        action.type = "button";
        action.addEventListener("click", () => {
          inspectPair(reference.version, latest.version, action);
          pairDetail.scrollIntoView({ behavior: "smooth", block: "start" });
        });
        referenceBox.append(action);
      } else {
        referenceBox.append(node("p", "table-note", "No earlier approved version has unchanged review evidence. Record a human decision after checking the candidate."));
      }
      container.append(referenceBox);
      const rows = node("div", "project-decision-timeline-rows");
      const draw = () => {
        rows.replaceChildren();
        const shown = result.versions.filter((item) => filter.value === "all" || (filter.value === "none" ? !item.status : item.status === filter.value));
        if (!shown.length) rows.append(node("p", "table-note", "No saved versions match this filter."));
        shown.forEach((item) => {
          const row = node("article", "project-decision-timeline-row");
          row.append(node("strong", "", `V${item.version} · ${item.filename}`));
          const status = node("span", `project-decision-badge ${decisionBadgeClass(item)}`,
            item.status ? `${item.status.replaceAll("_", " ")}${item.evidence_current ? "" : " · recheck"}` : "No decision");
          row.append(status);
          if (item.status) {
            row.append(node("small", "", `Against V${item.baseline_version} · ${item.decision_count} saved decision${item.decision_count === 1 ? "" : "s"}`),
              node("p", "", item.note));
          }
          rows.append(row);
        });
      };
      filter.addEventListener("change", draw);
      draw();
      container.append(rows);
    }).catch((error) => container.replaceChildren(node("p", "project-loss", `Could not load decision timeline: ${error.message}`)));
  }

  function renderPairedEvidence(evidence, classification) {
    const section = node("section", "project-paired-evidence");
    section.append(node("h5", "", "Paired evidence on saved samples"));
    const metric = classification ? "Accuracy" : "MAE";
    const formatChange = (value) => classification
      ? `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)} pp`
      : `${value >= 0 ? "+" : ""}${value.toFixed(3)}`;
    const formatP = (value) => value < 0.001 ? "<0.001" : value.toFixed(3);
    const line = node("div", "project-paired-evidence-values");
    const add = (label, value) => {
      const item = node("div", "project-paired-evidence-value");
      item.append(node("span", "", label), node("strong", "", value));
      line.append(item);
    };
    add(`${metric} change`, formatChange(evidence.metric_change));
    add("95% paired bootstrap interval", `${formatChange(evidence.ci_lower)} to ${formatChange(evidence.ci_upper)}`);
    add(classification ? "Exact McNemar p" : "Exact sign-test p", formatP(evidence.p_value));
    add("Changed sample outcomes", `${evidence.improved} better · ${evidence.regressed} worse`);
    section.append(line, node("p", "table-note", `${evidence.note} The interval uses ${evidence.bootstrap_resamples} paired resamples of the saved labelled rows. This is exploratory evidence for review, not an automatic release decision.`));
    return section;
  }

  function renderSliceDiagnostics(slices, classification, onSelect, selectedId) {
    const panel = node("details", "project-slice-panel");
    panel.append(node("summary", "", classification ? `Performance by actual class (${slices.length})` : `MAE by target range (${slices.length})`));
    if (selectedId) panel.open = true;
    panel.append(node("p", "table-note", `Each row uses the same labelled samples for both versions. The p-value is adjusted across the ${slices.length} ${classification ? "classes" : "target ranges"}; small groups need cautious interpretation.`));
    const scale = classification ? 1 : Math.max(1e-12, ...slices.flatMap((item) => [item.baseline, item.candidate]));
    const list = node("div", "project-slice-list");
    const format = (value) => classification ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);
    slices.slice().sort((left, right) => classification ? left.change - right.change : right.change - left.change).forEach((item) => {
      const card = node(onSelect ? "button" : "div", "project-slice-card");
      if (onSelect) {
        card.type = "button";
        card.setAttribute("aria-label", `Show changed samples in ${item.label}`);
        card.setAttribute("aria-pressed", selectedId === item.id ? "true" : "false");
        card.addEventListener("click", () => onSelect(item.id));
      }
      if (selectedId === item.id) card.classList.add("project-slice-selected");
      const title = node("strong", "", item.label);
      const range = classification ? `${item.count} samples` : `${item.count} samples · actual ${item.actual_min.toFixed(2)}–${item.actual_max.toFixed(2)}`;
      card.append(title, node("small", "", range));
      [["Reference", item.baseline, "project-slice-earlier"], ["Candidate", item.candidate, "project-slice-later"]].forEach(([label, value, tone]) => {
        const row = node("div", "project-slice-bar-row");
        const track = node("span", "project-slice-track");
        const fill = node("span", `project-slice-fill ${tone}`);
        fill.style.width = `${Math.max(0, Math.min(100, value / scale * 100))}%`;
        track.append(fill);
        row.append(node("span", "", label), track, node("b", "", format(value)));
        card.append(row);
      });
      const change = classification ? `${item.change >= 0 ? "+" : ""}${(item.change * 100).toFixed(1)} pp` : `${item.change >= 0 ? "+" : ""}${item.change.toFixed(3)} MAE`;
      const better = classification ? item.change > 0 : item.change < 0;
      card.append(node("span", better ? "project-gain" : item.change ? "project-loss" : "table-note", `${change} · ${item.improved} better / ${item.regressed} worse`));
      card.append(node("small", "", `Holm-adjusted p ${item.holm_p < 0.001 ? "<0.001" : item.holm_p.toFixed(3)}`));
      if (onSelect) card.append(node("small", "", "Show matching changed samples →"));
      list.append(card);
    });
    panel.append(list);
    return panel;
  }

  function renderCandidateCheck(container, project, inspectSample) {
    container.replaceChildren(node("p", "table-note", "Loading the latest saved comparison…"));
    request(`/api/projects/${project.id}/candidate-check`).then((result) => {
      container.replaceChildren();
      const classification = result.task === "classification";
      const metric = result.metric;
      const formatMetric = (value) => classification ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);
      const formatChange = (value) => classification
        ? `${value > 0 ? "+" : ""}${(value * 100).toFixed(1)} pp`
        : `${value > 0 ? "+" : ""}${value.toFixed(3)}`;
      container.append(node("p", "table-note", `V${result.baseline.number} · ${result.baseline.filename} → V${result.candidate.number} · ${result.candidate.filename}. Same ${result.sample_count} saved labelled samples from ${result.dataset}.`));
      const tiles = node("div", "project-candidate-tiles");
      const tile = (label, value, note, style = "") => {
        const box = node("div", `project-candidate-tile ${style}`);
        box.append(node("span", "", label), node("strong", "", value), node("small", "", note));
        tiles.append(box);
      };
      tile(classification ? "Accuracy change" : "MAE change", formatChange(metric.change),
        `${formatMetric(metric.baseline)} → ${formatMetric(metric.candidate)}; ${classification ? "higher" : "lower"} is better`,
        metric.change === 0 ? "" : metric.favors_candidate ? "project-candidate-good" : "project-candidate-alert");
      tile("Samples improved", String(result.samples.improved), classification ? "Wrong → correct" : "Lower absolute error", "project-candidate-good");
      tile("Samples regressed", String(result.samples.regressed), classification ? "Correct → wrong" : "Higher absolute error", result.samples.regressed ? "project-candidate-alert" : "");
      tile("Open reviews", String(result.reviews.unresolved_count), "Needs review or investigating", result.reviews.unresolved_count ? "project-candidate-alert" : "");
      tile("Reviews to recheck", String(result.reviews.changed_count), "Prediction changed after a saved review", result.reviews.changed_count ? "project-candidate-alert" : "");
      container.append(tiles);
      if (result.paired_evidence) container.append(renderPairedEvidence(result.paired_evidence, classification));
      if (result.slices?.length) container.append(renderSliceDiagnostics(result.slices, classification));

      if (classification) {
        const losses = result.classes.filter((item) => item.change < -1e-12);
        const classes = node("section", "project-candidate-section");
        classes.append(node("h5", "", `Classes below baseline (${losses.length})`));
        if (!losses.length) classes.append(node("p", "table-note", "No class has lower accuracy than the saved baseline on these samples."));
        else {
          const list = node("div", "project-candidate-list");
          losses.forEach((item) => {
            const row = node("div", "project-candidate-class");
            row.append(node("strong", "", item.label), node("span", "", `${(item.baseline_accuracy * 100).toFixed(1)}% → ${(item.candidate_accuracy * 100).toFixed(1)}%`),
              node("b", "project-loss", `${(item.change * 100).toFixed(1)} pp`), node("small", "", `${item.count} samples`));
            list.append(row);
          });
          classes.append(list);
        }
        container.append(classes);
      }

      const renderCases = (heading, cases, total, describe) => {
        const section = node("section", "project-candidate-section");
        section.append(node("h5", "", `${heading} (${total})`));
        if (!total) section.append(node("p", "table-note", "None on the saved samples."));
        else {
          const list = node("div", "project-candidate-cases");
          cases.forEach((item) => {
            const button = node("button", "secondary-action", `${item.sample_id} · ${describe(item)}`);
            button.type = "button";
            button.addEventListener("click", () => inspectSample(item.sample_id));
            list.append(button);
          });
          section.append(list);
          if (total > cases.length) section.append(node("p", "table-note", `Showing ${cases.length} of ${total}. Open the detailed comparison or review workspace for the remaining cases.`));
        }
        container.append(section);
      };
      renderCases("Regressed samples", result.samples.regression_examples, result.samples.regressed,
        (item) => classification ? `${item.baseline_prediction} → ${item.candidate_prediction}` : `absolute error +${item.error_change.toFixed(3)}`);
      renderCases("Unresolved human reviews", result.reviews.unresolved_examples, result.reviews.unresolved_count,
        (item) => item.status.replaceAll("_", " "));
      renderCases("Reviews with a changed prediction", result.reviews.changed_examples, result.reviews.changed_count,
        (item) => `${item.reviewed_prediction} → ${item.latest_prediction}`);
      const actions = node("div", "project-candidate-actions");
      const download = node("button", "secondary-action", "Download check as JSON");
      download.type = "button";
      download.addEventListener("click", () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2) + "\n"], { type: "application/json" }));
        const link = node("a");
        link.href = url;
        link.download = `project-${project.id.slice(0, 8)}-v${result.candidate.number}-check.json`;
        document.body.append(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 0);
      });
      const refresh = node("button", "secondary-action", "Refresh check");
      refresh.type = "button";
      refresh.addEventListener("click", () => renderCandidateCheck(container, project, inspectSample));
      actions.append(download, refresh);
      container.append(actions, node("p", "table-note", result.interpretation));
      const decisions = node("section", "project-candidate-section project-decisions");
      container.append(decisions);
      renderCandidateDecisions(decisions, project);
    }).catch((error) => container.replaceChildren(node("p", "project-loss", `Could not load candidate check: ${error.message}`)));
  }

  function renderComparison(report) {
    decisionEvents.abort();
    decisionEvents = new AbortController();
    const project = report.project;
    const versions = project.versions;
    comparison.replaceChildren();
    const comparisonWorkspace = node("section", "project-comparison-workspace");
    const comparisonTabs = node("div", "project-comparison-tabs");
    const comparisonViews = new Map();
    const selectComparisonView = (key) => {
      comparisonViews.forEach((section, name) => {
        section.hidden = name !== key;
        if (section.tagName === "DETAILS") section.open = name === key;
      });
      [...comparisonTabs.children].forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.view === key)));
    };
    for (const [key, label] of [["pair", "Two models"], ["matrix", "All pairs"]]) {
      const button = node("button", "project-comparison-tab", label);
      button.type = "button";
      button.dataset.view = key;
      button.addEventListener("click", () => selectComparisonView(key));
      comparisonTabs.append(button);
    }
    comparisonWorkspace.append(comparisonTabs);
    comparison.append(comparisonWorkspace);
    comparison.append(node("h3", "", `${project.name}: V1–V${versions.length} comparison`));
    comparison.append(node("p", "table-note", "All versions were evaluated on this project's same saved labelled samples."));
    // The overall trend is shown on the project overview.
    const downloadSummary = node("button", "secondary-action project-export-action", "Download timeline summary");
    downloadSummary.type = "button";
    downloadSummary.addEventListener("click", () => downloadTimelineSummary({
      ...report, project: selected?.id === project.id ? selected : report.project,
    }));
    comparison.append(downloadSummary);
    const samplePanel = node("details", "project-baseline-panel project-sample-history");
    samplePanel.append(node("summary", "", "Trace one sample through every version"));
    const sampleForm = node("form", "project-sample-history-form");
    const sampleInput = node("input");
    sampleInput.type = "search";
    sampleInput.required = true;
    sampleInput.maxLength = 1024;
    sampleInput.placeholder = "Enter a sample ID from the saved dataset";
    sampleInput.setAttribute("aria-label", "Sample ID to trace");
    const sampleSubmit = node("button", "secondary-action", "Show history");
    sampleSubmit.type = "submit";
    sampleForm.append(sampleInput, sampleSubmit);
    const sampleHistoryBody = node("div", "project-sample-history-body");
    const inspectSample = (sampleId) => {
      showModule("sample");
      sampleInput.value = sampleId;
      samplePanel.open = true;
      loadSampleHistory(sampleHistoryBody, project.id, sampleId);
      samplePanel.scrollIntoView({ behavior: "smooth", block: "start" });
    };
    sampleForm.addEventListener("submit", (event) => { event.preventDefault(); inspectSample(sampleInput.value.trim()); });
    samplePanel.append(node("p", "table-note", "Uses the saved predictions; no model is rerun. For image projects, the saved preview appears when available."), sampleForm, sampleHistoryBody);
    comparison.append(samplePanel);
    if (versions.length > 1) {
      const checkPanel = node("details", "project-baseline-panel project-candidate-check");
      checkPanel.append(node("summary", "", `Check latest V${versions.length} against the saved baseline before release`));
      const checkBody = node("div", "project-candidate-body");
      checkPanel.append(checkBody);
      checkPanel.addEventListener("toggle", () => {
        if (checkPanel.open) renderCandidateCheck(checkBody, project, inspectSample);
      });
      comparison.append(checkPanel);
    }
    const cohortPanel = node("details", "project-baseline-panel project-cohort-panel");
    cohortPanel.append(node("summary", "", "Find where the latest version trails its history"));
    const cohortBody = node("div");
    cohortPanel.append(cohortBody);
    cohortPanel.addEventListener("toggle", () => {
      if (cohortPanel.open && !cohortBody.dataset.loaded) {
        cohortBody.dataset.loaded = "true";
        renderCohortInsights(cohortBody, project, inspectSample);
      }
    });
    comparison.append(cohortPanel);
    const frontierPanel = node("details", "project-baseline-panel project-frontier-panel");
    frontierPanel.append(node("summary", "", "See where the latest version breaks new ground"));
    const frontierBody = node("div"); frontierPanel.append(frontierBody);
    frontierPanel.addEventListener("toggle", () => {
      if (frontierPanel.open && !frontierBody.dataset.loaded) {
        frontierBody.dataset.loaded = "true";
        renderHistoryFrontier(frontierBody, project, inspectSample);
      }
    });
    comparison.append(frontierPanel);
    const consensusPanel = node("details", "project-baseline-panel project-consensus-panel");
    consensusPanel.append(node("summary", "", "Find samples where saved versions disagree"));
    const consensusBody = node("div"); consensusPanel.append(consensusBody);
    consensusPanel.addEventListener("toggle", () => {
      if (consensusPanel.open && !consensusBody.dataset.loaded) {
        consensusBody.dataset.loaded = "true";
        renderPredictionConsensus(consensusBody, project, inspectSample);
      }
    });
    comparison.append(consensusPanel);
    const reviewsPanel = node("details", "project-baseline-panel project-sample-reviews-panel");
    reviewsPanel.append(node("summary", "", "Review saved samples and track decisions"));
    const reviewsBody = node("div"); reviewsPanel.append(reviewsBody);
    reviewsPanel.addEventListener("toggle", () => {
      if (reviewsPanel.open) renderSampleReviewWorkspace(reviewsBody, project, inspectSample);
    });
    comparison.append(reviewsPanel);
    const pairBox = node("div", "project-pair-results project-comparison-content");
    pairBox.append(node("h4", "", "Compare two saved models"));
    const pairDetail = node("div", "project-pair-detail");
    const pairPicker = node("div", "project-pair-picker");
    const earlierLabel = node("label", "", "Reference model");
    const earlierSelect = node("select", "");
    const laterLabel = node("label", "", "Candidate model");
    const laterSelect = node("select", "");
    versions.forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      earlierSelect.append(option);
    });
    versions.forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      laterSelect.append(option);
    });
    const savedBaseline = () => versions.find((version) => version.number === Number(project.baseline_version)) || versions[0];
    earlierSelect.value = String(savedBaseline().number);
    laterSelect.value = String(versions.at(-1).number);
    const syncPairSelection = () => { inspectPair.disabled = earlierSelect.value === laterSelect.value; };
    earlierSelect.addEventListener("change", syncPairSelection);
    laterSelect.addEventListener("change", syncPairSelection);
    earlierLabel.append(earlierSelect);
    laterLabel.append(laterSelect);
    const inspectPair = node("button", "secondary-action", "Inspect selected pair");
    inspectPair.type = "button";
    const inspectSavedPair = (earlier, later, action) => {
      selectComparisonView("pair");
      showModule("comparisons");
      earlierSelect.value = String(earlier);
      laterSelect.value = String(later);
      syncPairSelection();
      pairDetail.dataset.activePairView = "evidence";
      return loadPairDetail(pairDetail, project.id, earlier, later, { view: "evidence" }, action);
    };
    inspectPair.addEventListener("click", () => inspectSavedPair(
      Number(earlierSelect.value), Number(laterSelect.value), inspectPair,
    ));
    pairPicker.append(earlierLabel, laterLabel, inspectPair);
    syncPairSelection();
    pairBox.append(node("p", "table-note", "Choose any two different saved versions, including adjacent versions. Results follow reference → candidate order."), pairPicker, pairDetail);
    comparisonViews.set("pair", pairBox);
    comparisonWorkspace.append(pairBox);
    const decisionsPanel = node("details", "project-baseline-panel project-decision-timeline-panel");
    decisionsPanel.append(node("summary", "", "Review human decisions across saved versions"));
    const decisionTimelineBody = node("div", "project-decision-timeline-body");
    decisionsPanel.append(decisionTimelineBody);
    decisionsPanel.addEventListener("toggle", () => {
      if (decisionsPanel.open) renderDecisionTimeline(decisionTimelineBody, project, inspectSavedPair, pairDetail);
    });
    comparison.addEventListener("project-decision-updated", (event) => {
      if (event.detail === project.id && decisionsPanel.open) renderDecisionTimeline(decisionTimelineBody, project, inspectSavedPair, pairDetail);
    }, { signal: decisionEvents.signal });
    comparison.append(decisionsPanel);
    const matrixPanel = node("details", "project-baseline-panel project-matrix-panel project-comparison-content");
    matrixPanel.append(node("summary", "", "Compare every saved model pair in one matrix"));
    const matrixBody = node("div"); matrixPanel.append(matrixBody);
    matrixPanel.addEventListener("toggle", () => {
      if (matrixPanel.open && !matrixBody.dataset.loaded) {
        matrixBody.dataset.loaded = "true";
        renderVersionMatrix(matrixBody, project, (earlier, later, action) => {
          inspectSavedPair(earlier, later, action);
          pairDetail.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      }
    });
    comparisonViews.set("matrix", matrixPanel);
    comparisonWorkspace.append(matrixPanel);
    const reviewPanel = project.task === "classification" ? node("details", "project-baseline-panel project-review-panel") : null;
    const reviewBody = node("div", "");
    if (reviewPanel) {
      reviewPanel.append(node("summary", "", "Review cases across saved versions"), reviewBody);
      renderReviewQueue(reviewBody, report.review_queue, project, inspectSample);
      comparison.append(reviewPanel);
    }
    // Adjacent versions are available directly in the two-model selector.
    selectComparisonView("pair");
    const explanations = node("details", "project-baseline-panel project-explanations-panel");
    explanations.append(node("summary", "", "How did feature explanations change across versions?"));
    const explanationReference = node("label", "project-class-picker project-explanation-reference", "Reference model");
    const explanationReferenceSelect = node("select", "");
    versions.slice(0, -1).forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      explanationReferenceSelect.append(option);
    });
    explanationReferenceSelect.value = String(project.baseline_version || 1);
    explanationReference.append(explanationReferenceSelect);
    const explanationReferenceStatus = node("p", "table-note", `Saved reference: V${explanationReferenceSelect.value}. Changing it also updates this project's baseline.`);
    explanationReferenceStatus.setAttribute("role", "status");
    const explanationBody = node("div", "");
    const explanationButton = node("button", "secondary-action", "Calculate and save explanation history");
    const refreshButton = node("button", "secondary-action", "Recompute saved explanations");
    explanationButton.type = "button";
    refreshButton.type = "button";
    let explanationLoaded = false;
    const loadExplanationHistory = async (refresh = false) => {
      explanationButton.disabled = true;
      refreshButton.disabled = true;
      explanationBody.replaceChildren(node("p", "table-note", refresh ? "Recomputing explanations from trusted saved models…" : "Loading explanation history for the selected reference…"));
      try {
        const form = new FormData();
        if (refresh) form.set("confirm", "on");
        const result = await request(`/api/projects/${project.id}/${refresh ? "explanations-refresh" : "explanations"}`,
          refresh ? { method: "POST", body: form } : undefined);
        renderExplanationTimeline(explanationBody, result);
        explanationLoaded = true;
      } catch (error) {
        explanationBody.replaceChildren(node("p", "project-loss", `Could not calculate explanations: ${error.message}`));
        explanationLoaded = false;
      } finally {
        explanationButton.disabled = false;
        refreshButton.disabled = false;
      }
    };
    explanationButton.addEventListener("click", () => loadExplanationHistory());
    refreshButton.addEventListener("click", () => loadExplanationHistory(true));
    explanations.append(node("p", "table-note", "Tabular projects compare feature rankings. Image classification projects compare up to 48 fixed sample maps across saved versions. Results are saved with this project and included in its backup; incompatible methods are marked unavailable. Recompute loads trusted saved model files again and replaces the cached explanation results."),
      explanationReference, explanationReferenceStatus, explanationButton, refreshButton, explanationBody);
    comparison.append(explanations);
    const baselinePanel = node("details", "project-baseline-panel project-baseline-versions-panel");
    baselinePanel.append(node("summary", "", "Compare later versions with one baseline"));
    const baselinePicker = node("label", "project-class-picker", "Baseline version");
    const baselineSelect = node("select", "");
    versions.slice(0, -1).forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      baselineSelect.append(option);
    });
    baselineSelect.value = String(project.baseline_version || 1);
    baselinePicker.append(baselineSelect);
    baselinePanel.append(baselinePicker);
    explanationReferenceSelect.addEventListener("change", () => {
      baselineSelect.value = explanationReferenceSelect.value;
      baselineSelect.dispatchEvent(new Event("change"));
    });
    const baselineMessage = node("p", "table-note", `Saved baseline: V${baselineSelect.value}. Changing the selection saves it for this project.`);
    baselineMessage.setAttribute("role", "status");
    baselinePanel.append(baselineMessage);
    const baselineResults = node("div", "");
    const drawBaseline = () => {
      baselineResults.replaceChildren();
      const baseline = versions.find((version) => String(version.number) === baselineSelect.value);
      const baselineValue = project.task === "regression" ? baseline.metrics.mae : baseline.metrics.accuracy * 100;
      baselineResults.append(node("p", "table-note", `Using V${baseline.number} as the reference on the same ${project.sample_count} saved samples. Later versions are listed in time order.`));
      const table = node("table", "comparison-table");
      const header = node("tr");
      ["Later version", project.task === "regression" ? "MAE" : "Accuracy", project.task === "regression" ? "MAE change vs baseline" : "Accuracy change vs baseline", "Detail"].forEach((label) => header.append(node("th", "", label)));
      table.append(header);
      versions.filter((version) => version.number > baseline.number).forEach((version) => {
        const row = node("tr");
        const value = project.task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100;
        const delta = value - baselineValue;
        const better = project.task === "regression" ? delta < 0 : delta > 0;
        const worse = project.task === "regression" ? delta > 0 : delta < 0;
        row.append(node("td", "", `V${version.number} · ${version.filename}`));
        row.append(node("td", "", project.task === "regression" ? value.toFixed(3) : `${value.toFixed(1)}%`));
        row.append(node("td", better ? "project-gain" : worse ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(project.task === "regression" ? 3 : 1)}${project.task === "regression" ? "" : " pp"}`));
        const action = node("button", "secondary-action", "Inspect pair");
        action.type = "button";
        action.addEventListener("click", () => inspectSavedPair(baseline.number, version.number, action));
        const cell = node("td");
        cell.append(action);
        row.append(cell);
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      baselineResults.append(scroll);
      if (project.task === "classification") {
        const laterVersions = versions.filter((version) => version.number > baseline.number);
        const heatmap = node("section", "project-class-heatmap");
        heatmap.append(node("h4", "", "Class accuracy change from this baseline"));
        heatmap.append(node("p", "table-note", "Each cell shows the change in percentage points on the same saved samples. Green improved; orange regressed. These are descriptive differences, not significance tests."));
        const classTable = node("table", "comparison-table");
        const classHead = node("tr");
        ["Actual class", ...laterVersions.map((version) => `V${version.number}`)].forEach((label) => {
          const heading = node("th", "", label);
          heading.scope = "col";
          classHead.append(heading);
        });
        classTable.append(classHead);
        Object.entries(report.class_trends).forEach(([label, points]) => {
          const reference = points.find((point) => point.version === baseline.number);
          if (!reference) return;
          const row = node("tr");
          const rowHeading = node("th", "", label);
          rowHeading.scope = "row";
          row.append(rowHeading);
          laterVersions.forEach((version) => {
            const point = points.find((entry) => entry.version === version.number);
            if (!point) {
              row.append(node("td", "", "—"));
              return;
            }
            const delta = (point.accuracy - reference.accuracy) * 100;
            const rounded = Number(delta.toFixed(1));
            const cell = node("td", rounded > 0 ? "project-heat-gain" : rounded < 0 ? "project-heat-loss" : "project-heat-even", `${rounded > 0 ? "+" : ""}${rounded.toFixed(1)} pp`);
            cell.title = `${label}: V${baseline.number} ${(reference.accuracy * 100).toFixed(1)}% → V${version.number} ${(point.accuracy * 100).toFixed(1)}% (${point.count} samples)`;
            row.append(cell);
          });
          classTable.append(row);
        });
        const classScroll = node("div", "table-scroll");
        classScroll.append(classTable);
        heatmap.append(classScroll);
        baselineResults.append(heatmap);
      }
    };
    baselineSelect.addEventListener("change", async () => {
      const previous = String(project.baseline_version || 1);
      baselineSelect.disabled = true;
      explanationReferenceSelect.disabled = true;
      baselineMessage.textContent = "Saving baseline…";
      explanationReferenceStatus.textContent = "Saving reference…";
      try {
        const form = new FormData();
        form.append("version", baselineSelect.value);
        const updated = await request(`/api/projects/${project.id}/baseline`, { method: "POST", body: form });
        project.baseline_version = updated.baseline_version;
        explanationReferenceSelect.value = String(updated.baseline_version);
        explanationReferenceStatus.textContent = `Saved reference: V${updated.baseline_version}. This is also the project's baseline.`;
        if (selected?.id === project.id) {
          selected.baseline_version = updated.baseline_version;
          timeline.querySelectorAll(".project-version").forEach((card, index) => {
            card.querySelector(".project-baseline-badge")?.remove();
            if (versions[index].number === updated.baseline_version) card.insertBefore(node("span", "project-baseline-badge", "Saved baseline"), card.children[1]);
          });
        }
        baselineMessage.textContent = `Saved baseline: V${updated.baseline_version}. New versions will continue to use this reference.`;
        earlierSelect.value = String(updated.baseline_version);
        laterSelect.value = String(versions.at(-1).number);
        syncPairSelection();
        pairDetail.dataset.requestId = String((Number(pairDetail.dataset.requestId) || 0) + 1);
        pairDetail.replaceChildren();
        drawSavedBaselineSummary();
        drawBaseline();
        if (explanationLoaded) await loadExplanationHistory();
        const openCheck = comparison.querySelector(".project-candidate-check[open] .project-candidate-body");
        if (openCheck) renderCandidateCheck(openCheck, project, inspectSample);
        if (reviewPanel) {
          try {
            const updatedReport = await request(`/api/projects/${project.id}/compare`);
            renderReviewQueue(reviewBody, updatedReport.review_queue, updatedReport.project, inspectSample);
          } catch (error) {
            reviewBody.replaceChildren(node("p", "project-loss", `Could not refresh review cases: ${error.message}`));
          }
        }
      } catch (error) {
        baselineSelect.value = previous;
        explanationReferenceSelect.value = previous;
        baselineMessage.textContent = `Could not save baseline: ${error.message}`;
        explanationReferenceStatus.textContent = `Could not save reference: ${error.message}`;
      } finally {
        baselineSelect.disabled = false;
        explanationReferenceSelect.disabled = false;
      }
    });
    drawBaseline();
    baselinePanel.append(baselineResults);
    comparison.append(baselinePanel);
    if (project.task === "classification") {
      const classBox = node("div", "project-class-results");
      classBox.append(node("h4", "", "Class accuracy over time"));
      if (report.persistent_weak_classes.length) classBox.append(node("p", "project-loss", `Below 80% in every version: ${report.persistent_weak_classes.join(", ")}`));
      const classPicker = node("label", "project-class-picker", "Show trend for actual class");
      const classSelect = node("select", "");
      const classNames = Object.keys(report.class_trends);
      classNames.forEach((name) => { const option = node("option", "", name); option.value = name; classSelect.append(option); });
      classPicker.append(classSelect);
      classBox.append(classPicker);
      const classChart = node("div", "");
      const drawClass = () => {
        const points = report.class_trends[classSelect.value];
        classChart.replaceChildren(renderTrendLine(versions, points.map((point) => point.accuracy * 100), {
          label: `${classSelect.value} accuracy (${points[0].count} samples)`, unit: "%", higherIsBetter: true,
        }));
      };
      classSelect.addEventListener("change", drawClass);
      if (classNames.length) drawClass();
      classBox.append(classChart);
      const table = node("table", "comparison-table");
      const header = node("tr");
      ["Class", ...versions.map((version) => `V${version.number}`), "V1 → latest"].forEach((label) => header.append(node("th", "", label)));
      table.append(header);
      Object.entries(report.class_trends).forEach(([label, points]) => {
        const row = node("tr");
        row.append(node("td", "", label));
        points.forEach((point) => row.append(node("td", "", `${(point.accuracy * 100).toFixed(1)}%`)));
        const delta = (points.at(-1).accuracy - points[0].accuracy) * 100;
        row.append(node("td", delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp`));
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      classBox.append(scroll);
      comparison.append(classBox);
      const failures = node("details", "project-baseline-panel project-persistent-failures");
      failures.append(node("summary", "", `Samples wrong in every saved version: ${report.persistent_failure_total ?? 0}`));
      failures.append(node("p", "table-note", "These same labelled samples were misclassified by every saved model. The table shows up to 30 examples in dataset order; predictions may differ between versions."));
      if (report.persistent_failures?.length) {
        const failureTable = node("table", "comparison-table");
        const failureHead = node("tr");
        ["Sample", "Actual", ...versions.map((version) => `V${version.number} prediction`)].forEach((label) => {
          const heading = node("th", "", label);
          heading.scope = "col";
          failureHead.append(heading);
        });
        failureTable.append(failureHead);
        report.persistent_failures.forEach((sample) => {
          const row = node("tr");
          row.append(node("td", "", sample.sample_id), node("td", "", String(sample.actual)));
          sample.predictions.forEach((prediction) => row.append(node("td", "project-loss", String(prediction))));
          failureTable.append(row);
        });
        const failureScroll = node("div", "table-scroll");
        failureScroll.append(failureTable);
        failures.append(failureScroll);
      }
      comparison.append(failures);
    } else if (report.target_trends?.length) {
      const rangeBox = node("div", "project-class-results");
      rangeBox.append(node("h4", "", "MAE by target range over time"));
      rangeBox.append(node("p", "table-note", "Ranges are fixed from the saved dataset's true target values. Equal target values stay in the same range; all versions use the same rows."));
      const rangePicker = node("label", "project-class-picker", "Show target range");
      const rangeSelect = node("select", "");
      report.target_trends.forEach((item) => {
        const option = node("option", "", `${item.label} (${item.count} samples; ${item.actual_min.toFixed(2)}–${item.actual_max.toFixed(2)})`);
        option.value = item.id;
        rangeSelect.append(option);
      });
      rangePicker.append(rangeSelect);
      rangeBox.append(rangePicker);
      const trend = node("div", "");
      const drawRange = () => {
        const item = report.target_trends.find((entry) => entry.id === rangeSelect.value);
        if (item) trend.replaceChildren(renderTrendLine(versions, item.points.map((point) => point.mae), {
          label: `${item.label} MAE (${item.count} samples)`, unit: "", higherIsBetter: false,
        }));
      };
      rangeSelect.addEventListener("change", drawRange);
      drawRange();
      rangeBox.append(trend);
      const table = node("table", "comparison-table");
      const header = node("tr");
      ["Target range", "Samples", ...versions.map((version) => `V${version.number} MAE`), "V1 → latest"].forEach((label) => header.append(node("th", "", label)));
      table.append(header);
      report.target_trends.forEach((item) => {
        const row = node("tr");
        row.append(node("td", "", `${item.label} (${item.actual_min.toFixed(2)}–${item.actual_max.toFixed(2)})`), node("td", "", String(item.count)));
        item.points.forEach((point) => row.append(node("td", "", point.mae.toFixed(3))));
        const delta = item.points.at(-1).mae - item.points[0].mae;
        row.append(node("td", delta < 0 ? "project-gain" : delta > 0 ? "project-loss" : "", `${delta >= 0 ? "+" : ""}${delta.toFixed(3)}`));
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      rangeBox.append(scroll);
      comparison.append(rangeBox);
    }
    const sampleBox = node("div", "project-samples");
    sampleBox.append(node("h4", "", project.task === "classification" ? "Samples with changed predictions" : "Largest sample error changes"));
    sampleBox.append(node("p", "table-note", `Showing ${report.sample_changes.length} of ${report.sample_change_total} samples.`));
    const table = node("table", "comparison-table");
    const header = node("tr");
    ["Sample", "Actual", ...versions.map((version) => `V${version.number}`)].forEach((label) => header.append(node("th", "", label)));
    table.append(header);
    report.sample_changes.forEach((sample) => {
      const row = node("tr");
      const sampleCell = node("td");
      const sampleLink = node("button", "project-sample-link", sample.sample_id);
      sampleLink.type = "button";
      sampleLink.addEventListener("click", () => inspectSample(sample.sample_id));
      sampleCell.append(sampleLink);
      row.append(sampleCell, node("td", "", String(sample.actual)));
      sample.predictions.forEach((prediction, index) => row.append(node("td", sample.correct ? sample.correct[index] ? "project-gain" : "project-loss" : "", String(prediction))));
      table.append(row);
    });
    const scroll = node("div", "table-scroll");
    scroll.append(table);
    sampleBox.append(scroll);
    comparison.append(sampleBox);
    const sampleOverview = node("section", "project-sample-overview");
    sampleOverview.append(node("p", "table-note", `Explore the same saved samples across V1–V${versions.length}. Open a section to see its details.`));
    for (const [selector, label] of [
      [".project-cohort-panel", "Changes across versions"],
      [".project-frontier-panel", `Latest V${versions.length} outcomes`],
      [".project-consensus-panel", "Model disagreements"],
      [".project-samples", "Changed predictions"],
      [".project-persistent-failures", "Samples every version missed"],
    ]) {
      const existing = comparison.querySelector(selector);
      if (!existing) continue;
      if (existing.tagName === "DETAILS") {
        existing.querySelector(":scope > summary").textContent = label;
        sampleOverview.append(existing);
      } else {
        const panel = node("details", "project-baseline-panel");
        panel.append(node("summary", "", label), existing);
        sampleOverview.append(panel);
      }
    }
    comparison.append(sampleOverview);
    comparison.hidden = false;
  }

  async function loadPairDetail(container, projectId, against, target, filters, action) {
    filters = { ...filters, view: container.dataset.activePairView || filters.view || "evidence" };
    if (action) action.disabled = true;
    const requestId = String((Number(container.dataset.requestId) || 0) + 1);
    container.dataset.requestId = requestId;
    container.replaceChildren(node("p", "table-note", "Loading this version pair…"));
    const parameters = new URLSearchParams({ against: String(against), version: String(target), offset: String(filters.offset || 0) });
    if (filters.status) parameters.set("status", filters.status);
    if (filters.classLabel) parameters.set("class", filters.classLabel);
    if (filters.targetSlice) parameters.set("target_slice", filters.targetSlice);
    try {
      const report = await request(`/api/projects/${projectId}/pair?${parameters}`);
      if (selected?.id === projectId && container.dataset.requestId === requestId) renderPairDetail(container, report, projectId, against, target, filters);
    } catch (error) { if (container.dataset.requestId === requestId) container.replaceChildren(node("p", "project-loss", error.message)); }
    finally { if (action) action.disabled = false; }
  }

  function renderPairDetail(container, report, projectId, against, target, filters) {
    container.replaceChildren();
    const oldVersion = report.against_version;
    const newVersion = report.target_version;
    container.append(node("h4", "", `V${oldVersion.number} (${oldVersion.filename}) → V${newVersion.number} (${newVersion.filename})`));
    const summary = report.summary;
    container.append(node("p", "table-note", report.task === "classification"
      ? `${summary.improved} wrong → correct · ${summary.regressed} correct → wrong · ${(summary.prediction_agreement * 100).toFixed(1)}% prediction agreement`
      : `${summary.improved} samples improved · ${summary.regressed} samples worsened`));
    const tabs = node("div", "project-pair-detail-tabs");
    const sections = new Map();
    for (const [key, label] of [["evidence", "Summary"], ["classes", report.task === "classification" ? "Classes" : "Target ranges"], ["samples", "Changed samples"]]) {
      const button = node("button", "project-pair-detail-tab", label);
      button.type = "button";
      button.dataset.view = key;
      button.addEventListener("click", () => showView(key));
      tabs.append(button);
      const section = node("section", "project-pair-detail-section");
      sections.set(key, section);
    }
    const showView = (key) => {
      container.dataset.activePairView = key;
      sections.forEach((section, name) => { section.hidden = name !== key; });
      [...tabs.children].forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.view === key)));
    };
    container.append(tabs, ...sections.values());
    const evidenceSection = sections.get("evidence");
    const classSection = sections.get("classes");
    const sampleSection = sections.get("samples");
    if (report.paired_evidence) evidenceSection.append(renderPairedEvidence(report.paired_evidence, report.task === "classification"));
    if (report.slices?.length) classSection.append(renderSliceDiagnostics(report.slices, report.task === "classification",
      (id) => loadPairDetail(container, projectId, against, target, {
        ...filters, ...(report.task === "classification" ? { classLabel: id } : { targetSlice: id }), offset: 0,
      }), report.task === "classification" ? filters.classLabel : filters.targetSlice));
    if (report.class_changes.length) {
      const classTable = node("table", "comparison-table");
      const header = node("tr");
      ["Class", "Samples", "Reference accuracy", "Candidate accuracy", "Change"].forEach((label) => header.append(node("th", "", label)));
      classTable.append(header);
      report.class_changes.forEach((item) => {
        const row = node("tr");
        const delta = item.change * 100;
        row.append(node("td", "", item.label), node("td", "", String(item.count)),
          node("td", "", `${(item.old_accuracy * 100).toFixed(1)}%`),
          node("td", "", `${(item.new_accuracy * 100).toFixed(1)}%`),
          node("td", delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp`));
        classTable.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(classTable);
      classSection.append(scroll);
    }
    if (!classSection.children.length) classSection.append(node("p", "table-note", "No class or target-range breakdown is available for this pair."));
    sampleSection.append(node("h5", "", "Changed samples"));
    const controls = node("div", "project-sample-filters");
    const statusLabel = node("label", "", report.task === "classification" ? "Transition" : "Outcome");
    const statusSelect = node("select", "");
    const statuses = report.task === "classification"
      ? [["", "All changes"], ["correct_to_wrong", "Correct → wrong"], ["wrong_to_correct", "Wrong → correct"], ["changed_same_correctness", "Prediction changed"]]
      : [["", "All changes"], ["worsened", "Worsened"], ["improved", "Improved"]];
    statuses.forEach(([value, label]) => { const option = node("option", "", label); option.value = value; statusSelect.append(option); });
    statusSelect.value = filters.status || "";
    statusSelect.addEventListener("change", () => loadPairDetail(container, projectId, against, target, { ...filters, status: statusSelect.value, offset: 0 }));
    statusLabel.append(statusSelect);
    controls.append(statusLabel);
    if (report.task === "classification") {
      const classLabel = node("label", "", "Actual class");
      const classSelect = node("select", "");
      const all = node("option", "", "All classes");
      all.value = "";
      classSelect.append(all);
      report.available_classes.forEach((name) => { const option = node("option", "", name); option.value = name; classSelect.append(option); });
      classSelect.value = filters.classLabel || "";
      classSelect.addEventListener("change", () => loadPairDetail(container, projectId, against, target, { ...filters, classLabel: classSelect.value, offset: 0 }));
      classLabel.append(classSelect);
      controls.append(classLabel);
    } else if (report.target_slices?.length) {
      const rangeLabel = node("label", "", "Actual target range");
      const rangeSelect = node("select", "");
      const all = node("option", "", "All target ranges");
      all.value = "";
      rangeSelect.append(all);
      report.target_slices.forEach((item) => {
        const option = node("option", "", `${item.label} (${item.actual_min.toFixed(2)}–${item.actual_max.toFixed(2)})`);
        option.value = item.id;
        rangeSelect.append(option);
      });
      rangeSelect.value = filters.targetSlice || "";
      rangeSelect.addEventListener("change", () => loadPairDetail(container, projectId, against, target, { ...filters, targetSlice: rangeSelect.value, offset: 0 }));
      rangeLabel.append(rangeSelect);
      controls.append(rangeLabel);
    }
    sampleSection.append(controls);
    const first = report.sample_change_total ? report.sample_offset + 1 : 0;
    const last = report.sample_offset + report.sample_changes.length;
    sampleSection.append(node("p", "table-note", `Showing ${first}–${last} of ${report.sample_change_total} matching changed samples (${report.unfiltered_sample_change_total} total).`));
    const sampleTable = node("table", "comparison-table");
    const header = node("tr");
    (report.task === "classification"
      ? [...(report.has_images ? ["Image"] : []), "Sample", "Actual", `V${oldVersion.number}`, `V${newVersion.number}`, "Transition"]
      : ["Sample", "Actual", `V${oldVersion.number} prediction`, `V${newVersion.number} prediction`, "Absolute error change"])
      .forEach((label) => header.append(node("th", "", label)));
    sampleTable.append(header);
    report.sample_changes.forEach((item) => {
      const row = node("tr");
      if (report.has_images) {
        const cell = node("td", "");
        if (item.has_image) {
          const thumbnail = node("img", "project-sample-image");
          thumbnail.src = `/api/projects/${selected.id}/image?sample_id=${encodeURIComponent(item.sample_id)}`;
          thumbnail.alt = `Sample ${item.sample_id}`;
          thumbnail.loading = "lazy";
          cell.append(thumbnail);
        } else {
          cell.textContent = "—";
        }
        row.append(cell);
      }
      row.append(node("td", "", item.sample_id), node("td", "", String(item.actual)),
        node("td", "", String(item.old_prediction)), node("td", "", String(item.new_prediction)));
      if (report.task === "classification") {
        const labels = { wrong_to_correct: "Wrong → correct", correct_to_wrong: "Correct → wrong", changed_same_correctness: "Prediction changed" };
        row.append(node("td", item.transition === "wrong_to_correct" ? "project-gain" : item.transition === "correct_to_wrong" ? "project-loss" : "", labels[item.transition]));
      } else {
        row.append(node("td", item.error_change < 0 ? "project-gain" : "project-loss", item.error_change.toFixed(3)));
      }
      sampleTable.append(row);
    });
    const scroll = node("div", "table-scroll");
    scroll.append(sampleTable);
    sampleSection.append(scroll);
    if (report.sample_offset > 0 || report.has_more_samples) {
      const pages = node("div", "project-sample-pages");
      const previous = node("button", "secondary-action", "Previous 100");
      previous.type = "button";
      previous.disabled = report.sample_offset === 0;
      previous.addEventListener("click", () => loadPairDetail(container, projectId, against, target, { ...filters, offset: Math.max(0, report.sample_offset - report.sample_limit) }));
      const next = node("button", "secondary-action", "Next 100");
      next.type = "button";
      next.disabled = !report.has_more_samples;
      next.addEventListener("click", () => loadPairDetail(container, projectId, against, target, { ...filters, offset: report.sample_offset + report.sample_limit }));
      pages.append(previous, next);
      sampleSection.append(pages);
    }
    showView(filters.view || "evidence");
    container.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  picker.addEventListener("change", async () => {
    message.textContent = "";
    if (!picker.value) { selected = null; detail.hidden = true; showPage("search"); return; }
    try { renderProject(await request(`/api/projects/${picker.value}`)); }
    catch (error) { message.textContent = error.message; }
  });
  auditBoardDetails.addEventListener("toggle", () => {
    if (auditBoardDetails.open && auditBoardReport === null) refreshAuditBoard();
  });
  auditBoardRefresh.addEventListener("click", refreshAuditBoard);
  [auditBoardSearch, auditBoardStatus, auditBoardTask].forEach((control) =>
    control.addEventListener(control === auditBoardSearch ? "input" : "change", renderAuditBoard));
  auditBoardJson.addEventListener("click", () => {
    if (auditBoardReport) downloadAuditFile(JSON.stringify(auditBoardReport, null, 2), "application/json", "project-evidence-audit.json");
  });
  auditBoardCsv.addEventListener("click", () => {
    if (!auditBoardReport) return;
    const headers = ["Project ID", "Project", "Task", "Archived", "Saved versions", "Evidence status", "Failed checks", "Older unverified items", "Problems"];
    const cell = (value) => {
      const raw = String(value ?? "");
      const safe = /^[=+@-]/.test(raw.trimStart()) && !/^-?\d+(\.\d+)?$/.test(raw) ? `'${raw}` : raw;
      return `"${safe.replaceAll('"', '""')}"`;
    };
    const rows = visibleAuditProjects().map((project) => [project.id, project.name, project.task, project.archived,
      project.version_count, project.status, project.failed_count, project.legacy_count,
      [...project.problems.map((problem) => `${problem.item}: ${problem.detail}`),
        ...(project.additional_problem_count ? [`${project.additional_problem_count} more failed checks`] : [])].join(" | ")]);
    const csv = [headers, ...rows].map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n";
    downloadAuditFile("\ufeff" + csv, "text/csv;charset=utf-8", "project-evidence-audit-filtered.csv");
  });
  boardDetails.addEventListener("toggle", () => {
    if (boardDetails.open) refreshReviewBoard();
  });
  boardRefresh.addEventListener("click", refreshReviewBoard);
  [boardSearch, boardStatus, boardTask].forEach((control) =>
    control.addEventListener(control === boardSearch ? "input" : "change", renderReviewBoard));
  boardExport.addEventListener("click", () => {
    const headers = ["Project", "Task", "Status", "Samples", "Versions", "Baseline", "Latest", "Model", "Metric", "Baseline metric", "Latest metric", "Change from baseline", "Change from previous", "Improved samples", "Regressed samples", "Unchanged samples", "Open reviews", "Changed reviews", "Decision", "Evidence error"];
    const cell = (value) => {
      const raw = String(value ?? "");
      const safe = /^[=+@-]/.test(raw.trimStart()) && !/^-?\d+(\.\d+)?$/.test(raw) ? `'${raw}` : raw;
      return `"${safe.replaceAll('"', '""')}"`;
    };
    const rows = visibleBoardProjects().map((project) => [project.name, project.task, project.archived ? "archived" : "active", project.sample_count,
      project.version_count, project.baseline_version, project.latest_version, project.latest_filename, project.metric_name,
      project.baseline_metric, project.latest_metric, project.metric_change, project.candidate?.change_from_previous,
      project.candidate?.improved, project.candidate?.regressed, project.candidate?.unchanged,
      project.open_reviews, project.candidate?.changed_reviews, portfolioDecisionKey(project), project.error]);
    const csv = [headers, ...rows].map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n";
    const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
    const link = node("a"); link.href = url; link.download = "project-review-board.csv";
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  [portfolioSearch, portfolioStatus, portfolioTask, portfolioDecision, portfolioSort].forEach((control) =>
    control.addEventListener(control === portfolioSearch ? "input" : "change", renderPortfolio));
  portfolioRefresh.addEventListener("click", () => {
    portfolioList.replaceChildren(node("p", "table-note", "Refreshing saved projects…"));
    refreshPortfolio().catch((error) => { portfolioList.replaceChildren(node("p", "project-loss", error.message)); });
  });
  portfolioExport.addEventListener("click", () => {
    const headers = ["Project", "Status", "Needs attention", "Open sample reviews", "Task", "Dataset", "Samples", "Saved versions", "Baseline version", "Latest version", "Latest model", "Latest saved at", "Metric", "Baseline metric", "Latest metric", "Metric change", "Latest decision", "Decision current"];
    const csvCell = (value) => {
      const raw = String(value ?? "");
      const safe = /^[=+@-]/.test(raw.trimStart()) && !/^-?\d+(\.\d+)?$/.test(raw) ? `'${raw}` : raw;
      return `"${safe.replaceAll('"', '""')}"`;
    };
    const rows = visiblePortfolioProjects().map((project) => [project.name, project.archived ? "archived" : "active", project.needs_attention, project.open_reviews, project.task, project.dataset, project.sample_count,
      project.version_count, project.baseline_version, project.latest_version, project.latest_filename, project.latest_at,
      project.metric_name, project.baseline_metric, project.latest_metric, project.metric_change,
      project.decision_error ? "unavailable" : project.decision?.status || "", project.decision ? project.decision.current : ""]);
    const csv = [headers, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
    const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
    const link = node("a"); link.href = url; link.download = "project-overview.csv";
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  exportButton.addEventListener("click", () => {
    if (!selected) return;
    const link = node("a");
    link.href = `/api/projects/${selected.id}/export`;
    link.download = `project-${selected.id.slice(0, 8)}.zip`;
    document.body.append(link);
    link.click();
    link.remove();
  });
  auditPanel.addEventListener("toggle", () => { if (auditPanel.open) loadAudit(); });
  importForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = importForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = "Checking and restoring the project backup…";
    try {
      const project = await request("/api/projects/import", { method: "POST", body: new FormData(importForm) });
      await refresh(project.id);
      importForm.reset();
      importForm.closest("details").open = false;
      message.textContent = `Restored ${project.name} with ${project.versions.length} saved versions as a separate local project.`;
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  createForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = createForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = `Creating project and evaluating ${historicalFiles.length + 1} saved versions…`;
    try {
      const formData = new FormData(createForm);
      historicalFiles.forEach((file, index) => formData.append(`history_${index + 1}`, file));
      const project = await request("/api/projects", { method: "POST", body: formData });
      await refresh(project.id);
      createForm.reset();
      createManifestIsImage = false;
      syncMethodChoice();
      historicalFiles = [];
      renderFileOrder(historicalFiles, historyOrder, 2);
      document.querySelector("#create-project-panel").open = false;
      message.textContent = `${project.versions.length} versions saved locally. You can upload one or more new versions later.`;
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  versionForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selected) return;
    if (!newModelFiles.length) { message.textContent = "Choose at least one new model."; return; }
    const button = versionForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = `Evaluating ${newModelFiles.length} new model${newModelFiles.length === 1 ? "" : "s"} on ${selected.sample_count} saved samples…`;
    try {
      const formData = new FormData(versionForm);
      newModelFiles.forEach((file, index) => formData.append(`model_${index + 1}`, file));
      const project = await request(`/api/projects/${selected.id}/versions`, { method: "POST", body: formData });
      renderProject(project);
      versionForm.reset();
      newModelFiles = [];
      uploadPanel.open = false;
      renderFileOrder(newModelFiles, newModelOrder, project.versions.length + 1);
      await refresh(project.id);
      message.textContent = `Saved through V${project.versions.length}. Click “Compare saved versions” to compare the latest with all earlier versions.`;
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  async function loadComparison(against, target, moduleKey = "comparisons") {
    if (!selected) return;
    if (against && target && against === target) { message.textContent = "Choose two different saved versions."; return; }
    modulePage.dataset.backTo = activePage === "categories" ? "categories" : "results";
    modulePage.querySelector(".project-page-back").textContent = modulePage.dataset.backTo === "categories" ? "← Result categories" : "← Results";
    compareButton.disabled = true;
    message.textContent = "Comparing saved versions…";
    try {
      renderComparison(await request(`/api/projects/${selected.id}/compare`));
      if (against && target && against !== target) {
        const pairControls = comparison.querySelectorAll(".project-pair-picker select");
        const inspect = comparison.querySelector(".project-pair-picker button");
        if (pairControls.length === 2 && inspect) {
          pairControls[0].value = String(against);
          pairControls[1].value = String(target);
          inspect.click();
        }
      }
      showModule(moduleKey);
      message.textContent = "Comparison ready.";
    } catch (error) { message.textContent = error.message; }
    finally { compareButton.disabled = false; }
  }
  // Browser-native file controls use the operating system language. Keep the real
  // input for keyboard access and FormData, and draw its visible copy in English.
  const fileUpdates = new Map();
  document.querySelectorAll('#upload-view input[type="file"]').forEach((input) => {
    const control = node("span", "project-file-control");
    input.before(control);
    control.append(input);
    const action = node("span", "project-file-action", input.multiple ? "Choose files" : "Choose file");
    const status = node("span", "project-file-selection");
    control.append(action, status);
    const update = () => {
      status.textContent = input.files.length === 1 ? input.files[0].name
        : input.files.length > 1 ? `${input.files.length} files selected` : "No file selected";
    };
    fileUpdates.set(input.id, update);
    input.addEventListener("change", update);
    input.form?.addEventListener("reset", () => requestAnimationFrame(update));
    update();
  });
  document.querySelectorAll("[data-clear-upload]").forEach((button) => {
    button.addEventListener("click", () => requestAnimationFrame(() => fileUpdates.get(button.dataset.clearUpload)?.()));
  });
  refresh().catch(() => { message.textContent = "Start the local dashboard server to use saved projects."; });
})();
